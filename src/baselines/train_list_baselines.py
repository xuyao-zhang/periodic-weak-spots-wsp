#!/usr/bin/env python3
"""List-Supervised Gradient Baselines Trainer (Merged LoRA & 9-Tensor SFT).

Trains and merges the six list-supervised NIAH+NL gradient baselines evaluated in the paper:
  - ``lora_r8_read`` / ``lora_r16_read`` (targets ``c_k``, ``o_proj`` across all 28 layers; 56 tensors)
  - ``lora_r8_attn`` / ``lora_r16_attn`` (targets ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``)
  - ``sft_bespoke_9tensor`` (exact 9 Bespoke WSP tensor names; 12.98M free params)
  - ``sft_random_9tensor`` (single deterministic draw, ``seed=20270601``, matching 3 c_k + 1 q_proj + 5 o_proj)

Training objective:
  ``L = 0.50 * CE(prefix_fit) + 0.25 * CE(inseq_fit) + 0.25 * CE(c_off_fit)``
  ``    + lambda_ret * (0.50 * Ret(fw_cal) + 0.50 * Ret(nl_cal))``
where ``Ret = KL(p_clean || p_theta) + 0.25 * CE`` computed with fp32 chunked ``lm_head``,
AdamW (``betas=(0.9, 0.999)``, ``weight_decay=0.01``), cosine decay with 24-step linear
warmup over 240 steps, and exact float64 LoRA weight merging into zero-hook ``.safetensors``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file

BESPOKE_9_TENSOR_NAMES: tuple[str, ...] = (
    "model.layers.13.self_attn.c_k.weight",
    "model.layers.13.self_attn.o_proj.weight",
    "model.layers.17.self_attn.c_k.weight",
    "model.layers.17.self_attn.o_proj.weight",
    "model.layers.17.self_attn.q_proj.weight",
    "model.layers.20.self_attn.o_proj.weight",
    "model.layers.21.self_attn.c_k.weight",
    "model.layers.21.self_attn.o_proj.weight",
    "model.layers.24.self_attn.o_proj.weight",
)

LORA_SCOPES: dict[str, tuple[str, ...]] = {
    "read": ("c_k", "o_proj"),
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
}

ALL_METHODS: tuple[str, ...] = (
    "lora_r8_read",
    "lora_r16_read",
    "lora_r8_attn",
    "lora_r16_attn",
    "sft_bespoke_9tensor",
    "sft_random_9tensor",
)

SFT_RANDOM_DRAW_SEED = 20270601
LOCKED_WEAK_PHASES: tuple[int, ...] = (1, 2, 7)
LOCKED_PROT_PHASES: tuple[int, ...] = (0, 3, 4, 5, 6)


def draw_sft_random_9tensor(seed: int = SFT_RANDOM_DRAW_SEED) -> list[str]:
    """Deterministic single draw from non-target layers ``{1..27} \\ {13,17,20,21,24}``."""
    pool_layers = [lay for lay in range(1, 28) if lay not in {13, 17, 20, 21, 24}]
    rng = random.Random(int(seed))
    ck_layers = sorted(rng.sample(pool_layers, 3))
    q_layers = sorted(rng.sample(pool_layers, 1))
    o_layers = sorted(rng.sample(pool_layers, 5))
    return sorted(
        [f"model.layers.{lay}.self_attn.c_k.weight" for lay in ck_layers]
        + [f"model.layers.{lay}.self_attn.q_proj.weight" for lay in q_layers]
        + [f"model.layers.{lay}.self_attn.o_proj.weight" for lay in o_layers]
    )


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _state_dict_sha256(sd: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(b"|")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"|")
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(b"|")
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _configure_deterministic(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class LoRALinear(nn.Module):
    """Zero-dropout LoRA adapter with fp32 A/B and exact float64 static merging."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        r: int,
        lora_alpha: float,
        init_generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.clean_bypass = False

        a_cpu = torch.empty((self.r, base_layer.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_cpu, a=math.sqrt(5), generator=init_generator)
        b_cpu = torch.zeros((base_layer.out_features, self.r), dtype=torch.float32)

        dev = base_layer.weight.device
        self.lora_A = nn.Parameter(a_cpu.to(device=dev))
        self.lora_B = nn.Parameter(b_cpu.to(device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.clean_bypass:
            return out
        return out + F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling

    def compute_merged_bf16(self) -> torch.Tensor:
        base_cpu = self.base_layer.weight.detach().cpu()
        delta_f64 = self.scaling * (self.lora_B.detach().cpu().double() @ self.lora_A.detach().cpu().double())
        return (base_cpu.double() + delta_f64).to(dtype=base_cpu.dtype).contiguous()


class LoRAController:
    def __init__(self, model: nn.Module, *, scope: str, r: int, lora_alpha: float, seed: int) -> None:
        self.model = model
        self.target_attrs = LORA_SCOPES[scope]
        self.wrappers: dict[str, LoRALinear] = {}
        self.allowed_param_names: list[str] = []
        for p in model.parameters():
            p.requires_grad_(False)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for l_idx, layer in enumerate(model.model.layers):
            att = layer.self_attn
            for attr in self.target_attrs:
                wrapped = LoRALinear(getattr(att, attr), r=r, lora_alpha=lora_alpha, init_generator=gen)
                setattr(att, attr, wrapped)
                pname = f"model.layers.{l_idx}.self_attn.{attr}.weight"
                self.wrappers[pname] = wrapped
                self.allowed_param_names.append(pname)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for pname in self.allowed_param_names:
            w = self.wrappers[pname]
            params.extend([w.lora_A, w.lora_B])
        return params

    @contextlib.contextmanager
    def clean_reference_context(self) -> Iterator[None]:
        for w in self.wrappers.values():
            w.clean_bypass = True
        try:
            yield
        finally:
            for w in self.wrappers.values():
                w.clean_bypass = False

    def snapshot_merged_tensors(self) -> dict[str, torch.Tensor]:
        return {pname: self.wrappers[pname].compute_merged_bf16() for pname in self.allowed_param_names}


class SFTTensorController:
    def __init__(self, model: nn.Module, *, target_param_names: Sequence[str]) -> None:
        self.model = model
        self.allowed_param_names = sorted(target_param_names)
        for p in model.parameters():
            p.requires_grad_(False)
        pmap = dict(model.named_parameters())
        self.clean_dev: dict[str, torch.Tensor] = {}
        self.orig_dtypes: dict[str, torch.dtype] = {}
        self.trainable_map: dict[str, nn.Parameter] = {}
        for name in self.allowed_param_names:
            if "q_norm" in name or "k_norm" in name:
                raise ValueError(f"REDLINE VIOLATION: {name} must stay frozen.")
            p = pmap[name]
            self.orig_dtypes[name] = p.dtype
            self.clean_dev[name] = p.detach().clone()
            p.data = p.data.float()
            p.requires_grad_(True)
            self.trainable_map[name] = p

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [self.trainable_map[n] for n in self.allowed_param_names]

    @contextlib.contextmanager
    def clean_reference_context(self) -> Iterator[None]:
        saved = {}
        with torch.no_grad():
            for name, p in self.trainable_map.items():
                saved[name] = p.data
                p.data = self.clean_dev[name]
        try:
            yield
        finally:
            with torch.no_grad():
                for name, orig in saved.items():
                    self.trainable_map[name].data = orig

    def snapshot_merged_tensors(self) -> dict[str, torch.Tensor]:
        return {
            name: self.trainable_map[name].detach().cpu().double().to(dtype=self.orig_dtypes[name]).contiguous()
            for name in self.allowed_param_names
        }


class _CyclicPool:
    def __init__(self, n: int, seed: int) -> None:
        self.n = int(n)
        self.rng = np.random.default_rng(int(seed))
        self.perm = self.rng.permutation(self.n)
        self.pos = 0

    def take(self, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            if self.pos >= self.n:
                self.perm = self.rng.permutation(self.n)
                self.pos = 0
            take_n = min(self.n - self.pos, k - len(out))
            out.extend(int(x) for x in self.perm[self.pos : self.pos + take_n].tolist())
            self.pos += take_n
        return out


def _lr_multiplier(step_1based: int, max_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step_1based <= warmup_steps:
        return float(step_1based) / float(max(warmup_steps, 1))
    progress = min(max(float(step_1based - warmup_steps) / float(max(max_steps - warmup_steps, 1)), 0.0), 1.0)
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _strided_positions(start: int, end_inclusive: int, count: int) -> list[int]:
    return [int(x) for x in np.linspace(start, end_inclusive, num=count, dtype=np.int64).tolist()]


def _niah_microbatch_backward(
    model: nn.Module,
    tokens: np.ndarray,
    gold_vals: np.ndarray,
    indices: Sequence[int],
    *,
    weight: float,
    micro_bsz: int,
    device: torch.device,
) -> float:
    n_tot = len(indices)
    loss_sum = 0.0
    amp = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    for m0 in range(0, n_tot, micro_bsz):
        sub = indices[m0 : m0 + micro_bsz]
        inp = torch.from_numpy(tokens[sub]).to(device=device, dtype=torch.long)
        tgt = torch.from_numpy(gold_vals[sub]).to(device=device, dtype=torch.long)
        with amp:
            h_last = model.model(input_ids=inp).last_hidden_state[:, -1, :]
            logits = model.lm_head(h_last.to(model.lm_head.weight.dtype)).float()
            ce = F.cross_entropy(logits, tgt, reduction="mean")
        ((float(weight) * float(len(sub)) / float(n_tot)) * ce).backward()
        loss_sum += float(ce.detach().item()) * len(sub)
    return loss_sum / max(n_tot, 1)


def _nl_retention_backward(
    model: nn.Module,
    controller: LoRAController | SFTTensorController,
    input_ids: torch.Tensor,
    query_positions: Sequence[int],
    *,
    loss_weight: float,
    ce_weight: float = 0.25,
    chunk_tokens: int = 256,
) -> dict[str, float]:
    dev = input_ids.device
    pos_t = torch.tensor(list(query_positions), dtype=torch.long, device=dev)
    tgt_ids = input_ids[:, pos_t + 1]
    amp = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    with torch.no_grad(), controller.clean_reference_context(), amp:
        h_clean = model.model(input_ids=input_ids).last_hidden_state[:, pos_t, :].detach()
    with amp:
        h_train = model.model(input_ids=input_ids).last_hidden_state[:, pos_t, :]

    bsz, n_pos, dim = h_train.shape
    total_toks = bsz * n_pos
    h_clean_flat = h_clean.reshape(total_toks, dim)
    tgt_flat = tgt_ids.reshape(total_toks)
    h_leaf = h_train.detach().reshape(total_toks, dim).requires_grad_(True)
    lm_dtype = model.lm_head.weight.dtype
    kl_sum, ce_sum = 0.0, 0.0

    for c0 in range(0, total_toks, chunk_tokens):
        c1 = min(c0 + chunk_tokens, total_toks)
        c_n = c1 - c0
        with torch.no_grad(), amp:
            log_p_clean = F.log_softmax(model.lm_head(h_clean_flat[c0:c1].to(lm_dtype)).float(), dim=-1)
            p_clean = log_p_clean.exp()
        with amp:
            logits_t = model.lm_head(h_leaf[c0:c1].to(lm_dtype)).float()
        log_p_train = F.log_softmax(logits_t, dim=-1)
        kl_c = (p_clean * (log_p_clean - log_p_train)).sum(dim=-1).mean()
        ce_c = F.cross_entropy(logits_t, tgt_flat[c0:c1], reduction="mean")
        (float(loss_weight) * (float(c_n) / float(total_toks)) * (kl_c + float(ce_weight) * ce_c)).backward()
        kl_sum += float(kl_c.detach().item()) * c_n
        ce_sum += float(ce_c.detach().item()) * c_n

    assert h_leaf.grad is not None
    h_train.backward(h_leaf.grad.reshape(bsz, n_pos, dim).to(h_train.dtype))
    return {"kl_mean": kl_sum / max(total_toks, 1), "ce_mean": ce_sum / max(total_toks, 1)}


def _load_dense_niah_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        if "token_ids" in files:
            toks = np.asarray(z["token_ids"], dtype=np.int64)
        else:
            ids_flat = np.asarray(z["ids"], dtype=np.int64)
            offsets = np.asarray(z["offsets"], dtype=np.int64)
            n = len(offsets) - 1
            toks = ids_flat.reshape(n, int(offsets[1] - offsets[0]))
        for key in ("gold_value_token_id", "golds", "targets"):
            if key in files:
                golds = np.asarray(z[key], dtype=np.int64)
                return toks, golds
    raise KeyError(f"Could not find gold target array in {path}")


def train_list_baseline(
    *,
    method: str,
    base_ckpt: Path,
    fit_prefix_npz: Path,
    fit_inseq_npz: Path,
    fit_coff_npz: Sequence[Path],
    fw_cal_npz: Path,
    nl_cal_512_npz: Path,
    nl_cal_2048_npz: Path,
    output_safetensors: Path,
    rescsa_repo: Path | None = None,
    lr: float = 1e-4,
    lambda_ret: float = 4.0,
    max_steps: int = 240,
    warmup_steps: int = 24,
    micro_bsz: int = 4,
    seed: int = SFT_RANDOM_DRAW_SEED,
    device_str: str = "cuda",
) -> dict[str, Any]:
    _configure_deterministic(seed)
    device = torch.device(device_str)
    if rescsa_repo is not None:
        repo_s = str(rescsa_repo.resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
    from rescsa.model import ResCSAForCausalLM

    base_sha = _sha256_file(base_ckpt)
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model = ResCSAForCausalLM(ck["config"]).to(device="cpu", dtype=torch.bfloat16)
    model.load_state_dict(ck["model"], strict=True)
    clean_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model = model.to(device=device, dtype=torch.bfloat16)

    controller: LoRAController | SFTTensorController
    if method.startswith("lora_"):
        _, rank_tag, scope = method.split("_")
        rank = int(rank_tag.lstrip("r"))
        controller = LoRAController(model, scope=scope, r=rank, lora_alpha=float(2 * rank), seed=seed)
    elif method == "sft_bespoke_9tensor":
        controller = SFTTensorController(model, target_param_names=BESPOKE_9_TENSOR_NAMES)
    elif method == "sft_random_9tensor":
        controller = SFTTensorController(model, target_param_names=draw_sft_random_9tensor(SFT_RANDOM_DRAW_SEED))
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    pref_toks, pref_gold = _load_dense_niah_npz(fit_prefix_npz)
    inseq_toks, inseq_gold = _load_dense_niah_npz(fit_inseq_npz)
    coff_pools = [_load_dense_niah_npz(p) for p in fit_coff_npz]
    fw_cal = torch.from_numpy(np.load(fw_cal_npz, allow_pickle=False)["input_ids"][:32].astype(np.int64))
    nl512 = torch.from_numpy(np.load(nl_cal_512_npz, allow_pickle=False)["input_ids"][:48].astype(np.int64))
    nl2048 = torch.from_numpy(np.load(nl_cal_2048_npz, allow_pickle=False)["input_ids"][:12].astype(np.int64))

    p_pref = _CyclicPool(len(pref_toks), seed + 11)
    p_inseq = _CyclicPool(len(inseq_toks), seed + 22)
    p_coff = [_CyclicPool(len(t), seed + 33 + i) for i, (t, _) in enumerate(coff_pools)]
    p_fw = _CyclicPool(len(fw_cal), seed + 44)
    p_nl512 = _CyclicPool(len(nl512), seed + 55)
    p_nl2048 = _CyclicPool(len(nl2048), seed + 66)

    fw_pos = sorted(set(_strided_positions(0, 2046, 256) + _strided_positions(1536, 2046, 256)))
    nl512_pos = _strided_positions(0, 510, 256)
    nl2048_pos = _strided_positions(0, 2046, 512)

    optimizer = torch.optim.AdamW(
        [{"params": controller.trainable_parameters(), "lr": float(lr), "weight_decay": 0.01}],
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    t0 = time.perf_counter()
    model.train()
    for step in range(1, max_steps + 1):
        mult = _lr_multiplier(step, max_steps=max_steps, warmup_steps=warmup_steps)
        optimizer.param_groups[0]["lr"] = float(lr) * mult
        optimizer.zero_grad(set_to_none=True)

        _niah_microbatch_backward(
            model, pref_toks, pref_gold, p_pref.take(8), weight=0.50, micro_bsz=micro_bsz, device=device
        )
        _niah_microbatch_backward(
            model, inseq_toks, inseq_gold, p_inseq.take(4), weight=0.25, micro_bsz=micro_bsz, device=device
        )
        tpl_i = (step - 1) % len(coff_pools)
        ctoks, cgold = coff_pools[tpl_i]
        _niah_microbatch_backward(
            model, ctoks, cgold, p_coff[tpl_i].take(4), weight=0.25, micro_bsz=micro_bsz, device=device
        )

        _nl_retention_backward(
            model, controller, fw_cal[p_fw.take(1)].to(device), fw_pos, loss_weight=0.50 * float(lambda_ret)
        )
        if step % 2 == 1:
            _nl_retention_backward(
                model, controller, nl512[p_nl512.take(2)].to(device), nl512_pos, loss_weight=0.50 * float(lambda_ret)
            )
        else:
            _nl_retention_backward(
                model, controller, nl2048[p_nl2048.take(1)].to(device), nl2048_pos, loss_weight=0.50 * float(lambda_ret)
            )

        torch.nn.utils.clip_grad_norm_(controller.trainable_parameters(), max_norm=1.0)
        optimizer.step()

    elapsed = time.perf_counter() - t0
    merged = controller.snapshot_merged_tensors()
    patched_sd = {k: v.clone() for k, v in clean_sd.items()}
    for k, val in merged.items():
        patched_sd[k] = val.to(dtype=clean_sd[k].dtype).contiguous()
    patched_sd_sha = _state_dict_sha256(patched_sd)

    output_safetensors.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "patch_name": method,
        "patch_mode": "replace_bf16",
        "base_model_hub_id": "wsedoc/phase-sensitive-kv",
        "base_ckpt_file": "c0-1p75b/seed-42.pt",
        "base_ckpt_sha256": base_sha,
        "patched_state_dict_sha256": patched_sd_sha,
        "modified_tensor_count": str(len(merged)),
        "lr": str(lr),
        "lambda_ret": str(lambda_ret),
        "steps": str(max_steps),
        "license": "MIT",
        "author": "Xuyao Zhang",
        "repo_url": "https://github.com/xuyao-zhang/periodic-weak-spots-wsp",
    }
    safetensors_save_file(merged, str(output_safetensors), metadata=metadata)
    return {
        "ok": True,
        "method": method,
        "output_safetensors": str(output_safetensors),
        "patch_file_sha256": _sha256_file(output_safetensors),
        "patched_state_dict_sha256": patched_sd_sha,
        "num_modified_tensors": len(merged),
        "train_sec": round(elapsed, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and statically merge list-supervised NIAH+NL LoRA or 9-tensor SFT baselines "
            "into zero-hook .safetensors weight patches."
        )
    )
    parser.add_argument("--method", choices=list(ALL_METHODS), default="lora_r8_read", help="Baseline method ID.")
    parser.add_argument("--base-ckpt", type=Path, default=None, help="Path to ResCSA C0 base checkpoint (.pt).")
    parser.add_argument("--fit-prefix-npz", type=Path, default=None, help="FIT prefix-padding NIAH NPZ.")
    parser.add_argument("--fit-inseq-npz", type=Path, default=None, help="FIT in-sequence-padding NIAH NPZ.")
    parser.add_argument("--fit-coff-npz", type=Path, nargs="+", default=None, help="FIT synthetic c_off template NPZ file(s).")
    parser.add_argument("--fw-cal-npz", type=Path, default=None, help="FineWeb-Edu calibration NPZ (first 32 docs used).")
    parser.add_argument("--nl-cal-512-npz", type=Path, default=None, help="HQES NL calibration L=512 NPZ.")
    parser.add_argument("--nl-cal-2048-npz", type=Path, default=None, help="HQES NL calibration L=2048 NPZ.")
    parser.add_argument(
        "--output-safetensors",
        type=Path,
        default=Path("baseline_merged.safetensors"),
        help="Destination merged .safetensors patch file.",
    )
    parser.add_argument("--rescsa-repo", type=Path, default=None, help="Optional path to local phase-sensitive-kv clone.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate (default: 1e-4).")
    parser.add_argument("--lambda-ret", type=float, default=4.0, help="NL retention loss weight (default: 4.0).")
    parser.add_argument("--max-steps", type=int, default=240, help="Total optimization steps (default: 240).")
    parser.add_argument("--warmup-steps", type=int, default=24, help="Linear LR warmup steps (default: 24).")
    parser.add_argument("--micro-bsz", type=int, default=4, help="NIAH microbatch size (default: 4).")
    parser.add_argument("--seed", type=int, default=SFT_RANDOM_DRAW_SEED, help=f"Seed (default: {SFT_RANDOM_DRAW_SEED}).")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available else cpu).",
    )
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON summary output path.")
    parser.add_argument(
        "--print-random-9tensors",
        action="store_true",
        help="Print the deterministic seed=20270601 random 9-tensor draw and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.print_random_9tensors:
        print(json.dumps({"seed": SFT_RANDOM_DRAW_SEED, "tensors": draw_sft_random_9tensor(SFT_RANDOM_DRAW_SEED)}, indent=2))
        return 0

    required = (
        args.base_ckpt,
        args.fit_prefix_npz,
        args.fit_inseq_npz,
        args.fit_coff_npz,
        args.fw_cal_npz,
        args.nl_cal_512_npz,
        args.nl_cal_2048_npz,
    )
    if any(x is None for x in required):
        raise SystemExit(
            "Error: --base-ckpt, --fit-prefix-npz, --fit-inseq-npz, --fit-coff-npz, "
            "--fw-cal-npz, --nl-cal-512-npz, and --nl-cal-2048-npz are all required."
        )

    report = train_list_baseline(
        method=args.method,
        base_ckpt=args.base_ckpt,
        fit_prefix_npz=args.fit_prefix_npz,
        fit_inseq_npz=args.fit_inseq_npz,
        fit_coff_npz=args.fit_coff_npz,
        fw_cal_npz=args.fw_cal_npz,
        nl_cal_512_npz=args.nl_cal_512_npz,
        nl_cal_2048_npz=args.nl_cal_2048_npz,
        output_safetensors=args.output_safetensors,
        rescsa_repo=args.rescsa_repo,
        lr=args.lr,
        lambda_ret=args.lambda_ret,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        micro_bsz=args.micro_bsz,
        seed=args.seed,
        device_str=args.device,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
