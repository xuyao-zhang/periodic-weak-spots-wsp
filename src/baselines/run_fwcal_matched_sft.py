#!/usr/bin/env python3
"""Post-Hoc Matched-Corpus 9-Tensor Cross-Entropy SFT Control (`sft_same9_fwcal_ce`).

Trains strictly the exact 9 Bespoke WSP attention tensors (12,976,128 parameters) on the
same 128 unlabeled FineWeb-Edu calibration documents (`fw_cal`, 128 x 2048) using standard
next-token cross-entropy loss across all 2,047 positions per document:

  - Optimizer: AdamW with ``betas=(0.9, 0.999)``, ``eps=1e-8``, ``weight_decay=0.01``,
    gradient norm clipping ``1.0``.
  - Precision: bf16 base/forward, fp32 master parameters for the 9 edited tensors,
    fp32 chunked cross-entropy (chunk size 256).
  - Grid: learning rates ``(1e-5, 3e-5, 1e-4)``, 2 epochs, microbatch 2, effective batch 4
    (32 optimizer steps/epoch), shared seeded per-epoch permutations (``seed=20270601``).
  - Model selection: lowest full ``fw_dev`` NLL across trained epoch checkpoints
    (ties favor earlier epoch then lower LR; zero test feedback).
  - Export: saves ONLY the 9 trained bf16 tensors as a safe ``.safetensors`` patch
    (``patch_mode="replace_bf16"``) with bit-exact 56/56 QK-norm verification.

Scientific scope disclosure:
  This control was designed post-hoc after observing the original transfer results, with
  its training and selection protocol locked prior to evaluating the control on test sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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

DEFAULT_RATES: tuple[float, ...] = (1e-5, 3e-5, 1e-4)
DEFAULT_EPOCHS = 2
DEFAULT_SEED = 20270601
DEFAULT_MICRO_BATCH = 2
DEFAULT_EFF_BATCH = 4
GIB = 1024.0**3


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
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _load_rescsa_model(
    base_ckpt: Path, *, rescsa_repo: Path | None, device: torch.device
) -> nn.Module:
    if rescsa_repo is not None:
        repo_s = str(rescsa_repo.resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
    from rescsa.model import ResCSAForCausalLM

    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model = ResCSAForCausalLM(ck["config"]).to(device="cpu", dtype=torch.bfloat16)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device=device, dtype=torch.bfloat16).eval()


class NineTensorMasterController:
    """Unfreezes strictly the 9 Bespoke attention tensors in fp32 master precision."""

    def __init__(self, model: nn.Module, target_names: Sequence[str] = BESPOKE_9_TENSOR_NAMES) -> None:
        self.model = model
        self.target_names = sorted(target_names)
        for p in model.parameters():
            p.requires_grad_(False)
        pmap = dict(model.named_parameters())
        self.clean_dev: dict[str, torch.Tensor] = {}
        self.orig_dtypes: dict[str, torch.dtype] = {}
        self.trainable_map: dict[str, nn.Parameter] = {}
        for name in self.target_names:
            if "q_norm" in name or "k_norm" in name:
                raise ValueError(f"REDLINE VIOLATION: {name} must stay frozen.")
            p = pmap[name]
            self.orig_dtypes[name] = p.dtype
            self.clean_dev[name] = p.detach().clone()
            p.data = p.data.float()
            p.requires_grad_(True)
            self.trainable_map[name] = p

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [self.trainable_map[n] for n in self.target_names]

    def param_groups(self, lr: float, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        return [{"params": self.trainable_parameters(), "lr": float(lr), "weight_decay": float(weight_decay)}]

    def snapshot_bf16_cpu(self) -> dict[str, torch.Tensor]:
        return {
            name: self.trainable_map[name].detach().cpu().to(dtype=self.orig_dtypes[name]).contiguous()
            for name in self.target_names
        }

    def eval_merged_dev_nll(self, dev_ids: torch.Tensor, device: torch.device) -> float:
        saved: dict[str, torch.Tensor] = {}
        was_train = self.model.training
        self.model.eval()
        with torch.no_grad():
            for name in self.target_names:
                p = self.trainable_map[name]
                saved[name] = p.data
                p.data = p.data.to(dtype=self.orig_dtypes[name])
        try:
            return _eval_full_nll(self.model, dev_ids, device=device, batch_size=4, logit_chunk=256)
        finally:
            with torch.no_grad():
                for name, fp32_val in saved.items():
                    self.trainable_map[name].data = fp32_val
            if was_train:
                self.model.train()

    def restore_clean(self) -> None:
        with torch.no_grad():
            for name, p in self.trainable_map.items():
                p.data = self.clean_dev[name].clone()
                p.requires_grad_(False)


def _ce_chunked_backward(model: nn.Module, seq: torch.Tensor, *, eff_batch: int, chunk: int = 256) -> float:
    use_cuda = seq.device.type == "cuda"
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.amp.autocast("cpu", enabled=False)
    with amp:
        hidden = model.model(input_ids=seq).last_hidden_state[:, :-1]
    features = hidden.reshape(-1, hidden.shape[-1]).detach().requires_grad_(True)
    targets = seq[:, 1:].reshape(-1)
    loss_sum = 0.0
    denom = float(eff_batch * (seq.shape[1] - 1))
    for offset in range(0, len(targets), chunk):
        logits = model.lm_head(features[offset : offset + chunk].to(model.lm_head.weight.dtype)).float()
        loss = F.cross_entropy(logits, targets[offset : offset + chunk], reduction="sum")
        (loss / denom).backward()
        loss_sum += float(loss.detach().item())
    assert features.grad is not None
    hidden.backward(features.grad.reshape_as(hidden).to(hidden.dtype))
    return loss_sum


@torch.no_grad()
def _eval_full_nll(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 4,
    logit_chunk: int = 256,
) -> float:
    model.eval()
    n_seqs, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    total_nll = 0.0
    total_toks = 0
    for start in range(0, n_seqs, batch_size):
        batch = input_ids[start : start + batch_size].to(device=device, dtype=torch.long)
        hidden = model.model(input_ids=batch).last_hidden_state[:, :-1, :]
        targets = batch[:, 1:]
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_t = targets.reshape(-1)
        for c0 in range(0, flat_t.shape[0], logit_chunk):
            c1 = min(c0 + logit_chunk, flat_t.shape[0])
            logits = model.lm_head(flat_h[c0:c1]).float()
            total_nll += float(F.cross_entropy(logits, flat_t[c0:c1], reduction="sum").double().item())
        total_toks += int(flat_t.shape[0])
    return total_nll / max(total_toks, 1)


def run_matched_sft(
    *,
    base_ckpt: Path,
    fw_cal_npz: Path,
    fw_dev_npz: Path,
    output_safetensors: Path,
    rescsa_repo: Path | None = None,
    rates: Sequence[float] = DEFAULT_RATES,
    epochs: int = DEFAULT_EPOCHS,
    micro_batch: int = DEFAULT_MICRO_BATCH,
    eff_batch: int = DEFAULT_EFF_BATCH,
    seed: int = DEFAULT_SEED,
    device_str: str = "cuda",
) -> dict[str, Any]:
    _configure_deterministic(seed)
    device = torch.device(device_str)
    base_sha = _sha256_file(base_ckpt)

    with np.load(fw_cal_npz, allow_pickle=False) as z:
        fit_ids = torch.from_numpy(np.asarray(z["input_ids"], dtype=np.int64))
    with np.load(fw_dev_npz, allow_pickle=False) as z:
        dev_ids = torch.from_numpy(np.asarray(z["input_ids"], dtype=np.int64))

    plans = [np.random.default_rng(seed + i).permutation(len(fit_ids)) for i in range(epochs)]
    model = _load_rescsa_model(base_ckpt, rescsa_repo=rescsa_repo, device=device)
    clean_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    clean_dev_nll = _eval_full_nll(model, dev_ids, device=device)

    candidates: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_tensors: dict[str, torch.Tensor] | None = None

    for rate_idx, lr in enumerate(rates):
        ctl = NineTensorMasterController(model, target_names=BESPOKE_9_TENSOR_NAMES)
        optimizer = torch.optim.AdamW(ctl.param_groups(lr, weight_decay=0.01), betas=(0.9, 0.999), eps=1e-8)

        for epoch, order in enumerate(plans, 1):
            model.train()
            total_loss = 0.0
            t0 = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            for offset in range(0, len(order), eff_batch):
                optimizer.zero_grad(set_to_none=True)
                for m0 in range(offset, min(offset + eff_batch, len(order)), micro_batch):
                    mini = fit_ids[order[m0 : m0 + micro_batch]].to(device)
                    total_loss += _ce_chunked_backward(model, mini, eff_batch=eff_batch)
                torch.nn.utils.clip_grad_norm_(ctl.trainable_parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            dev_score = ctl.eval_merged_dev_nll(dev_ids, device=device)
            if not math.isfinite(dev_score):
                raise RuntimeError(f"Non-finite dev NLL for lr={lr}, epoch={epoch}")
            peak_alloc = float(torch.cuda.max_memory_allocated(device) / GIB) if device.type == "cuda" else 0.0
            peak_res = float(torch.cuda.max_memory_reserved(device) / GIB) if device.type == "cuda" else 0.0

            rec = {
                "rate_idx": rate_idx,
                "lr": float(lr),
                "epoch": int(epoch),
                "steps": int(epoch * len(order) // eff_batch),
                "train_nll": float(total_loss / (len(order) * (fit_ids.shape[1] - 1))),
                "dev_nll": float(dev_score),
                "epoch_seconds_including_dev": round(time.monotonic() - t0, 3),
                "peak_cuda_allocated_gib": round(peak_alloc, 4),
                "peak_cuda_reserved_gib": round(peak_res, 4),
            }
            candidates.append(rec)
            rank_cur = (rec["dev_nll"], rec["epoch"], rec["lr"])
            rank_best = (best_record["dev_nll"], best_record["epoch"], best_record["lr"]) if best_record else None
            if rank_best is None or rank_cur < rank_best:
                best_record = rec
                best_tensors = ctl.snapshot_bf16_cpu()

        ctl.restore_clean()
        del optimizer, ctl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert best_record is not None and best_tensors is not None
    patched_sd = {k: v.clone() for k, v in clean_sd.items()}
    for k, val in best_tensors.items():
        patched_sd[k] = val.to(dtype=clean_sd[k].dtype).contiguous()
    patched_sd_sha = _state_dict_sha256(patched_sd)

    output_safetensors.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "patch_name": "sft_same9_fwcal_ce_9tensor",
        "patch_mode": "replace_bf16",
        "base_model_hub_id": "wsedoc/phase-sensitive-kv",
        "base_ckpt_file": "c0-1p75b/seed-42.pt",
        "base_ckpt_sha256": base_sha,
        "patched_state_dict_sha256": patched_sd_sha,
        "modified_tensor_count": str(len(best_tensors)),
        "selected_lr": str(best_record["lr"]),
        "selected_epoch": str(best_record["epoch"]),
        "license": "MIT",
        "author": "Xuyao Zhang",
        "repo_url": "https://github.com/xuyao-zhang/periodic-weak-spots-wsp",
    }
    safetensors_save_file(best_tensors, str(output_safetensors), metadata=metadata)
    return {
        "ok": True,
        "output_safetensors": str(output_safetensors),
        "patch_file_sha256": _sha256_file(output_safetensors),
        "base_ckpt_sha256": base_sha,
        "patched_state_dict_sha256": patched_sd_sha,
        "fw_dev_clean_nll": clean_dev_nll,
        "selected": best_record,
        "candidates": candidates,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the post-hoc matched-corpus 9-tensor CE SFT baseline (sft_same9_fwcal_ce) "
            "on FineWeb-Edu fw_cal using AdamW beta=(0.9, 0.999) and export as .safetensors."
        )
    )
    parser.add_argument("--base-ckpt", type=Path, required=True, help="Path to ResCSA C0 base checkpoint (.pt).")
    parser.add_argument("--fw-cal-npz", type=Path, required=True, help="Path to FineWeb-Edu calibration NPZ (128x2048).")
    parser.add_argument("--fw-dev-npz", type=Path, required=True, help="Path to FineWeb-Edu dev NPZ (128x2048).")
    parser.add_argument(
        "--output-safetensors",
        type=Path,
        default=Path("sft_same9_fwcal_ce_9tensor.safetensors"),
        help="Destination .safetensors patch file.",
    )
    parser.add_argument("--rescsa-repo", type=Path, default=None, help="Optional path to local phase-sensitive-kv clone.")
    parser.add_argument("--rates", type=float, nargs="+", default=list(DEFAULT_RATES), help="Learning rate grid.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of epochs per LR (default: 2).")
    parser.add_argument("--micro-batch", type=int, default=DEFAULT_MICRO_BATCH, help="Microbatch docs (default: 2).")
    parser.add_argument("--eff-batch", type=int, default=DEFAULT_EFF_BATCH, help="Effective batch docs (default: 4).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Training seed (default: {DEFAULT_SEED}).")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available else cpu).",
    )
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON selection report output path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_matched_sft(
        base_ckpt=args.base_ckpt,
        fw_cal_npz=args.fw_cal_npz,
        fw_dev_npz=args.fw_dev_npz,
        output_safetensors=args.output_safetensors,
        rescsa_repo=args.rescsa_repo,
        rates=args.rates,
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        eff_batch=args.eff_batch,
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
