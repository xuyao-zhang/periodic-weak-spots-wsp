#!/usr/bin/env python3
"""Deterministic Zero-Hook Evaluator for Retrieval/Counterfactual Suites and NL Perplexity.

Supports two evaluation modes on Clean or ``.safetensors``-patched ResCSA / FullAttn checkpoints:
  1. ``--mode retrieval``:
     Evaluates any CSR ``.npz`` retrieval or Task C counterfactual suite
     (``holdout_v3``, ``xtask_v1``, ``xtask_fw_natural_repeat_cf``) with exact-length
     zero-padding batching, fp32 logits, 64-way candidate accuracy (when present),
     full-vocab accuracy, per-phase breakdown, gold NLL, and canonical
     ``prompt_order_sha256`` fingerprinting.
  2. ``--mode nl``:
     Evaluates token-weighted NLL and PPL on 2D ``input_ids`` NPZ corpora
     (e.g., ``fw_holdout_v3`` 128 x 2048) across ``full``, ``ctx512`` (exact shifted
     absolute RoPE positions), and ``local_t16`` (compressed branch masked) controls.

Enforces ``total_hooks == 0`` before and after evaluation and bit-exact 56/56
``q_norm``/``k_norm`` preservation when applying static ``.safetensors`` patches.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

_HOOK_ATTRS: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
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


def _assert_zero_hooks(model: nn.Module, context: str = "") -> None:
    total = 0
    for _, mod in model.named_modules():
        for attr in _HOOK_ATTRS:
            total += len(getattr(mod, attr, {}))
    if total != 0:
        raise AssertionError(f"HOOK AUDIT VIOLATION ({context}): total_hooks={total}")


def _configure_deterministic(seed: int = 0) -> None:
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


# ---------------------------------------------------------------------------
# 1. Retrieval / Counterfactual Suite Loader & Canonical Order Hash
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalSuiteData:
    token_ids_list: tuple[np.ndarray, ...]
    candidates: np.ndarray | None
    gold_value_token_id: np.ndarray
    base_ex_id: np.ndarray
    residue: np.ndarray
    phase_mod8: np.ndarray
    variant: tuple[str, ...]
    source_positions: np.ndarray | None = None
    value_positions: np.ndarray | None = None
    scoring_positions: np.ndarray | None = None
    delta_kv: np.ndarray | None = None

    @property
    def n_samples(self) -> int:
        return len(self.token_ids_list)

    @property
    def seq_lengths(self) -> np.ndarray:
        return np.array([len(x) for x in self.token_ids_list], dtype=np.int64)

    @property
    def has_candidates(self) -> bool:
        return self.candidates is not None


def load_retrieval_suite_npz(npz_path: Path, *, default_variant: str | None = None) -> RetrievalSuiteData:
    with np.load(npz_path, allow_pickle=False) as data:
        files = set(data.files)
        ids_flat = np.asarray(data["ids"], dtype=np.int64)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
        n = int(len(offsets) - 1)
        token_ids_list = tuple(
            np.ascontiguousarray(ids_flat[offsets[i] : offsets[i + 1]], dtype=np.int64)
            for i in range(n)
        )
        has_cands = bool(np.asarray(data["has_candidates"]).item()) if "has_candidates" in files else True
        cands = np.asarray(data["candidates"], dtype=np.int64) if (has_cands and "candidates" in files) else None
        golds = np.asarray(data["golds"], dtype=np.int64)
        ex_ids = np.asarray(data["ex_ids"], dtype=np.int64)
        res = np.asarray(data["residues"], dtype=np.int64)
        ph8 = (res % 8).astype(np.int8)

        if "variants" in files:
            variants = tuple(str(v) for v in data["variants"].tolist())
        elif "template_id" in files:
            tid = str(np.asarray(data["template_id"]).item())
            variants = tuple(tid for _ in range(n))
        else:
            variants = tuple((default_variant or npz_path.stem) for _ in range(n))

        src_pos = np.asarray(data["source_positions"], dtype=np.int64) if "source_positions" in files else None
        val_pos = np.asarray(data["value_positions"], dtype=np.int64) if "value_positions" in files else None
        sc_pos = np.asarray(data["scoring_positions"], dtype=np.int64) if "scoring_positions" in files else None
        dkv = np.asarray(data["delta_kv"], dtype=np.int16) if "delta_kv" in files else None
        if dkv is None and src_pos is not None and val_pos is not None:
            dkv = (val_pos - src_pos).astype(np.int16)

    return RetrievalSuiteData(
        token_ids_list=token_ids_list,
        candidates=cands,
        gold_value_token_id=golds,
        base_ex_id=ex_ids,
        residue=res,
        phase_mod8=ph8,
        variant=variants,
        source_positions=src_pos,
        value_positions=val_pos,
        scoring_positions=sc_pos,
        delta_kv=dkv,
    )


def compute_prompt_order_sha256(suite: RetrievalSuiteData) -> str:
    """Canonical SHA-256 fingerprint over prompt order, token IDs, targets, and candidates."""
    h = hashlib.sha256()
    h.update(f"n={suite.n_samples}|".encode("utf-8"))
    for i in range(suite.n_samples):
        toks = suite.token_ids_list[i]
        header = (
            f"{int(suite.base_ex_id[i])}:{int(suite.residue[i])}:{suite.variant[i]}:"
            f"{int(suite.gold_value_token_id[i])}:{len(toks)}|"
        )
        h.update(header.encode("utf-8"))
        h.update(toks.astype(np.int64).tobytes())
        if suite.candidates is not None:
            h.update(np.ascontiguousarray(suite.candidates[i], dtype=np.int64).tobytes())
        else:
            h.update(b"NO_CANDIDATES|")
    return h.hexdigest()


@torch.inference_mode()
def evaluate_retrieval_suite(
    model: nn.Module,
    suite: RetrievalSuiteData,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cuda",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Zero-hook, exact-length zero-padding evaluation for retrieval and CF suites."""
    model.eval()
    _assert_zero_hooks(model, context="before evaluate_retrieval_suite")

    n = suite.n_samples
    full_correct = np.zeros(n, dtype=np.bool_)
    cand_correct = np.zeros(n, dtype=np.bool_) if suite.has_candidates else None
    gold_nll = np.zeros(n, dtype=np.float32)
    gold_prob = np.zeros(n, dtype=np.float32)

    lengths = suite.seq_lengths
    by_len: dict[int, list[int]] = {}
    for idx_i, l_i in enumerate(lengths.tolist()):
        by_len.setdefault(l_i, []).append(idx_i)

    for l_val in sorted(by_len.keys()):
        indices = by_len[l_val]
        eff_bs = batch_size if l_val <= 450 else min(batch_size, 32)
        for b0 in range(0, len(indices), eff_bs):
            batch_idx = indices[b0 : b0 + eff_bs]
            x_np = np.stack([suite.token_ids_list[i] for i in batch_idx], axis=0)
            x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)

            last_h = model.model(x).last_hidden_state[:, -1, :]
            logits = model.lm_head(last_h).float()

            gv_np = suite.gold_value_token_id[batch_idx]
            gv = torch.from_numpy(gv_np).to(device=device, dtype=torch.long)
            full_correct[batch_idx] = (logits.argmax(dim=-1) == gv).cpu().numpy()

            if suite.candidates is not None and cand_correct is not None:
                c_ids = torch.from_numpy(suite.candidates[batch_idx]).to(device=device, dtype=torch.long)
                c_logits = torch.gather(logits, 1, c_ids)
                pred_c_tok = torch.gather(c_ids, 1, c_logits.argmax(dim=-1)[:, None]).squeeze(1)
                cand_correct[batch_idx] = (pred_c_tok == gv).cpu().numpy()

            logp = F.log_softmax(logits, dim=-1)
            gn = -logp.gather(1, gv[:, None]).squeeze(1)
            gold_nll[batch_idx] = gn.cpu().numpy()
            gold_prob[batch_idx] = torch.exp(-gn).cpu().numpy()

    _assert_zero_hooks(model, context="after evaluate_retrieval_suite")

    arrays: dict[str, np.ndarray] = {
        "full_correct": full_correct,
        "has_candidates": np.array(suite.has_candidates, dtype=np.bool_),
        "gold_nll": gold_nll,
        "gold_prob": gold_prob,
        "base_ex_id": suite.base_ex_id.astype(np.int64),
        "phase_mod8": suite.phase_mod8.astype(np.int8),
        "residue": suite.residue.astype(np.int16),
    }
    if cand_correct is not None:
        arrays["cand_correct"] = cand_correct
    if suite.source_positions is not None:
        arrays["source_positions"] = suite.source_positions.astype(np.int64)
    if suite.value_positions is not None:
        arrays["value_positions"] = suite.value_positions.astype(np.int64)
    if suite.scoring_positions is not None:
        arrays["scoring_positions"] = suite.scoring_positions.astype(np.int64)
    if suite.delta_kv is not None:
        arrays["delta_kv"] = suite.delta_kv.astype(np.int16)

    ph8 = suite.phase_mod8
    per_phase_full = {
        str(r): float(full_correct[ph8 == r].mean()) if np.any(ph8 == r) else None for r in range(8)
    }
    per_phase_cand = (
        {str(r): float(cand_correct[ph8 == r].mean()) if np.any(ph8 == r) else None for r in range(8)}
        if cand_correct is not None
        else None
    )
    summary = {
        "n_samples": int(n),
        "has_candidates": bool(suite.has_candidates),
        "prompt_order_sha256": compute_prompt_order_sha256(suite),
        "full_mean": float(full_correct.mean()),
        "cand_mean": float(cand_correct.mean()) if cand_correct is not None else None,
        "gold_nll_mean": float(gold_nll.mean()),
        "gold_prob_mean": float(gold_prob.mean()),
        "per_phase_full": per_phase_full,
        "per_phase_cand": per_phase_cand,
    }
    return arrays, summary


# ---------------------------------------------------------------------------
# 2. Token-Weighted NL Evaluation with Exact Context Controls (`full`/`ctx512`/`local_t16`)
# ---------------------------------------------------------------------------


def _build_local_only_bias(
    seq_len: int, *, local_t: int, n_chunks: int | None, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    t = torch.arange(seq_len, device=device)[:, None]
    u = torch.arange(seq_len, device=device)[None, :]
    local_keep = (u <= t) & (u > t - local_t)
    if n_chunks is not None:
        keep = torch.cat([torch.zeros((seq_len, n_chunks), device=device, dtype=torch.bool), local_keep], dim=1)
    else:
        keep = local_keep
    bias = torch.zeros(keep.shape, device=device, dtype=dtype)
    bias.masked_fill_(~keep, float("-inf"))
    return bias[None, None]


def _rescsa_attention_forward_control(
    att: Any,
    hidden_states: torch.Tensor,
    *,
    pos_offset: int = 0,
    local_only: bool = False,
) -> torch.Tensor:
    from rescsa.model.attention import _ac_dtype, apply_rope, build_rope_cache

    bsz, seq_len, dim = hidden_states.shape
    dev = hidden_states.device
    pos = torch.arange(seq_len, device=dev) + int(pos_offset)

    if att.full_attention:
        q = att.q_norm(att.q_proj(hidden_states).view(bsz, seq_len, att.num_heads, att.head_dim)).to(_ac_dtype(hidden_states))
        cos, sin = build_rope_cache(pos, att.head_dim, att.config.theta, q.dtype)
        q = apply_rope(q, cos[None, :, None, :], sin[None, :, None, :]).transpose(1, 2)
        k = att.k_norm(att.k_proj(hidden_states).view(bsz, seq_len, att.head_dim))
        k = apply_rope(k.to(_ac_dtype(k)), cos[None, :, :], sin[None, :, :]).unsqueeze(1)
        v = att.v_proj(hidden_states).view(bsz, seq_len, att.head_dim).unsqueeze(1)
        if local_only:
            bias = _build_local_only_bias(seq_len, local_t=att.T, n_chunks=None, device=dev, dtype=q.dtype)
            with sdpa_kernel(
                [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                set_priority=True,
            ):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, scale=att.scaling, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0, scale=att.scaling, enable_gqa=True)
        return att.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, att.num_heads * att.head_dim))

    if pos_offset % att.S != 0:
        raise ValueError(f"ctx512 requires pos_offset % S == 0; got pos_offset={pos_offset}, S={att.S}")
    n_chunks = seq_len // att.S
    q = att.q_norm(att.q_proj(hidden_states).view(bsz, seq_len, att.num_heads, att.head_dim))
    q = q.to(_ac_dtype(q))
    cos, sin = build_rope_cache(pos, att.head_dim, att.config.theta, q.dtype)
    q = apply_rope(q, cos[None, :, None, :], sin[None, :, None, :]).transpose(1, 2)

    hw = hidden_states[:, : n_chunks * att.S].reshape(bsz, n_chunks, att.W, dim)
    alpha_k = att.window_gates(hw, "K")
    alpha_v = att.window_gates(hw, "V")
    payload_k = att.c_k(hw)
    payload_v = att.c_v(hw)
    if alpha_k is None:
        k_bar, v_bar = payload_k.mean(dim=2), payload_v.mean(dim=2)
    else:
        k_bar = torch.einsum("bjw,bjwd->bjd", alpha_k, payload_k)
        v_bar = torch.einsum("bjw,bjwd->bjd", alpha_v, payload_v)
    if att.variant == "C3":
        k_bar, v_bar = att.apply_residual(k_bar, v_bar, hw.mean(dim=2))
    k_bar = att.k_norm(k_bar)
    k_bar = k_bar.to(_ac_dtype(k_bar))
    entry_pos = torch.arange(n_chunks, device=dev) * att.S + int(pos_offset)
    ecos, esin = build_rope_cache(entry_pos, att.head_dim, att.config.theta, k_bar.dtype)
    k_hat = apply_rope(k_bar, ecos, esin)

    k_loc = att.k_norm(att.k_proj(hidden_states).view(bsz, seq_len, att.head_dim))
    k_loc = apply_rope(k_loc.to(_ac_dtype(k_loc)), cos[None, :, :], sin[None, :, :])
    v_loc = att.v_proj(hidden_states).view(bsz, seq_len, att.head_dim)
    k_all = torch.cat([k_hat, k_loc], dim=1).unsqueeze(1)
    v_all = torch.cat([v_bar, v_loc], dim=1).unsqueeze(1)

    bias = (
        _build_local_only_bias(seq_len, local_t=att.T, n_chunks=n_chunks, device=dev, dtype=q.dtype)
        if local_only
        else att.bias_mask(seq_len, dev, q.dtype)
    )
    with sdpa_kernel(
        [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
        set_priority=True,
    ):
        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=bias, dropout_p=0.0, scale=att.scaling, enable_gqa=True)
    return att.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, att.num_heads * att.head_dim))


@contextlib.contextmanager
def _temporary_context_mode(model: nn.Module, context_mode: str, *, pos_offset: int = 0):
    _assert_zero_hooks(model, context=f"before context_mode={context_mode}")
    if context_mode == "full":
        yield model
        return
    local_only = context_mode == "local_t16"
    saved = []
    try:
        for layer in model.model.layers:
            att = layer.self_attn
            had = "forward" in att.__dict__
            saved.append((att, had, att.__dict__.get("forward")))

            def _make_wrap(a: Any):
                return lambda hs: _rescsa_attention_forward_control(
                    a, hs, pos_offset=pos_offset if context_mode == "ctx512" else 0, local_only=local_only
                )

            att.forward = _make_wrap(att)
        yield model
    finally:
        for att, had, orig in saved:
            if had:
                att.forward = orig
            else:
                att.__dict__.pop("forward", None)
        _assert_zero_hooks(model, context=f"after context_mode={context_mode}")


@torch.inference_mode()
def evaluate_nl_corpus(
    model: nn.Module,
    input_ids_2d: np.ndarray,
    *,
    context_mode: str = "full",
    batch_size: int = 8,
    lm_head_chunk_size: int = 256,
    device: str | torch.device = "cuda",
    ctx512_len: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arr = np.asarray(input_ids_2d, dtype=np.int64)
    n_docs, seq_len = arr.shape
    f_start, f_end = 1, seq_len
    s_start, s_end = seq_len - ctx512_len + 1, seq_len

    full_nll_sum = np.full(n_docs, np.nan, dtype=np.float64)
    full_n_toks = np.zeros(n_docs, dtype=np.int64)
    suffix_nll_sum = np.zeros(n_docs, dtype=np.float64)
    suffix_n_toks = np.full(n_docs, s_end - s_start, dtype=np.int64)

    for b0 in range(0, n_docs, batch_size):
        b1 = min(b0 + batch_size, n_docs)
        x_full = torch.from_numpy(arr[b0:b1]).to(device=device, dtype=torch.long)
        if context_mode == "ctx512":
            pos_offset = seq_len - ctx512_len
            x_eff = x_full[:, pos_offset:]
        else:
            pos_offset = 0
            x_eff = x_full

        with _temporary_context_mode(model, context_mode, pos_offset=pos_offset):
            hidden = model.model(x_eff).last_hidden_state

        h_pred = hidden[:, :-1, :]
        targets = x_eff[:, 1:]
        b_cur, n_slots, _ = h_pred.shape
        slot_losses = np.empty((b_cur, n_slots), dtype=np.float64)
        for c0 in range(0, n_slots, lm_head_chunk_size):
            c1 = min(c0 + lm_head_chunk_size, n_slots)
            logits = model.lm_head(h_pred[:, c0:c1, :]).float()
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[:, c0:c1].reshape(-1), reduction="none")
            slot_losses[:, c0:c1] = ce.view(b_cur, c1 - c0).double().cpu().numpy()

        abs_start = pos_offset + 1
        suffix_nll_sum[b0:b1] = slot_losses[:, s_start - abs_start : s_end - abs_start].sum(axis=1)
        if context_mode != "ctx512":
            full_nll_sum[b0:b1] = slot_losses[:, f_start - abs_start : f_end - abs_start].sum(axis=1)
            full_n_toks[b0:b1] = f_end - f_start

    def _agg(ns: np.ndarray, nt: np.ndarray) -> dict[str, Any]:
        tot_t = int(nt.sum())
        mean_nll = float(ns.sum()) / float(tot_t)
        return {"n_docs": int(len(ns)), "total_target_tokens": tot_t, "nll": mean_nll, "ppl": float(math.exp(mean_nll))}

    arrays = {
        "full_nll_sum": full_nll_sum,
        "full_n_target_tokens": full_n_toks,
        "suffix_nll_sum": suffix_nll_sum,
        "suffix_n_target_tokens": suffix_n_toks,
    }
    summary = {
        "context_mode": context_mode,
        "full": _agg(full_nll_sum, full_n_toks) if context_mode != "ctx512" else None,
        "suffix": _agg(suffix_nll_sum, suffix_n_toks),
    }
    return arrays, summary


def _load_model_with_optional_patch(
    base_ckpt: Path,
    patch_path: Path | None,
    *,
    rescsa_repo: Path | None,
    device: str,
) -> tuple[nn.Module, str]:
    if rescsa_repo is not None:
        repo_s = str(rescsa_repo.resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
    from rescsa.model import ResCSAForCausalLM

    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model = ResCSAForCausalLM(ck["config"]).to(device="cpu", dtype=torch.bfloat16)
    model.load_state_dict(ck["model"], strict=True)
    if patch_path is not None:
        patch_tensors = safetensors_load_file(str(patch_path), device="cpu")
        pmap = dict(model.named_parameters())
        with torch.no_grad():
            for k, val in patch_tensors.items():
                if "q_norm" in k or "k_norm" in k:
                    raise AssertionError(f"REDLINE VIOLATION: patch touches QK-norm tensor {k}")
                pmap[k].data.copy_(val.to(dtype=pmap[k].dtype))
    sd_sha = _state_dict_sha256(model.state_dict())
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _assert_zero_hooks(model, context="after _load_model_with_optional_patch")
    return model, sd_sha


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-hook evaluator for retrieval/counterfactual CSR NPZ suites and NL perplexity."
    )
    parser.add_argument("--base-ckpt", type=Path, required=True, help="Path to upstream base checkpoint (.pt).")
    parser.add_argument(
        "--patch-path",
        type=Path,
        default=None,
        help="Optional .safetensors static weight patch to apply before evaluation.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Optional Qwen3-0.6B tokenizer directory recorded for provenance checks.",
    )
    parser.add_argument(
        "--rescsa-repo",
        type=Path,
        default=None,
        help="Optional path to local clone of ShengenWu/phase-sensitive-kv.",
    )
    parser.add_argument("--dataset-npz", type=Path, required=True, help="Input retrieval/CF or NL dataset .npz.")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "nl"],
        default="retrieval",
        help="Evaluation mode: retrieval (incl. Task C CF) or nl (token-weighted PPL).",
    )
    parser.add_argument(
        "--context-mode",
        choices=["full", "ctx512", "local_t16"],
        default="full",
        help="Context mode for --mode nl (default: full).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 64 retrieval / 8 nl).")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available else cpu).",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON summary.")
    parser.add_argument("--output-npz", type=Path, default=None, help="Optional path to write per-sample NPZ outputs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_deterministic(seed=0)
    model, sd_sha = _load_model_with_optional_patch(
        args.base_ckpt, args.patch_path, rescsa_repo=args.rescsa_repo, device=args.device
    )

    t0 = time.perf_counter()
    if args.mode == "retrieval":
        suite = load_retrieval_suite_npz(args.dataset_npz)
        arrays, summary = evaluate_retrieval_suite(
            model, suite, batch_size=args.batch_size or 64, device=args.device
        )
    else:
        with np.load(args.dataset_npz, allow_pickle=False) as z:
            input_ids_2d = np.asarray(z["input_ids"], dtype=np.int64)
        arrays, summary = evaluate_nl_corpus(
            model,
            input_ids_2d,
            context_mode=args.context_mode,
            batch_size=args.batch_size or 8,
            device=args.device,
        )
    elapsed = time.perf_counter() - t0

    if args.output_npz is not None:
        args.output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output_npz, **arrays)

    report = {
        "mode": args.mode,
        "dataset_file": args.dataset_npz.name,
        "dataset_sha256": _sha256_file(args.dataset_npz),
        "base_ckpt_sha256": _sha256_file(args.base_ckpt),
        "patch_sha256": _sha256_file(args.patch_path) if args.patch_path is not None else None,
        "state_dict_sha256": sd_sha,
        "tokenizer_provided": args.tokenizer_dir is not None,
        "total_hooks": 0,
        "elapsed_sec": round(elapsed, 3),
        "summary": summary,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
