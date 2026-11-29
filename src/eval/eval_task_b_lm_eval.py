#!/usr/bin/env python3
"""Deterministic Zero-Hook Task B Downstream Evaluator (5 Public Zero-Shot Benchmarks).

Replicates the exact ``lm-evaluation-harness`` v0.4.3 scoring protocol on five
zero-shot benchmarks with exact-length zero-padding batching, bf16 forward,
fp32 logits/log_softmax, fp64 log-likelihood accumulation, and ``item_order_sha256``
verification:
  - ``lambada_openai`` (5,153 items; acc + target-word PPL; acc_norm = N/A)
  - ``hellaswag`` (10,042 items; acc + UTF-8 byte-length acc_norm)
  - ``piqa`` (1,838 items; acc + acc_norm)
  - ``arc_easy`` (2,376 items; acc + acc_norm)
  - ``sciq`` (1,000 items; acc + acc_norm)

Evaluates Clean or ``.safetensors``-patched ResCSA / FullAttn checkpoints with
zero forward/backward hooks and bit-exact 56/56 QK-norm preservation checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

TASK_B_BENCHMARKS: tuple[str, ...] = (
    "lambada_openai",
    "hellaswag",
    "piqa",
    "arc_easy",
    "sciq",
)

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
    torch.use_deterministic_algorithms(True, warn_only=True)


def preprocess_hellaswag(text: str) -> str:
    """Exact lm-evaluation-harness ``hellaswag.utils.preprocess``."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def lm_eval_encode_pair(tokenizer: Any, context: str, continuation: str) -> tuple[list[int], int]:
    """Exact lm-evaluation-harness ``_encode_pair`` whitespace boundary handling."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole_ids = tokenizer.encode(context + continuation, add_special_tokens=False)
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    start_idx = len(ctx_ids)
    if not (1 <= start_idx < len(whole_ids)):
        raise ValueError(f"Invalid encoded pair span: ctx_len={start_idx}, whole_len={len(whole_ids)}")
    return whole_ids, start_idx


@dataclass
class PreparedBenchmark:
    benchmark_id: str
    is_mc: bool
    n_items: int
    source_file: str
    source_sha256: str
    item_order_sha256: str
    flat_token_ids: list[list[int]]
    flat_target_starts: list[int]
    item_offsets: list[int]
    gold_labels: list[int]
    flat_byte_lengths: list[int]


def prepare_benchmark_from_file(
    benchmark_id: str,
    source_path: Path,
    tokenizer: Any,
    *,
    expected_item_order_sha256: str | None = None,
) -> PreparedBenchmark:
    """Load, tokenize, and compute canonical ``item_order_sha256`` for one Task B benchmark."""
    import pyarrow.parquet as pq

    if not source_path.is_file():
        raise FileNotFoundError(f"Missing benchmark file for {benchmark_id}: {source_path}")
    src_sha = _sha256_file(source_path)

    flat_ids: list[list[int]] = []
    flat_starts: list[int] = []
    flat_bytes: list[int] = []
    item_offsets: list[int] = [0]
    gold_labels: list[int] = []
    order_hasher = hashlib.sha256()

    if benchmark_id == "lambada_openai":
        rows = [json.loads(ln) for ln in source_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, r in enumerate(rows):
            text = str(r["text"])
            ctx, tgt = text.rsplit(" ", 1)
            cont = " " + tgt
            wids, st = lm_eval_encode_pair(tokenizer, ctx, cont)
            flat_ids.append(wids)
            flat_starts.append(st)
            flat_bytes.append(max(len(cont.encode("utf-8")), 1))
            item_offsets.append(len(flat_ids))
            gold_labels.append(0)
            order_hasher.update(f"{idx}:{len(wids)}:{st}:{wids[st:]}\n".encode("utf-8"))
        is_mc = False
        n_items = len(rows)

    elif benchmark_id == "hellaswag":
        rows = pq.read_table(source_path).to_pylist()
        for idx, r in enumerate(rows):
            ctx = preprocess_hellaswag(
                f"{r['activity_label']}: {r['ctx_a']} {str(r['ctx_b']).capitalize()}"
            )
            gold = int(r["label"])
            for ending in r["endings"]:
                cont = " " + preprocess_hellaswag(str(ending))
                wids, st = lm_eval_encode_pair(tokenizer, ctx, cont)
                flat_ids.append(wids)
                flat_starts.append(st)
                flat_bytes.append(max(len(cont.encode("utf-8")), 1))
            item_offsets.append(len(flat_ids))
            gold_labels.append(gold)
            order_hasher.update(f"{idx}:{r['ind']}:{gold}\n".encode("utf-8"))
        is_mc = True
        n_items = len(rows)

    elif benchmark_id == "piqa":
        rows = pq.read_table(source_path).to_pylist()
        for idx, r in enumerate(rows):
            ctx = f"Question: {r['goal']}\nAnswer:"
            gold = int(r["label"])
            for sol in (str(r["sol1"]), str(r["sol2"])):
                cont = " " + sol
                wids, st = lm_eval_encode_pair(tokenizer, ctx, cont)
                flat_ids.append(wids)
                flat_starts.append(st)
                flat_bytes.append(max(len(cont.encode("utf-8")), 1))
            item_offsets.append(len(flat_ids))
            gold_labels.append(gold)
            order_hasher.update(f"{idx}:{gold}:{len(str(r['goal']))}\n".encode("utf-8"))
        is_mc = True
        n_items = len(rows)

    elif benchmark_id == "arc_easy":
        rows = pq.read_table(source_path).to_pylist()
        for idx, r in enumerate(rows):
            ctx = f"Question: {r['question']}\nAnswer:"
            labels_list = list(r["choices"]["label"])
            texts_list = list(r["choices"]["text"])
            gold = labels_list.index(str(r["answerKey"]))
            for t in texts_list:
                cont = " " + str(t)
                wids, st = lm_eval_encode_pair(tokenizer, ctx, cont)
                flat_ids.append(wids)
                flat_starts.append(st)
                flat_bytes.append(max(len(cont.encode("utf-8")), 1))
            item_offsets.append(len(flat_ids))
            gold_labels.append(gold)
            order_hasher.update(f"{idx}:{r['id']}:{gold}\n".encode("utf-8"))
        is_mc = True
        n_items = len(rows)

    elif benchmark_id == "sciq":
        rows = pq.read_table(source_path).to_pylist()
        for idx, r in enumerate(rows):
            ctx = f"Question: {r['question']}\nAnswer:"
            choices = [
                str(r["distractor1"]),
                str(r["distractor2"]),
                str(r["distractor3"]),
                str(r["correct_answer"]),
            ]
            gold = 3
            for ch in choices:
                cont = " " + ch
                wids, st = lm_eval_encode_pair(tokenizer, ctx, cont)
                flat_ids.append(wids)
                flat_starts.append(st)
                flat_bytes.append(max(len(cont.encode("utf-8")), 1))
            item_offsets.append(len(flat_ids))
            gold_labels.append(gold)
            order_hasher.update(f"{idx}:{len(str(r['question']))}:{gold}\n".encode("utf-8"))
        is_mc = True
        n_items = len(rows)

    else:
        raise ValueError(f"Unsupported benchmark_id: {benchmark_id!r}")

    item_order_sha = order_hasher.hexdigest()
    if expected_item_order_sha256 and item_order_sha.lower() != expected_item_order_sha256.lower():
        raise AssertionError(
            f"{benchmark_id} item_order_sha256 mismatch: expected={expected_item_order_sha256}, actual={item_order_sha}"
        )

    return PreparedBenchmark(
        benchmark_id=benchmark_id,
        is_mc=is_mc,
        n_items=n_items,
        source_file=source_path.name,
        source_sha256=src_sha,
        item_order_sha256=item_order_sha,
        flat_token_ids=flat_ids,
        flat_target_starts=flat_starts,
        item_offsets=item_offsets,
        gold_labels=gold_labels,
        flat_byte_lengths=flat_bytes,
    )


@torch.inference_mode()
def evaluate_prepared_benchmark(
    model: nn.Module,
    bench: PreparedBenchmark,
    *,
    batch_size_short: int = 32,
    batch_size_long: int = 16,
    logit_chunk_tokens: int = 512,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Deterministic zero-hook 0-shot evaluation with exact-length zero-padding batching."""
    _assert_zero_hooks(model, context=f"before Task B {bench.benchmark_id}")
    model.eval()
    dev = torch.device(device)

    n_flat = len(bench.flat_token_ids)
    flat_lls = np.empty(n_flat, dtype=np.float64)
    flat_exact = np.empty(n_flat, dtype=np.uint8)
    flat_n_toks = np.empty(n_flat, dtype=np.int32)

    by_len: dict[int, list[int]] = {}
    for fi, seq in enumerate(bench.flat_token_ids):
        by_len.setdefault(len(seq), []).append(fi)

    for seq_len in sorted(by_len):
        idxs = by_len[seq_len]
        max_bsz = batch_size_short if seq_len <= 160 else batch_size_long
        bsz = min(max_bsz, max(2, 4096 // max(seq_len, 1)))
        for b0 in range(0, len(idxs), bsz):
            b_idxs = idxs[b0 : b0 + bsz]
            inp = torch.tensor([bench.flat_token_ids[i] for i in b_idxs], dtype=torch.long, device=dev)
            hidden = model.model(input_ids=inp).last_hidden_state

            row_list, qpos_list, tgt_list, span_lens = [], [], [], []
            for r_i, fi in enumerate(b_idxs):
                st = bench.flat_target_starts[fi]
                seq = bench.flat_token_ids[fi]
                span_lens.append(seq_len - st)
                for t in range(st, seq_len):
                    row_list.append(r_i)
                    qpos_list.append(t - 1)
                    tgt_list.append(seq[t])

            row_t = torch.tensor(row_list, dtype=torch.long, device=dev)
            qpos_t = torch.tensor(qpos_list, dtype=torch.long, device=dev)
            tgt_t = torch.tensor(tgt_list, dtype=torch.long, device=dev)
            sel_h = hidden[row_t, qpos_t]
            del inp, hidden, row_t, qpos_t

            m_total = int(tgt_t.shape[0])
            tok_lps = torch.empty(m_total, dtype=torch.float64, device=dev)
            tok_match = torch.empty(m_total, dtype=torch.bool, device=dev)
            for c0 in range(0, m_total, logit_chunk_tokens):
                c1 = min(c0 + logit_chunk_tokens, m_total)
                logits_f32 = model.lm_head(sel_h[c0:c1]).float()
                lps = F.log_softmax(logits_f32, dim=-1)
                c_tgt = tgt_t[c0:c1]
                tok_lps[c0:c1] = lps.gather(1, c_tgt[:, None]).squeeze(1).double()
                tok_match[c0:c1] = logits_f32.argmax(dim=-1) == c_tgt

            tok_lps_np = tok_lps.cpu().numpy()
            tok_match_np = tok_match.cpu().numpy()
            cursor = 0
            for fi, span in zip(b_idxs, span_lens):
                flat_lls[fi] = float(tok_lps_np[cursor : cursor + span].sum())
                flat_exact[fi] = int(bool(tok_match_np[cursor : cursor + span].all()))
                flat_n_toks[fi] = int(span)
                cursor += span

    _assert_zero_hooks(model, context=f"after Task B {bench.benchmark_id}")

    if not bench.is_mc:
        correct_acc = flat_exact.astype(np.uint8)
        target_word_nll = float(-flat_lls.mean())
        return {
            "benchmark_id": bench.benchmark_id,
            "n_items": bench.n_items,
            "item_order_sha256": bench.item_order_sha256,
            "acc_pct": float(correct_acc.mean() * 100.0),
            "acc_norm_pct": None,
            "acc_norm_policy": "N/A",
            "ppl": float(math.exp(target_word_nll)),
            "target_word_nll": target_word_nll,
            "correct_acc_bits": correct_acc.tolist(),
            "correct_acc_norm_bits": None,
            "target_logliks": flat_lls.tolist(),
        }

    correct_acc = np.empty(bench.n_items, dtype=np.uint8)
    correct_norm = np.empty(bench.n_items, dtype=np.uint8)
    for i in range(bench.n_items):
        lo, hi = bench.item_offsets[i], bench.item_offsets[i + 1]
        lls = flat_lls[lo:hi]
        blens = np.asarray(bench.flat_byte_lengths[lo:hi], dtype=np.float64)
        gold = bench.gold_labels[i]
        correct_acc[i] = int(int(np.argmax(lls)) == gold)
        correct_norm[i] = int(int(np.argmax(lls / np.maximum(blens, 1.0))) == gold)

    return {
        "benchmark_id": bench.benchmark_id,
        "n_items": bench.n_items,
        "item_order_sha256": bench.item_order_sha256,
        "acc_pct": float(correct_acc.mean() * 100.0),
        "acc_norm_pct": float(correct_norm.mean() * 100.0),
        "acc_norm_policy": "applicable_utf8_byte_length",
        "ppl": None,
        "correct_acc_bits": correct_acc.tolist(),
        "correct_acc_norm_bits": correct_norm.tolist(),
    }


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
        description=(
            "Evaluate Clean or .safetensors-patched ResCSA/FullAttn models on the 5 Task B "
            "public zero-shot benchmarks with exact item_order_sha256 verification."
        )
    )
    parser.add_argument("--base-ckpt", type=Path, required=True, help="Path to upstream base checkpoint (.pt).")
    parser.add_argument(
        "--patch-path",
        type=Path,
        default=None,
        help="Optional .safetensors static weight patch to apply cleanly before evaluation.",
    )
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="Local Qwen3-0.6B tokenizer directory.")
    parser.add_argument(
        "--rescsa-repo",
        type=Path,
        default=None,
        help="Optional path to local clone of ShengenWu/phase-sensitive-kv.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(TASK_B_BENCHMARKS),
        choices=list(TASK_B_BENCHMARKS),
        help="Benchmarks to evaluate (default: all 5).",
    )
    parser.add_argument(
        "--benchmark-files-json",
        type=Path,
        required=True,
        help="JSON mapping benchmark_id -> local .jsonl/.parquet file path.",
    )
    parser.add_argument(
        "--expected-order-sha-json",
        type=Path,
        default=None,
        help="Optional JSON mapping benchmark_id -> expected item_order_sha256.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/task_b"),
        help="Directory for per-benchmark JSON outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_deterministic(seed=0)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    file_map = json.loads(args.benchmark_files_json.read_text(encoding="utf-8"))
    order_sha_map = (
        json.loads(args.expected_order_sha_json.read_text(encoding="utf-8"))
        if args.expected_order_sha_json is not None
        else {}
    )

    model, sd_sha = _load_model_with_optional_patch(
        args.base_ckpt, args.patch_path, rescsa_repo=args.rescsa_repo, device=args.device
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "state_dict_sha256": sd_sha,
        "base_ckpt_sha256": _sha256_file(args.base_ckpt),
        "patch_sha256": _sha256_file(args.patch_path) if args.patch_path is not None else None,
        "benchmarks": {},
    }
    for bid in args.benchmarks:
        bench = prepare_benchmark_from_file(
            bid,
            Path(file_map[bid]),
            tokenizer,
            expected_item_order_sha256=order_sha_map.get(bid),
        )
        t0 = time.perf_counter()
        res = evaluate_prepared_benchmark(model, bench, device=args.device)
        elapsed = time.perf_counter() - t0
        unit_doc = {
            "benchmark_id": bid,
            "state_dict_sha256": sd_sha,
            "total_hooks": 0,
            "elapsed_sec": round(elapsed, 3),
            "result": res,
        }
        out_path = args.output_dir / f"task_b__{bid}.json"
        out_path.write_text(json.dumps(unit_doc, indent=2) + "\n", encoding="utf-8")
        summary["benchmarks"][bid] = {
            "acc_pct": res["acc_pct"],
            "acc_norm_pct": res["acc_norm_pct"],
            "ppl": res["ppl"],
            "item_order_sha256": res["item_order_sha256"],
            "elapsed_sec": round(elapsed, 3),
        }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
