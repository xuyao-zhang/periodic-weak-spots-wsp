#!/usr/bin/env python3
"""Build the FineWeb-Edu calibration set (`fw_cal_L2048.npz`) for zero-gradient WSP editing.

Upstream sources (not redistributed in this repository):
  - Dataset: ``HuggingFaceFW/fineweb-edu`` (``sample-10BT``, pinned revision
    ``87f09149ef4734204d70ed1d046ddc9ca3f2b8f9``, shard ``sample/10BT/013_00000.parquet``,
    LFS SHA-256 ``b393f51fefab26cd6f4c8f65707c1924f6666c4961a0ebebe04bb57f7ec832de``;
    ODC-BY 1.0 License).
  - Tokenizer only: ``Qwen/Qwen3-0.6B`` rev ``9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439``
    (Apache-2.0; official pretrained Qwen3 weights are NEVER downloaded or used).

Construction rules (exact paper pipeline):
  - Streams documents strictly within the first ``12,000,000`` tokens (the held-out
    ``VAL_TOKENS`` validation prefix from ``rescsa/data/prepare_data.py``, counting
    ``len(ids) + 1`` tokens per document to include the delimiter EOS), guaranteeing
    strict separation from pretraining tokens.
  - Keeps only single continuous documents with ``>= seq_len`` (default ``2048``) Qwen3
    tokens, taking one contiguous prefix slice ``[0:seq_len]`` per unique document.
  - Zero cross-document concatenation, zero artificial EOS (``151643``) insertion, zero
    perplexity or model-score filtering; skips any slice containing ``<|endoftext|>``.
  - Strict four-key deduplication across ``doc_id``, ``url``, stripped UTF-8 text SHA-256,
    and ``uint32`` token-slice SHA-256.
  - Deterministic permutation sampling with ``np.random.default_rng(20261110)`` selecting
    ``n_docs = 128`` unique documents for ``fw_cal`` (and optionally the next ``128``
    disjoint documents for ``fw_dev`` if ``--output-dev-npz`` is given).

Reproducibility & SHA-256 note:
  Although this script pins the dataset repository, shard, Git revision, tokenizer
  revision, token-prefix cap, filtering rules, and RNG seed used in the paper, an external
  rebuild may exhibit minor document-order or archive-level differences compared against
  our recorded original ``fw_cal_L2048.npz`` SHA-256
  (``f84626244941108b7708f1eb07cd44e0645fce43e421103399fcef11d48164c3``; raw ``input_ids``
  SHA-256 ``082a9ae27b4881bde38b46bd4c405d2611e0bf3d0df981a14622e424f389805d``) due to
  potential upstream Hugging Face dataset streaming shard order, revision/library
  differences, or ``.npz`` compression metadata. Users seeking the bit-exact paper weight
  patches (``patched_state_dict_sha256 = 9522d30b531e45cf...``) can directly download and
  apply the published ``.safetensors`` files from Hugging Face (see README Step 3A).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Pinned Paper Defaults (FineWeb-Edu sample-10BT + Qwen3-0.6B Tokenizer)
# ---------------------------------------------------------------------------

DEFAULT_DATASET_REPO = "HuggingFaceFW/fineweb-edu"
DEFAULT_DATASET_CONFIG = "sample-10BT"
DEFAULT_SHARD = "sample/10BT/013_00000.parquet"
DEFAULT_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
DEFAULT_SHARD_LFS_SHA256 = "b393f51fefab26cd6f4c8f65707c1924f6666c4961a0ebebe04bb57f7ec832de"

DEFAULT_TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
DEFAULT_TOKENIZER_REVISION = "9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439"
EOS_TOKEN_ID = 151643  # <|endoftext|>

DEFAULT_VAL_PREFIX_TOKEN_CAP = 12_000_000  # Exact VAL_TOKENS in rescsa/data/prepare_data.py
DEFAULT_SEED = 20261110
DEFAULT_N_DOCS = 128
DEFAULT_N_DEV_DOCS = 128
DEFAULT_SEQ_LEN = 2048
DEFAULT_BATCH_SIZE = 256

# Recorded original paper calibration split digests (from frozen manifest)
RECORDED_ORIGINAL_FW_CAL_NPZ_SHA256 = (
    "f84626244941108b7708f1eb07cd44e0645fce43e421103399fcef11d48164c3"
)
RECORDED_ORIGINAL_FW_CAL_INPUT_IDS_SHA256 = (
    "082a9ae27b4881bde38b46bd4c405d2611e0bf3d0df981a14622e424f389805d"
)
RECORDED_ORIGINAL_FW_DEV_NPZ_SHA256 = (
    "f57095907e14e0ae5e2c5f0909963d4257dd21ef3f4ac9fa56c91623af7ebc8c"
)


def compute_sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_sha256_text(text: str) -> str:
    """Compute lowercase hexadecimal UTF-8 SHA-256 digest of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_tokenizer_json(
    tokenizer_dir: Path,
    *,
    auto_download: bool,
    tokenizer_repo: str,
    tokenizer_revision: str,
    hub_token: str | None,
) -> Path:
    """Resolve local `tokenizer.json`, optionally downloading it from Hugging Face Hub."""
    if tokenizer_dir.is_file():
        return tokenizer_dir
    tok_json = tokenizer_dir / "tokenizer.json"
    if tok_json.is_file():
        return tok_json
    if not auto_download:
        raise FileNotFoundError(
            f"Tokenizer file not found at {tok_json}. "
            "Run `python scripts/download_upstream_assets.py --output-dir models` first, "
            "pass `--tokenizer-dir <path>`, or pass `--auto-download-tokenizer`."
        )

    from huggingface_hub import hf_hub_download

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    dl_kwargs: dict[str, Any] = {
        "repo_id": tokenizer_repo,
        "filename": "tokenizer.json",
        "revision": tokenizer_revision,
        "local_dir": str(tokenizer_dir),
    }
    if hub_token:
        dl_kwargs["token"] = hub_token
    downloaded = Path(hf_hub_download(**dl_kwargs))
    if not downloaded.is_file():
        raise FileNotFoundError(f"Failed to download tokenizer.json to {downloaded}")
    return downloaded


def _validate_npz_output_path(output_npz: Path, *, label: str) -> Path:
    """Require an explicit `.npz` suffix so `np.savez_compressed` never appends `.npz` implicitly."""
    path = Path(output_npz)
    if path.suffix.lower() != ".npz":
        raise ValueError(
            f"{label} must end with '.npz' (so numpy.savez_compressed writes to the exact "
            f"requested path without implicitly appending '.npz'), got: {path}"
        )
    return path


def _validate_split_output_paths(
    output_npz: Path,
    output_dev_npz: Path | None = None,
) -> tuple[Path, Path | None]:
    """Validate `.npz` suffixes and refuse overwriting when cal and dev resolve to the same path."""
    cal_path = _validate_npz_output_path(output_npz, label="--output-npz")
    if output_dev_npz is None:
        return cal_path, None
    dev_path = _validate_npz_output_path(output_dev_npz, label="--output-dev-npz")
    if cal_path.resolve() == dev_path.resolve():
        raise ValueError(
            f"Refusing to overwrite fw_cal with fw_dev: --output-npz ({cal_path}) and "
            f"--output-dev-npz ({dev_path}) resolve to the same path ({cal_path.resolve()})."
        )
    return cal_path, dev_path


def _save_and_validate_split(
    split_name: str,
    docs: list[dict[str, Any]],
    *,
    output_npz: Path,
    seq_len: int,
    expected_npz_sha256: str | None = None,
    expected_input_ids_sha256: str | None = None,
) -> dict[str, Any]:
    """Write a FineWeb-Edu `.npz` split and reload it to validate shape, dtype, and hashes."""
    output_npz = _validate_npz_output_path(output_npz, label=f"{split_name} output path")
    arr = np.stack([d["tokens"] for d in docs], axis=0).astype(np.uint32)
    if arr.shape != (len(docs), seq_len):
        raise AssertionError(f"Expected shape {(len(docs), seq_len)}, got {arr.shape}")
    if int((arr == EOS_TOKEN_ID).sum()) != 0:
        raise AssertionError(f"{split_name} contains unexpected EOS ({EOS_TOKEN_ID}) tokens.")

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    with output_npz.open("wb") as handle:
        np.savez_compressed(
            handle,
            input_ids=arr,
            doc_ids=np.asarray([d["doc_id"] for d in docs], dtype=str),
            doc_urls=np.asarray([d["url"] for d in docs], dtype=str),
            doc_dumps=np.asarray([d["dump"] for d in docs], dtype=str),
            doc_row_indices=np.asarray([d["row_index"] for d in docs], dtype=np.int64),
            doc_orig_token_lengths=np.asarray([d["orig_token_len"] for d in docs], dtype=np.int64),
            doc_text_sha256s=np.asarray([d["text_sha256"] for d in docs], dtype=str),
            doc_token_sha256s=np.asarray([d["token_sha256"] for d in docs], dtype=str),
            chunk_start_offsets=np.zeros(len(docs), dtype=np.int64),
            eos_token_id=np.int64(EOS_TOKEN_ID),
        )

    # Reload written archive to independently verify integrity.
    with np.load(output_npz, allow_pickle=False) as loaded:
        ids = loaded["input_ids"]
        if ids.shape != (len(docs), seq_len):
            raise AssertionError(f"Reloaded shape mismatch: {ids.shape} != {(len(docs), seq_len)}")
        if ids.dtype != np.uint32:
            raise AssertionError(f"Reloaded dtype mismatch: {ids.dtype} != uint32")
        eos_count = int((ids == EOS_TOKEN_ID).sum())
        if eos_count != 0:
            raise AssertionError(f"Reloaded {split_name} contains {eos_count} EOS tokens.")
        loaded_doc_ids = [str(x) for x in loaded["doc_ids"].tolist()]
        if len(set(loaded_doc_ids)) != len(docs):
            raise AssertionError(f"Duplicate doc_ids detected after reload in {split_name}.")
        if int(loaded["eos_token_id"]) != EOS_TOKEN_ID:
            raise AssertionError(f"Reloaded eos_token_id mismatch: {loaded['eos_token_id']}")
        input_ids_sha256 = hashlib.sha256(ids.tobytes()).hexdigest()

    file_sha256 = compute_sha256_file(output_npz)
    matches_npz_sha = (
        file_sha256.lower() == expected_npz_sha256.lower() if expected_npz_sha256 else None
    )
    matches_ids_sha = (
        input_ids_sha256.lower() == expected_input_ids_sha256.lower()
        if expected_input_ids_sha256
        else None
    )

    print(
        f"[OK] Wrote {split_name} -> {output_npz}\n"
        f"     shape={tuple(int(x) for x in arr.shape)}, dtype={arr.dtype}, "
        f"unique_docs={len(docs)}, eos_count={eos_count}, size={output_npz.stat().st_size:,} B\n"
        f"     npz_file_sha256  = {file_sha256}\n"
        f"     input_ids_sha256 = {input_ids_sha256}",
        flush=True,
    )
    if expected_npz_sha256:
        status_npz = "MATCH" if matches_npz_sha else "DIFFERS"
        print(
            f"     vs recorded paper {split_name} npz SHA-256 ({expected_npz_sha256}): {status_npz}",
            flush=True,
        )
    if expected_input_ids_sha256:
        status_ids = "MATCH" if matches_ids_sha else "DIFFERS"
        print(
            f"     vs recorded paper {split_name} input_ids SHA-256 "
            f"({expected_input_ids_sha256}): {status_ids}",
            flush=True,
        )
    if matches_npz_sha is False or matches_ids_sha is False:
        print(
            "[NOTE] Minor archive or document-order differences relative to the recorded original "
            "fw_cal_L2048.npz SHA-256 can arise from upstream Hugging Face streaming shard order, "
            "revision/library versions, or .npz compression metadata. For the bit-exact paper "
            "weight patches (patched_state_dict_sha256 = 9522d30b531e45cf...), download and apply "
            "the published .safetensors files from Hugging Face (README Step 3A).",
            flush=True,
        )

    return {
        "split": split_name,
        "output_npz": str(output_npz),
        "size_bytes": int(output_npz.stat().st_size),
        "shape": [int(len(docs)), int(seq_len)],
        "dtype": str(arr.dtype),
        "n_unique_docs": int(len(docs)),
        "eos_token_count": int(eos_count),
        "npz_file_sha256": file_sha256,
        "input_ids_sha256": input_ids_sha256,
        "recorded_paper_npz_sha256": expected_npz_sha256,
        "recorded_paper_input_ids_sha256": expected_input_ids_sha256,
        "matches_recorded_paper_npz_sha256": matches_npz_sha,
        "matches_recorded_paper_input_ids_sha256": matches_ids_sha,
        "orig_token_len_min": int(min(d["orig_token_len"] for d in docs)),
        "orig_token_len_median": float(np.median([d["orig_token_len"] for d in docs])),
        "orig_token_len_max": int(max(d["orig_token_len"] for d in docs)),
        "row_index_min": int(min(d["row_index"] for d in docs)),
        "row_index_max": int(max(d["row_index"] for d in docs)),
    }


def build_fw_cal_npz(
    *,
    tokenizer_dir: Path,
    output_npz: Path,
    n_docs: int = DEFAULT_N_DOCS,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = DEFAULT_SEED,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    dataset_config: str = DEFAULT_DATASET_CONFIG,
    shard: str = DEFAULT_SHARD,
    revision: str = DEFAULT_REVISION,
    val_prefix_token_cap: int = DEFAULT_VAL_PREFIX_TOKEN_CAP,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output_dev_npz: Path | None = None,
    n_dev_docs: int = DEFAULT_N_DEV_DOCS,
    auto_download_tokenizer: bool = False,
    tokenizer_repo: str = DEFAULT_TOKENIZER_REPO,
    tokenizer_revision: str = DEFAULT_TOKENIZER_REVISION,
    hub_token: str | None = None,
) -> dict[str, Any]:
    """Stream FineWeb-Edu and construct the deterministic `fw_cal_L2048.npz` calibration set."""
    if n_docs <= 0:
        raise ValueError(f"--n-docs must be positive, got {n_docs}")
    if seq_len <= 0:
        raise ValueError(f"--seq-len must be positive, got {seq_len}")
    if batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {batch_size}")
    if output_dev_npz is not None and n_dev_docs <= 0:
        raise ValueError(f"--n-dev-docs must be positive when --output-dev-npz is set, got {n_dev_docs}")
    output_npz, output_dev_npz = _validate_split_output_paths(output_npz, output_dev_npz)

    from datasets import load_dataset
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    tok_json = _resolve_tokenizer_json(
        tokenizer_dir,
        auto_download=auto_download_tokenizer,
        tokenizer_repo=tokenizer_repo,
        tokenizer_revision=tokenizer_revision,
        hub_token=hub_token,
    )
    tok = Tokenizer.from_file(str(tok_json))
    eos_check = tok.token_to_id("<|endoftext|>")
    if eos_check != EOS_TOKEN_ID:
        raise ValueError(f"Expected <|endoftext|> == {EOS_TOKEN_ID}, got {eos_check}")

    load_kwargs: dict[str, Any] = {
        "split": "train",
        "streaming": True,
    }
    if revision:
        load_kwargs["revision"] = revision
    if hub_token:
        load_kwargs["token"] = hub_token

    if shard:
        source_desc = f"{dataset_repo} (shard={shard} @ {revision[:12] if revision else 'HEAD'})"
        ds = load_dataset(dataset_repo, data_files={"train": shard}, **load_kwargs)
    else:
        source_desc = f"{dataset_repo} (config={dataset_config} @ {revision[:12] if revision else 'HEAD'})"
        ds = load_dataset(dataset_repo, name=dataset_config, **load_kwargs)

    cap_desc = (
        f"first {val_prefix_token_cap:,} rescsa val-prefix tokens"
        if val_prefix_token_cap > 0
        else "uncapped stream"
    )
    print(f"[fw_cal] Streaming {source_desc} within {cap_desc}...", flush=True)

    needed_total = n_docs + (n_dev_docs if output_dev_npz is not None else 0)
    cum_tokens = 0
    rows_scanned = 0
    eligible_docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_text_sha: set[str] = set()
    seen_tok_sha: set[str] = set()
    skipped_dups = 0
    skipped_eos_in_slice = 0
    dumps_seen: set[str] = set()
    buf: list[tuple[int, dict[str, Any]]] = []
    row_counter = 0

    def _process_batch() -> bool:
        nonlocal cum_tokens, rows_scanned, skipped_dups, skipped_eos_in_slice
        texts = [r["text"] if r.get("text") else " " for _, r in buf]
        encs = tok.encode_batch(texts)
        stop = False
        for (row_idx, r), enc in zip(buf, encs, strict=True):
            ids = enc.ids
            # Exact token-stream accounting from rescsa/data/prepare_data.py (+1 EOS per doc).
            next_cum = cum_tokens + len(ids) + 1
            if val_prefix_token_cap > 0 and next_cum > val_prefix_token_cap:
                stop = True
                break
            cum_tokens = next_cum
            rows_scanned += 1
            dump_name = str(r.get("dump", ""))
            if dump_name:
                dumps_seen.add(dump_name)

            if len(ids) < seq_len:
                continue

            slice_ids = ids[:seq_len]
            if EOS_TOKEN_ID in slice_ids:
                skipped_eos_in_slice += 1
                continue

            doc_id = str(r.get("id", f"row_{row_idx}")).strip()
            url = str(r.get("url", "")).strip()
            text_norm = (r.get("text") or "").strip()
            text_sha = compute_sha256_text(text_norm)
            tok_arr = np.asarray(slice_ids, dtype=np.uint32)
            tok_sha = hashlib.sha256(tok_arr.tobytes()).hexdigest()

            if (
                doc_id in seen_ids
                or (url and url in seen_urls)
                or text_sha in seen_text_sha
                or tok_sha in seen_tok_sha
            ):
                skipped_dups += 1
                continue

            seen_ids.add(doc_id)
            if url:
                seen_urls.add(url)
            seen_text_sha.add(text_sha)
            seen_tok_sha.add(tok_sha)
            eligible_docs.append(
                {
                    "row_index": int(row_idx),
                    "doc_id": doc_id,
                    "url": url,
                    "dump": dump_name,
                    "orig_token_len": int(len(ids)),
                    "text_sha256": text_sha,
                    "token_sha256": tok_sha,
                    "tokens": tok_arr,
                }
            )
            if val_prefix_token_cap <= 0 and len(eligible_docs) >= needed_total:
                stop = True
                break
        buf.clear()
        return stop

    for row in ds:
        buf.append((row_counter, row))
        row_counter += 1
        if len(buf) >= batch_size:
            if _process_batch():
                break
    if buf and (val_prefix_token_cap <= 0 or cum_tokens < val_prefix_token_cap):
        if not (val_prefix_token_cap <= 0 and len(eligible_docs) >= needed_total):
            _process_batch()

    if len(eligible_docs) < needed_total:
        raise RuntimeError(
            f"Found only {len(eligible_docs)} eligible >= {seq_len}-token documents "
            f"(rows_scanned={rows_scanned}, cum_tokens={cum_tokens:,}), need {needed_total}."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(eligible_docs))
    selected_cal = [eligible_docs[int(i)] for i in perm[:n_docs]]

    is_paper_defaults = (
        n_docs == DEFAULT_N_DOCS
        and seq_len == DEFAULT_SEQ_LEN
        and seed == DEFAULT_SEED
        and dataset_repo == DEFAULT_DATASET_REPO
        and shard == DEFAULT_SHARD
        and revision == DEFAULT_REVISION
        and val_prefix_token_cap == DEFAULT_VAL_PREFIX_TOKEN_CAP
    )

    output_npz, output_dev_npz = _validate_split_output_paths(output_npz, output_dev_npz)

    cal_info = _save_and_validate_split(
        "fw_cal",
        selected_cal,
        output_npz=output_npz,
        seq_len=seq_len,
        expected_npz_sha256=RECORDED_ORIGINAL_FW_CAL_NPZ_SHA256 if is_paper_defaults else None,
        expected_input_ids_sha256=(
            RECORDED_ORIGINAL_FW_CAL_INPUT_IDS_SHA256 if is_paper_defaults else None
        ),
    )

    dev_info: dict[str, Any] | None = None
    if output_dev_npz is not None:
        selected_dev = [eligible_docs[int(i)] for i in perm[n_docs : n_docs + n_dev_docs]]
        # Assert strict 4-way disjointness between fw_cal and fw_dev.
        assert {d["doc_id"] for d in selected_cal}.isdisjoint({d["doc_id"] for d in selected_dev})
        assert {d["url"] for d in selected_cal if d["url"]}.isdisjoint(
            {d["url"] for d in selected_dev if d["url"]}
        )
        assert {d["text_sha256"] for d in selected_cal}.isdisjoint(
            {d["text_sha256"] for d in selected_dev}
        )
        assert {d["token_sha256"] for d in selected_cal}.isdisjoint(
            {d["token_sha256"] for d in selected_dev}
        )
        dev_info = _save_and_validate_split(
            "fw_dev",
            selected_dev,
            output_npz=output_dev_npz,
            seq_len=seq_len,
            expected_npz_sha256=(
                RECORDED_ORIGINAL_FW_DEV_NPZ_SHA256
                if (is_paper_defaults and n_dev_docs == DEFAULT_N_DEV_DOCS)
                else None
            ),
            expected_input_ids_sha256=None,
        )

    elapsed = time.perf_counter() - t0
    return {
        "ok": True,
        "dataset_repo": dataset_repo,
        "dataset_config": dataset_config,
        "shard": shard or None,
        "revision": revision or None,
        "tokenizer_json": str(tok_json),
        "tokenizer_json_sha256": compute_sha256_file(tok_json),
        "eos_token_id": int(EOS_TOKEN_ID),
        "val_prefix_token_cap": int(val_prefix_token_cap),
        "cumulative_tokens_scanned": int(cum_tokens),
        "rows_scanned": int(rows_scanned),
        "eligible_unique_docs": int(len(eligible_docs)),
        "skipped_duplicates": int(skipped_dups),
        "skipped_eos_in_slice": int(skipped_eos_in_slice),
        "dumps_observed": sorted(dumps_seen),
        "split_seed": int(seed),
        "fw_cal": cal_info,
        "fw_dev": dev_info,
        "elapsed_sec": round(elapsed, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the 128-document L=2048 FineWeb-Edu calibration set (fw_cal_L2048.npz) "
            "used by src/wsp/build_fwcal_patch.py using HuggingFaceFW/fineweb-edu (sample-10BT) "
            "and the pinned Qwen/Qwen3-0.6B tokenizer."
        )
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("models/qwen3-0.6b-tokenizer"),
        help=(
            "Directory containing Qwen/Qwen3-0.6B tokenizer.json (or path to tokenizer.json; "
            "default: models/qwen3-0.6b-tokenizer from scripts/download_upstream_assets.py)."
        ),
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=Path("data/fw_cal_L2048.npz"),
        help="Destination path for the calibration .npz archive (default: data/fw_cal_L2048.npz).",
    )
    parser.add_argument(
        "--output-dev-npz",
        type=Path,
        default=None,
        help="Optional destination path to also export the disjoint fw_dev_L2048.npz split.",
    )
    parser.add_argument(
        "--n-docs",
        type=int,
        default=DEFAULT_N_DOCS,
        help=f"Number of unique calibration documents to sample (default: {DEFAULT_N_DOCS}).",
    )
    parser.add_argument(
        "--n-dev-docs",
        type=int,
        default=DEFAULT_N_DEV_DOCS,
        help=(
            f"Number of disjoint dev documents when --output-dev-npz is set "
            f"(default: {DEFAULT_N_DEV_DOCS})."
        ),
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help=f"Contiguous prefix token length per document (default: {DEFAULT_SEQ_LEN}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic NumPy RNG seed for document permutation (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--dataset-repo",
        type=str,
        default=DEFAULT_DATASET_REPO,
        help=f"Hugging Face dataset repository (default: {DEFAULT_DATASET_REPO}).",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=DEFAULT_DATASET_CONFIG,
        help=f"Dataset subset/config name (default: {DEFAULT_DATASET_CONFIG}).",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=DEFAULT_SHARD,
        help=(
            f"Exact Parquet shard streamed for held-out validation-prefix isolation "
            f"(default: {DEFAULT_SHARD}). Pass empty string '' to stream --dataset-config."
        ),
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=DEFAULT_REVISION,
        help=f"Pinned Hugging Face dataset Git revision (default: {DEFAULT_REVISION}).",
    )
    parser.add_argument(
        "--val-prefix-token-cap",
        type=int,
        default=DEFAULT_VAL_PREFIX_TOKEN_CAP,
        help=(
            f"Cumulative token prefix cap matching rescsa VAL_TOKENS "
            f"(default: {DEFAULT_VAL_PREFIX_TOKEN_CAP}; pass 0 to disable)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Tokenization batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--auto-download-tokenizer",
        action="store_true",
        help="Automatically fetch tokenizer.json from --tokenizer-repo if missing locally.",
    )
    parser.add_argument(
        "--tokenizer-repo",
        type=str,
        default=DEFAULT_TOKENIZER_REPO,
        help=f"Tokenizer Hub repo used with --auto-download-tokenizer (default: {DEFAULT_TOKENIZER_REPO}).",
    )
    parser.add_argument(
        "--tokenizer-revision",
        type=str,
        default=DEFAULT_TOKENIZER_REVISION,
        help=f"Pinned tokenizer revision (default: {DEFAULT_TOKENIZER_REVISION}).",
    )
    parser.add_argument(
        "--hub-token",
        type=str,
        default=None,
        help="Optional Hugging Face Hub access token.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write JSON build and SHA-256 verification summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_fw_cal_npz(
        tokenizer_dir=args.tokenizer_dir,
        output_npz=args.output_npz,
        n_docs=args.n_docs,
        seq_len=args.seq_len,
        seed=args.seed,
        dataset_repo=args.dataset_repo,
        dataset_config=args.dataset_config,
        shard=args.shard,
        revision=args.revision,
        val_prefix_token_cap=args.val_prefix_token_cap,
        batch_size=args.batch_size,
        output_dev_npz=args.output_dev_npz,
        n_dev_docs=args.n_dev_docs,
        auto_download_tokenizer=args.auto_download_tokenizer,
        tokenizer_repo=args.tokenizer_repo,
        tokenizer_revision=args.tokenizer_revision,
        hub_token=args.hub_token,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
