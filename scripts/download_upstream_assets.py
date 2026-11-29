#!/usr/bin/env python3
"""Download and SHA-256-verify upstream base checkpoints and Qwen3 tokenizer.

Upstream sources (not redistributed in this repository):
  - Checkpoints: ``wsedoc/phase-sensitive-kv`` (MIT License, Copyright 2026 ShengenWu)
  - Tokenizer only: ``Qwen/Qwen3-0.6B`` rev ``9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439``
    (Apache-2.0; official pretrained Qwen3 weights are NEVER downloaded or evaluated).

Uses ``huggingface_hub.snapshot_download`` and verifies SHA-256 digests after download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

BASE_MODEL_REPO = "wsedoc/phase-sensitive-kv"
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
TOKENIZER_REVISION = "9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439"

PRIMARY_CKPT = "c0-1p75b/seed-42.pt"
PRIMARY_CKPT_SHA256 = "a1b6c19884e8ccd3570bff48b748a85920aed00083470dc591b51f8e0153b543"

# Known SHA-256 full digests or 16-hex prefixes from the paper's reproducibility ledger.
KNOWN_CKPT_SHA256: dict[str, dict[str, str]] = {
    "c0-1p75b/seed-42.pt": {
        "full": PRIMARY_CKPT_SHA256,
        "prefix16": "a1b6c19884e8ccd3",
        "description": "ResCSA C0 (552.47M unique params, 1.75B pretraining tokens, seed 42; primary)",
    },
    "fullattn-1p75b/seed-42.pt": {
        "full": "cb656aec9d062985ccede74c95b59d0800d269352ead15c5355ec6b1132e0f8d",
        "prefix16": "cb656aec9d062985",
        "description": "FullAttn (544.67M unique params, 1.75B pretraining tokens, seed 42; independent ref)",
    },
    "c0-3p5b/seed-42.pt": {
        "full": "",
        "prefix16": "44c2d1f26a0a6c34",
        "description": "ResCSA C0 (552.47M unique params, 3.5B pretraining tokens, seed 42; optional)",
    },
    "c0-1p75b/seed-43.pt": {
        "full": "",
        "prefix16": "bb786421ae3c67a9",
        "description": "ResCSA C0 (552.47M unique params, 1.75B pretraining tokens, seed 43; optional)",
    },
    "fullattn-3p5b/seed-42.pt": {
        "full": "",
        "prefix16": "cdcb13b91bb63ac8",
        "description": "FullAttn (544.67M unique params, 3.5B pretraining tokens, seed 42; optional ref)",
    },
}

TOKENIZER_ALLOW_PATTERNS: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "config.json",
)


def compute_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint_digest(ckpt_rel: str, ckpt_path: Path) -> dict[str, Any]:
    """Verify full SHA-256 (when pinned) and 16-hex prefix for a downloaded checkpoint."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Expected downloaded checkpoint missing: {ckpt_path}")
    actual = compute_sha256(ckpt_path).lower()
    spec = KNOWN_CKPT_SHA256.get(ckpt_rel, {})
    expected_full = spec.get("full", "").lower()
    expected_prefix = spec.get("prefix16", "").lower()

    if expected_full and actual != expected_full:
        raise ValueError(
            f"SHA-256 mismatch for {ckpt_rel}: actual={actual} != expected={expected_full}"
        )
    if expected_prefix and not actual.startswith(expected_prefix):
        raise ValueError(
            f"SHA-256 prefix mismatch for {ckpt_rel}: actual={actual[:16]} != expected={expected_prefix}"
        )
    return {
        "file": ckpt_rel,
        "local_path": str(ckpt_path),
        "size_bytes": int(ckpt_path.stat().st_size),
        "sha256": actual,
        "verified_full": bool(expected_full),
        "verified_prefix16": bool(expected_prefix),
    }


def download_assets(
    *,
    output_dir: Path,
    checkpoints: list[str],
    skip_tokenizer: bool = False,
    hub_token: str | None = None,
    hub_endpoint: str | None = None,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Download selected upstream checkpoints and tokenizer files via snapshot_download."""
    from huggingface_hub import snapshot_download

    models_dir = output_dir / "phase-sensitive-kv"
    tokenizer_dir = output_dir / "qwen3-0.6b-tokenizer"
    models_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "base_model_repo": BASE_MODEL_REPO,
        "tokenizer_repo": TOKENIZER_REPO,
        "tokenizer_revision": TOKENIZER_REVISION,
        "checkpoints": [],
        "tokenizer": None,
    }

    if not verify_only:
        dl_kwargs: dict[str, Any] = {
            "repo_id": BASE_MODEL_REPO,
            "repo_type": "model",
            "local_dir": str(models_dir),
            "allow_patterns": list(checkpoints),
        }
        if hub_token:
            dl_kwargs["token"] = hub_token
        if hub_endpoint:
            dl_kwargs["endpoint"] = hub_endpoint
        snapshot_download(**dl_kwargs)

    for rel in checkpoints:
        local_ckpt = models_dir / rel
        info = verify_checkpoint_digest(rel, local_ckpt)
        report["checkpoints"].append(info)
        print(
            f"[OK] {rel} -> {local_ckpt} ({info['size_bytes']:,} B, sha256={info['sha256']})",
            flush=True,
        )

    if not skip_tokenizer:
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        if not verify_only:
            tok_kwargs: dict[str, Any] = {
                "repo_id": TOKENIZER_REPO,
                "repo_type": "model",
                "revision": TOKENIZER_REVISION,
                "local_dir": str(tokenizer_dir),
                "allow_patterns": list(TOKENIZER_ALLOW_PATTERNS),
            }
            if hub_token:
                tok_kwargs["token"] = hub_token
            if hub_endpoint:
                tok_kwargs["endpoint"] = hub_endpoint
            snapshot_download(**tok_kwargs)

        tok_json = tokenizer_dir / "tokenizer.json"
        if not tok_json.is_file():
            raise FileNotFoundError(f"Expected tokenizer.json missing at {tok_json}")
        tok_sha = compute_sha256(tok_json)
        report["tokenizer"] = {
            "local_dir": str(tokenizer_dir),
            "tokenizer_json_sha256": tok_sha,
        }
        print(
            f"[OK] Qwen3-0.6B tokenizer (rev {TOKENIZER_REVISION[:8]}) -> {tokenizer_dir} "
            f"(tokenizer.json sha256={tok_sha[:16]}...)",
            flush=True,
        )

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download and SHA-256-verify upstream ResCSA C0 checkpoints from "
            "wsedoc/phase-sensitive-kv and tokenizer files from Qwen/Qwen3-0.6B."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Destination directory for downloaded upstream assets (default: ./models).",
    )
    parser.add_argument(
        "--include-optional-ckpts",
        action="store_true",
        help="Also download optional multi-checkpoint files (c0-3p5b/seed-42.pt, c0-1p75b/seed-43.pt).",
    )
    parser.add_argument(
        "--include-fullattn-refs",
        action="store_true",
        help="Also download FullAttn independent reference checkpoints (fullattn-1p75b/seed-42.pt, fullattn-3p5b/seed-42.pt).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Explicit list of checkpoint relative paths inside wsedoc/phase-sensitive-kv.",
    )
    parser.add_argument(
        "--skip-tokenizer",
        action="store_true",
        help="Skip downloading Qwen/Qwen3-0.6B tokenizer files.",
    )
    parser.add_argument(
        "--hub-token",
        type=str,
        default=None,
        help="Optional authentication token for model hub downloads.",
    )
    parser.add_argument(
        "--hub-endpoint",
        type=str,
        default=None,
        help="Optional custom hub endpoint URL.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloading and only verify SHA-256 digests of already-downloaded files.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write verification summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoints is not None:
        selected = list(args.checkpoints)
    else:
        selected = [PRIMARY_CKPT]
        if args.include_optional_ckpts:
            selected.extend(["c0-3p5b/seed-42.pt", "c0-1p75b/seed-43.pt"])
        if args.include_fullattn_refs:
            selected.append("fullattn-1p75b/seed-42.pt")
            if args.include_optional_ckpts:
                selected.append("fullattn-3p5b/seed-42.pt")

    report = download_assets(
        output_dir=args.output_dir,
        checkpoints=selected,
        skip_tokenizer=args.skip_tokenizer,
        hub_token=args.hub_token,
        hub_endpoint=args.hub_endpoint,
        verify_only=args.verify_only,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
