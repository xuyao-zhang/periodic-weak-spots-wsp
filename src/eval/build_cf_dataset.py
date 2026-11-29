#!/usr/bin/env python3
"""Deterministic CPU-Only Counterfactual Dataset Builder (Task C: `xtask_fw_natural_repeat_cf`).

Constructs the paired counterfactual dataset from ``xtask_fw_natural_repeat.npz``
(8,000 rows: 1,000 base documents x 8 phases) with zero model involvement:

For each ``ex_id`` in ``0 .. N_base - 1``:
  1. Generate a deterministic permutation of all donor IDs ``d != ex_id`` using
     ``np.random.default_rng(seed + ex_id).permutation(candidates)`` (default seed ``20270701``).
  2. Pick the FIRST donor whose repeated bigram ``(A', B')`` satisfies simultaneously
     across ALL 8 phases of ``ex_id`` (no per-phase donor swapping, no dropping docs):
       (a) Four-way distinctness: ``A' != A``, ``B' != B``, ``A' != B``, ``B' != A``;
       (b) Exact BPE decode -> re-encode round-trip of the spliced sequence
           ``orig[:t_K] + [A', B'] + orig[t_K + 2:]`` with identical length and all
           tokens outside ``(t_K, t_K + 1)`` bit-exact unchanged;
       (c) Original query token ``A`` occurs strictly ONCE in the spliced prompt
           (exclusively at the final scoring position ``T_x``).
  3. Fail closed if any ``ex_id`` has no feasible donor.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CF_SEED = 20270701


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def deterministic_donor_order(ex_id: int, n_base: int = 1000, seed: int = DEFAULT_CF_SEED) -> list[int]:
    """Deterministic permutation of all donor indices ``d != ex_id``."""
    candidates = np.array([d for d in range(n_base) if d != ex_id], dtype=np.int64)
    rng = np.random.default_rng(int(seed) + int(ex_id))
    return [int(x) for x in rng.permutation(candidates).tolist()]


def compute_cf_prompt_order_sha256(
    ids_flat: np.ndarray,
    offsets: np.ndarray,
    ex_ids: np.ndarray,
    residues: np.ndarray,
    golds: np.ndarray,
    template_id: str = "xtask_fw_natural_repeat_cf",
) -> str:
    """Canonical SHA-256 fingerprint over prompt order, tokens, and target IDs."""
    h = hashlib.sha256()
    n = int(len(offsets) - 1)
    h.update(f"n={n}|".encode("utf-8"))
    for i in range(n):
        toks = np.ascontiguousarray(ids_flat[offsets[i] : offsets[i + 1]], dtype=np.int64)
        header = f"{int(ex_ids[i])}:{int(residues[i])}:{template_id}:{int(golds[i])}:{len(toks)}|"
        h.update(header.encode("utf-8"))
        h.update(toks.tobytes())
        h.update(b"NO_CANDIDATES|")
    return h.hexdigest()


def build_counterfactual_dataset(
    *,
    source_npz: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    seed: int = DEFAULT_CF_SEED,
) -> dict[str, Any]:
    """Build ``xtask_fw_natural_repeat_cf.npz`` + mapping and manifest JSONs."""
    from transformers import AutoTokenizer

    if not source_npz.is_file():
        raise FileNotFoundError(f"Source dataset not found: {source_npz}")
    src_sha = _sha256_file(source_npz)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)

    with np.load(source_npz, allow_pickle=False) as z:
        src_ids = np.asarray(z["ids"], dtype=np.int64)
        src_offsets = np.asarray(z["offsets"], dtype=np.int64)
        src_residues = np.asarray(z["residues"], dtype=np.int16)
        src_golds = np.asarray(z["golds"], dtype=np.int64)
        src_ex_ids = np.asarray(z["ex_ids"], dtype=np.int32)
        src_has_cands = bool(np.asarray(z["has_candidates"]).item())
        src_pos = np.asarray(z["source_positions"], dtype=np.int64)
        val_pos = np.asarray(z["value_positions"], dtype=np.int64)
        sc_pos = np.asarray(z["scoring_positions"], dtype=np.int64)
        delta_kv = np.asarray(z["delta_kv"], dtype=np.int16)

    n_rows = int(len(src_offsets) - 1)
    if src_has_cands:
        raise ValueError("Expected open-vocabulary source dataset with has_candidates=False.")

    rows_by_ex: dict[int, list[tuple[int, int]]] = {}
    for row_idx in range(n_rows):
        rows_by_ex.setdefault(int(src_ex_ids[row_idx]), []).append((int(src_residues[row_idx]), row_idx))

    n_base = len(rows_by_ex)
    if sorted(rows_by_ex.keys()) != list(range(n_base)):
        raise ValueError(f"Expected contiguous ex_ids 0..{n_base - 1}")

    orig_seqs: list[list[int]] = [
        src_ids[src_offsets[i] : src_offsets[i + 1]].tolist() for i in range(n_rows)
    ]
    ex_bigram: dict[int, tuple[int, int]] = {}
    for eid in range(n_base):
        entries = sorted(rows_by_ex[eid], key=lambda x: x[0])
        if [r for r, _ in entries] != list(range(8)):
            raise ValueError(f"ex_id {eid} missing mod-8 phases")
        rows_by_ex[eid] = entries
        pairs: set[tuple[int, int]] = set()
        for _, ridx in entries:
            seq = orig_seqs[ridx]
            tk = int(src_pos[ridx])
            tv = int(val_pos[ridx])
            tx = int(sc_pos[ridx])
            if tv != tk + 1 or int(delta_kv[ridx]) != 1:
                raise ValueError(f"Row {ridx}: expected Delta_KV=1")
            if tx != len(seq) - 1:
                raise ValueError(f"Row {ridx}: expected scoring_position == len(seq) - 1")
            tok_a = int(seq[tk])
            tok_b = int(seq[tk + 1])
            if int(src_golds[ridx]) != tok_b or int(seq[tx]) != tok_a or seq.count(tok_a) != 2:
                raise ValueError(f"Row {ridx}: intact repeated bigram invariant failed")
            pairs.add((tok_a, tok_b))
        if len(pairs) != 1:
            raise ValueError(f"ex_id {eid} inconsistent (A, B) bigram across phases: {pairs}")
        ex_bigram[eid] = next(iter(pairs))

    cf_seqs: list[list[int] | None] = [None] * n_rows
    donor_ex_per_row = np.full(n_rows, -1, dtype=np.int32)
    cf_key_per_row = np.zeros(n_rows, dtype=np.uint32)
    cf_val_per_row = np.zeros(n_rows, dtype=np.uint32)
    orig_key_per_row = np.zeros(n_rows, dtype=np.uint32)

    mapping_records: dict[str, dict[str, Any]] = {}
    infeasible_ex_ids: list[int] = []
    donor_ranks_checked: list[int] = []

    for eid in range(n_base):
        tok_a, tok_b = ex_bigram[eid]
        entries = rows_by_ex[eid]
        order = deterministic_donor_order(eid, n_base=n_base, seed=seed)

        chosen_donor: int | None = None
        chosen_rank = -1
        chosen_pair: tuple[int, int] | None = None
        chosen_phase_seqs: dict[int, list[int]] | None = None

        for rank_idx, donor_id in enumerate(order):
            tok_ap, tok_bp = ex_bigram[donor_id]
            # Condition 1: strict four-way distinctness.
            if tok_ap == tok_a or tok_bp == tok_b or tok_ap == tok_b or tok_bp == tok_a:
                continue

            # Conditions 2 & 3 across ALL 8 phases simultaneously.
            all_ok = True
            cand_seqs: dict[int, list[int]] = {}
            for _, ridx in entries:
                orig = orig_seqs[ridx]
                tk = int(src_pos[ridx])
                tx = int(sc_pos[ridx])
                spliced = orig[:tk] + [tok_ap, tok_bp] + orig[tk + 2 :]
                cf_text = tok.decode(spliced)
                reenc = tok.encode(cf_text, add_special_tokens=False)
                if len(reenc) != len(orig):
                    all_ok = False
                    break
                if reenc[tk] != tok_ap or reenc[tk + 1] != tok_bp:
                    all_ok = False
                    break
                if reenc[:tk] != orig[:tk] or reenc[tk + 2 :] != orig[tk + 2 :]:
                    all_ok = False
                    break
                if reenc.count(tok_a) != 1 or reenc[tx] != tok_a:
                    all_ok = False
                    break
                cand_seqs[ridx] = reenc

            if all_ok:
                chosen_donor = donor_id
                chosen_rank = rank_idx
                chosen_pair = (tok_ap, tok_bp)
                chosen_phase_seqs = cand_seqs
                break

        if chosen_donor is None or chosen_pair is None or chosen_phase_seqs is None:
            infeasible_ex_ids.append(eid)
            continue

        tok_ap, tok_bp = chosen_pair
        donor_ranks_checked.append(chosen_rank)
        for _, ridx in entries:
            cf_seqs[ridx] = chosen_phase_seqs[ridx]
            donor_ex_per_row[ridx] = chosen_donor
            cf_key_per_row[ridx] = tok_ap
            cf_val_per_row[ridx] = tok_bp
            orig_key_per_row[ridx] = tok_a

        mapping_records[str(eid)] = {
            "ex_id": eid,
            "donor_ex_id": chosen_donor,
            "donor_permutation_index": chosen_rank,
            "orig_A": tok_a,
            "orig_B": tok_b,
            "orig_A_text": tok.decode([tok_a]),
            "orig_B_text": tok.decode([tok_b]),
            "donor_A_prime": tok_ap,
            "donor_B_prime": tok_bp,
            "donor_A_prime_text": tok.decode([tok_ap]),
            "donor_B_prime_text": tok.decode([tok_bp]),
            "all_8_phases_verified": True,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    if infeasible_ex_ids:
        infeasible_path = output_dir / "CF_DATA_INFEASIBLE.json"
        infeasible_path.write_text(
            json.dumps(
                {
                    "status": "CF_DATA_INFEASIBLE",
                    "seed": seed,
                    "n_infeasible_ex_ids": len(infeasible_ex_ids),
                    "infeasible_ex_ids": infeasible_ex_ids,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"CF_DATA_INFEASIBLE: {len(infeasible_ex_ids)} ex_ids had no feasible donor.")

    flat_chunks: list[np.ndarray] = []
    offsets_out = np.zeros(n_rows + 1, dtype=np.int64)
    cursor = 0
    for ridx in range(n_rows):
        seq = cf_seqs[ridx]
        assert seq is not None
        arr = np.asarray(seq, dtype=np.uint32)
        flat_chunks.append(arr)
        cursor += len(arr)
        offsets_out[ridx + 1] = cursor

    ids_out = np.concatenate(flat_chunks)
    if not np.array_equal(offsets_out, src_offsets):
        raise AssertionError("Counterfactual CSR offsets must match intact offsets bit-for-bit.")

    # Full independent post-build QC pass over all rows.
    qc_distinct = 0
    qc_roundtrip = 0
    qc_single_a = 0
    qc_pos_len_unchanged = 0
    for ridx in range(n_rows):
        orig = orig_seqs[ridx]
        cf = ids_out[offsets_out[ridx] : offsets_out[ridx + 1]].astype(np.int64).tolist()
        tk = int(src_pos[ridx])
        tx = int(sc_pos[ridx])
        tok_a, tok_b = int(orig[tk]), int(orig[tk + 1])
        tok_ap, tok_bp = int(cf[tk]), int(cf[tk + 1])
        if tok_ap != tok_a and tok_bp != tok_b and tok_ap != tok_b and tok_bp != tok_a:
            qc_distinct += 1
        reenc = tok.encode(tok.decode(cf), add_special_tokens=False)
        if (
            len(reenc) == len(orig)
            and reenc == cf
            and reenc[:tk] == orig[:tk]
            and reenc[tk + 2 :] == orig[tk + 2 :]
            and reenc[tk] == tok_ap
            and reenc[tk + 1] == tok_bp
        ):
            qc_roundtrip += 1
        if reenc.count(tok_a) == 1 and reenc[tx] == tok_a:
            qc_single_a += 1
        if len(cf) == len(orig) and int(src_golds[ridx]) == tok_b and cf[tx] == tok_a:
            qc_pos_len_unchanged += 1

    if not (qc_distinct == qc_roundtrip == qc_single_a == qc_pos_len_unchanged == n_rows):
        raise AssertionError(
            f"Post-build CF QC failed: distinct={qc_distinct}, roundtrip={qc_roundtrip}, "
            f"single_a={qc_single_a}, pos_len={qc_pos_len_unchanged} / {n_rows}"
        )

    prompt_order_sha = compute_cf_prompt_order_sha256(
        ids_out, offsets_out, src_ex_ids, src_residues, src_golds
    )

    cf_npz_path = output_dir / "xtask_fw_natural_repeat_cf.npz"
    cf_mapping_path = output_dir / "xtask_fw_natural_repeat_cf_mapping.json"
    cf_manifest_path = output_dir / "xtask_fw_natural_repeat_cf_manifest.json"

    np.savez_compressed(
        cf_npz_path,
        ids=ids_out,
        offsets=offsets_out,
        residues=src_residues,
        golds=src_golds.astype(np.uint32),
        ex_ids=src_ex_ids,
        has_candidates=np.array(False, dtype=np.bool_),
        source_positions=src_pos,
        value_positions=val_pos,
        scoring_positions=sc_pos,
        delta_kv=delta_kv,
        donor_ex_ids=donor_ex_per_row,
        cf_key_tokens=cf_key_per_row,
        cf_val_tokens=cf_val_per_row,
        orig_key_tokens=orig_key_per_row,
        schema_version=np.array(1, dtype=np.int64),
        template_id=np.array("xtask_fw_natural_repeat_cf"),
    )
    cf_npz_sha = _sha256_file(cf_npz_path)

    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    mapping_doc = {
        "schema_version": "xtask_fw_natural_repeat_cf_mapping_v1",
        "created_utc": now_utc,
        "seed": int(seed),
        "numpy_version": np.__version__,
        "source_npz_sha256": src_sha,
        "cf_npz_file": cf_npz_path.name,
        "cf_npz_sha256": cf_npz_sha,
        "cf_prompt_order_sha256": prompt_order_sha,
        "n_base_examples": n_base,
        "mapping_by_ex_id": mapping_records,
    }
    cf_mapping_path.write_text(json.dumps(mapping_doc, indent=2) + "\n", encoding="utf-8")
    mapping_sha = _sha256_file(cf_mapping_path)

    manifest_doc = {
        "schema_version": "xtask_fw_natural_repeat_cf_manifest_v1",
        "created_utc": now_utc,
        "zero_model_involvement": True,
        "seed": int(seed),
        "numpy_version": np.__version__,
        "source_npz_sha256": src_sha,
        "cf_npz_file": cf_npz_path.name,
        "cf_npz_sha256": cf_npz_sha,
        "cf_mapping_file": cf_mapping_path.name,
        "cf_mapping_sha256": mapping_sha,
        "cf_prompt_order_sha256": prompt_order_sha,
        "n_base_examples": n_base,
        "n_phases": 8,
        "n_prompts": n_rows,
        "has_candidates": False,
        "hard_checks_summary": {
            "pass_count": n_rows,
            "total_rows": n_rows,
            "pass_rate_pct": 100.0,
            "distinct_bigram_4way_pass": qc_distinct,
            "bpe_roundtrip_exact_splice_pass": qc_roundtrip,
            "query_A_occurs_once_strictly_at_Tx_pass": qc_single_a,
            "length_positions_target_unchanged_pass": qc_pos_len_unchanged,
            "single_donor_shared_across_all_8_phases_per_ex_id": True,
            "donor_permutation_index_min": int(min(donor_ranks_checked)),
            "donor_permutation_index_median": float(np.median(donor_ranks_checked)),
            "donor_permutation_index_max": int(max(donor_ranks_checked)),
            "n_unique_donors_used": len({r["donor_ex_id"] for r in mapping_records.values()}),
        },
    }
    cf_manifest_path.write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")
    return manifest_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Task C counterfactual dataset (xtask_fw_natural_repeat_cf.npz) by "
            "splicing four-way-distinct prior bigrams (A, B) -> (A', B') with exact BPE roundtrip."
        )
    )
    parser.add_argument(
        "--source-npz",
        type=Path,
        required=True,
        help="Path to intact xtask_fw_natural_repeat.npz.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        required=True,
        help="Path to local Qwen3-0.6B tokenizer directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/task_c_cf"),
        help="Destination directory for counterfactual NPZ, mapping, and manifest.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CF_SEED,
        help=f"Deterministic donor permutation seed (default: {DEFAULT_CF_SEED}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_counterfactual_dataset(
        source_npz=args.source_npz,
        tokenizer_dir=args.tokenizer_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "CF_DATASET_BUILT_AND_VERIFIED",
                "cf_npz_sha256": manifest["cf_npz_sha256"],
                "cf_mapping_sha256": manifest["cf_mapping_sha256"],
                "cf_prompt_order_sha256": manifest["cf_prompt_order_sha256"],
                "hard_checks_summary": manifest["hard_checks_summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
