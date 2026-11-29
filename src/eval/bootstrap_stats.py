#!/usr/bin/env python3
"""CPU-Only Paired Cluster-Bootstrap, Holm-Bonferroni, and Task C DiD Statistical Suite.

Implements the exact statistical inference protocol used in the paper:
  - Paired cluster bootstrap (B = 2,000, 95% percentile CIs) clustered by ``base_ex_id``
    for retrieval suites (``holdout_v3``, ``xtask_v1``), recomputing all 8 mod-8 phase
    deltas INSIDE every bootstrap draw before computing ``dMean``, ``dWeak``, ``dB7``,
    ``protMean``, ``protMin``, and phase-gap deltas.
  - Token-weighted NLL/PPL paired document bootstrap and long-range control gain
    retention (``local_t16``, ``ctx512``) with DEV-calibrated stability gates.
  - Task B item-level paired bootstrap, exact two-sided McNemar test, Holm-Bonferroni
    step-down multiple-testing adjustment (e.g., Holm-25), and pre-registered alert rule
    (``delta < -1.5 pp`` AND ``CI_hi < 0`` AND ``McNemar p < 0.05``).
  - Task C synchronized ``ex_id``-cluster bootstrap (B = 2,000, seed = 20270701) for
    ``PE_acc = Acc_intact - Acc_CF``, ``PE_NLL = NLL_CF - NLL_intact``, and
    ``DiD(M1, M2) = PE(M1) - PE(M2)`` computed INSIDE every synchronized draw.

Inference scope: pointwise 95% cluster-bootstrap CIs quantify test-sample uncertainty for
fixed weights, prescription, and protocol (not seed, checkpoint, or discovery variance).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

DEFAULT_N_BOOT = 2000
DEFAULT_BOOT_SEED = 20270701
LOCKED_WEAK_PHASES_S42: tuple[int, ...] = (1, 2, 7)
LOCKED_PROT_PHASES_S42: tuple[int, ...] = (0, 3, 4, 5, 6)

STABILITY_GATES: dict[str, dict[str, Any]] = {
    "local_t16": {
        "min_gain_eps": 0.1,
        "min_ci_lo_eps": 0.05,
        "require_all_boot_positive": True,
        "max_rel_ci_halfwidth": 0.25,
    },
    "ctx512": {
        "min_gain_eps": 0.02,
        "min_ci_lo_eps": 0.01,
        "require_all_boot_positive": True,
        "max_rel_ci_halfwidth": 0.30,
    },
}


def _pct_ci95(samples: np.ndarray) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def _pack_stat(pt: float, boot_arr: np.ndarray, *, unit: str = "pp") -> dict[str, Any]:
    ci = _pct_ci95(boot_arr)
    return {
        f"point_{unit}": float(pt),
        f"ci95_{unit}": ci,
        f"ci95_lo_{unit}": ci[0],
        f"ci95_hi_{unit}": ci[1],
        f"boot_mean_{unit}": float(boot_arr.mean()),
        f"boot_std_{unit}": float(boot_arr.std(ddof=1)) if len(boot_arr) > 1 else 0.0,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values (capped at 1.0)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# 1. Retrieval Paired Cluster Bootstrap
# ---------------------------------------------------------------------------


def compute_paired_flips(
    ref_correct: np.ndarray,
    tgt_correct: np.ndarray,
    phase_mod8: np.ndarray,
) -> dict[str, Any]:
    a = np.asarray(ref_correct, dtype=np.bool_)
    b = np.asarray(tgt_correct, dtype=np.bool_)
    ph = np.asarray(phase_mod8, dtype=np.int64) % 8

    def _cnt(mask: np.ndarray) -> dict[str, int]:
        am, bm = a[mask], b[mask]
        n01 = int(np.sum((~am) & bm))
        n10 = int(np.sum(am & (~bm)))
        n11 = int(np.sum(am & bm))
        n00 = int(np.sum((~am) & (~bm)))
        return {
            "n_total": int(len(am)),
            "0->1": n01,
            "1->0": n10,
            "1->1": n11,
            "0->0": n00,
            "net_flips": n01 - n10,
        }

    return {
        "overall": _cnt(np.ones(len(a), dtype=np.bool_)),
        "per_phase": {str(r): _cnt(ph == r) for r in range(8)},
    }


def compute_retrieval_paired_bootstrap(
    ref_correct: np.ndarray | Sequence[bool | int],
    target_correct: np.ndarray | Sequence[bool | int],
    base_ex_ids: np.ndarray | Sequence[int],
    phase_or_residue: np.ndarray | Sequence[int],
    *,
    locked_weak_phases: Sequence[int] = LOCKED_WEAK_PHASES_S42,
    locked_protected_phases: Sequence[int] = LOCKED_PROT_PHASES_S42,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    boot_chunk_size: int = 250,
) -> dict[str, Any]:
    """Paired cluster bootstrap computing ``target - ref`` accuracy deltas in pp."""
    c = np.asarray(ref_correct, dtype=np.bool_)
    p = np.asarray(target_correct, dtype=np.bool_)
    ex = np.asarray(base_ex_ids, dtype=np.int64)
    ph = np.asarray(phase_or_residue, dtype=np.int64) % 8
    if not (c.ndim == 1 and c.shape == p.shape == ex.shape == ph.shape and len(c) > 0):
        raise ValueError("Mismatched or empty 1D arrays for paired retrieval bootstrap.")

    weak_idx = sorted({int(x) for x in locked_weak_phases})
    prot_idx = sorted({int(x) for x in locked_protected_phases})
    if not weak_idx or not prot_idx or (set(weak_idx) & set(prot_idx)):
        raise ValueError("weak_phases and prot_phases must be non-empty and disjoint.")

    uniq_ex, inv = np.unique(ex, return_inverse=True)
    n_clusters = len(uniq_ex)
    ref_sum = np.zeros((n_clusters, 8), dtype=np.float64)
    tgt_sum = np.zeros((n_clusters, 8), dtype=np.float64)
    cnt = np.zeros((n_clusters, 8), dtype=np.float64)
    np.add.at(ref_sum, (inv, ph), c.astype(np.float64))
    np.add.at(tgt_sum, (inv, ph), p.astype(np.float64))
    np.add.at(cnt, (inv, ph), 1.0)

    total_cnt = cnt.sum(axis=0)
    if np.any(total_cnt <= 0):
        raise ValueError(f"Missing mod-8 phases: {[r for r in range(8) if total_cnt[r] <= 0]}")

    ref_acc = (ref_sum.sum(axis=0) / total_cnt) * 100.0
    tgt_acc = (tgt_sum.sum(axis=0) / total_cnt) * 100.0
    delta_pp = tgt_acc - ref_acc

    weak_arr = np.array(weak_idx, dtype=np.int64)
    prot_arr = np.array(prot_idx, dtype=np.int64)

    d_mean_pt = float(delta_pp.mean())
    d_weak_pt = float(delta_pp[weak_arr].mean())
    d_b7_pt = float(delta_pp[7])
    prot_mean_pt = float(delta_pp[prot_arr].mean())
    prot_min_pt = float(delta_pp[prot_arr].min())

    within_gap_ref = float(ref_acc[:7].max() - ref_acc[:7].min())
    within_gap_tgt = float(tgt_acc[:7].max() - tgt_acc[:7].min())
    all_gap_ref = float(ref_acc.max() - ref_acc.min())
    all_gap_tgt = float(tgt_acc.max() - tgt_acc.min())
    worst_phase_lift_pt = float(tgt_acc.min() - ref_acc.min())

    rng = np.random.default_rng(int(seed))
    delta_boot = np.empty((n_boot, 8), dtype=np.float64)
    d_mean_boot = np.empty(n_boot, dtype=np.float64)
    d_weak_boot = np.empty(n_boot, dtype=np.float64)
    d_b7_boot = np.empty(n_boot, dtype=np.float64)
    prot_mean_boot = np.empty(n_boot, dtype=np.float64)
    prot_min_boot = np.empty(n_boot, dtype=np.float64)
    wg_delta_boot = np.empty(n_boot, dtype=np.float64)
    ag_delta_boot = np.empty(n_boot, dtype=np.float64)
    worst_lift_boot = np.empty(n_boot, dtype=np.float64)

    for b0 in range(0, n_boot, boot_chunk_size):
        b1 = min(b0 + boot_chunk_size, n_boot)
        nb = b1 - b0
        idx = rng.integers(0, n_clusters, size=(nb, n_clusters))
        c_b = ref_sum[idx].sum(axis=1)
        p_b = tgt_sum[idx].sum(axis=1)
        n_b = cnt[idx].sum(axis=1)
        ref_b = (c_b / n_b) * 100.0
        tgt_b = (p_b / n_b) * 100.0
        d_b = tgt_b - ref_b

        delta_boot[b0:b1] = d_b
        d_mean_boot[b0:b1] = d_b.mean(axis=1)
        d_weak_boot[b0:b1] = d_b[:, weak_arr].mean(axis=1)
        d_b7_boot[b0:b1] = d_b[:, 7]
        prot_mean_boot[b0:b1] = d_b[:, prot_arr].mean(axis=1)
        prot_min_boot[b0:b1] = d_b[:, prot_arr].min(axis=1)
        wg_delta_boot[b0:b1] = (tgt_b[:, :7].max(axis=1) - tgt_b[:, :7].min(axis=1)) - (
            ref_b[:, :7].max(axis=1) - ref_b[:, :7].min(axis=1)
        )
        ag_delta_boot[b0:b1] = (tgt_b.max(axis=1) - tgt_b.min(axis=1)) - (
            ref_b.max(axis=1) - ref_b.min(axis=1)
        )
        worst_lift_boot[b0:b1] = tgt_b.min(axis=1) - ref_b.min(axis=1)

    flips = compute_paired_flips(c, p, ph)
    per_phase = {
        str(r): {
            "n_samples": int(total_cnt[r]),
            "ref_acc_pct": float(ref_acc[r]),
            "target_acc_pct": float(tgt_acc[r]),
            "delta_pp": float(delta_pp[r]),
            "delta_ci95_pp": _pct_ci95(delta_boot[:, r]),
            "flips": flips["per_phase"][str(r)],
        }
        for r in range(8)
    }

    return {
        "n_samples": int(len(c)),
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "locked_weak_phases": weak_idx,
        "locked_protected_phases": prot_idx,
        "ref_mean_pct": float(ref_acc.mean()),
        "target_mean_pct": float(tgt_acc.mean()),
        "ref_b7_pct": float(ref_acc[7]),
        "target_b7_pct": float(tgt_acc[7]),
        "within_gap_ref_pp": within_gap_ref,
        "within_gap_target_pp": within_gap_tgt,
        "within_gap_delta": _pack_stat(within_gap_tgt - within_gap_ref, wg_delta_boot, unit="pp"),
        "all_gap_ref_pp": all_gap_ref,
        "all_gap_target_pp": all_gap_tgt,
        "all_gap_delta": _pack_stat(all_gap_tgt - all_gap_ref, ag_delta_boot, unit="pp"),
        "worst_phase_lift": _pack_stat(worst_phase_lift_pt, worst_lift_boot, unit="pp"),
        "dMean": _pack_stat(d_mean_pt, d_mean_boot, unit="pp"),
        "dWeak": _pack_stat(d_weak_pt, d_weak_boot, unit="pp"),
        "dB7": _pack_stat(d_b7_pt, d_b7_boot, unit="pp"),
        "protMean": _pack_stat(prot_mean_pt, prot_mean_boot, unit="pp"),
        "protMin": _pack_stat(prot_min_pt, prot_min_boot, unit="pp"),
        "per_phase": per_phase,
        "flips_overall": flips["overall"],
    }


def compute_nll_paired_bootstrap(
    ref_nll: np.ndarray,
    target_nll: np.ndarray,
    base_ex_ids: np.ndarray,
    phase_or_residue: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Paired cluster bootstrap on per-sample ``gold_nll`` (``target - ref``)."""
    r_nll = np.asarray(ref_nll, dtype=np.float64)
    t_nll = np.asarray(target_nll, dtype=np.float64)
    ex = np.asarray(base_ex_ids, dtype=np.int64)
    ph = np.asarray(phase_or_residue, dtype=np.int64) % 8

    uniq_ex, inv = np.unique(ex, return_inverse=True)
    n_c = len(uniq_ex)
    r_sum = np.zeros(n_c, dtype=np.float64)
    t_sum = np.zeros(n_c, dtype=np.float64)
    cnt = np.zeros(n_c, dtype=np.float64)
    np.add.at(r_sum, inv, r_nll)
    np.add.at(t_sum, inv, t_nll)
    np.add.at(cnt, inv, 1.0)

    r_mean = float(r_sum.sum() / cnt.sum())
    t_mean = float(t_sum.sum() / cnt.sum())
    delta_pt = t_mean - r_mean

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    c_b = cnt[idx].sum(axis=1)
    d_b = (t_sum[idx].sum(axis=1) - r_sum[idx].sum(axis=1)) / c_b
    return {
        "ref_gold_nll": r_mean,
        "target_gold_nll": t_mean,
        "delta_gold_nll": _pack_stat(delta_pt, d_b, unit="nll"),
        "per_phase": {
            str(r): {
                "ref_gold_nll": float(r_nll[ph == r].mean()),
                "target_gold_nll": float(t_nll[ph == r].mean()),
                "delta_gold_nll": float(t_nll[ph == r].mean() - r_nll[ph == r].mean()),
            }
            for r in range(8)
        },
    }


# ---------------------------------------------------------------------------
# 2. Token-Weighted NL PPL & Remote-Context Control Bootstrap
# ---------------------------------------------------------------------------


def compute_token_nll_ppl(nll_sum: np.ndarray, n_toks: np.ndarray) -> dict[str, Any]:
    ns = np.asarray(nll_sum, dtype=np.float64)
    nt = np.asarray(n_toks, dtype=np.int64)
    tot_t = int(nt.sum())
    tot_nll = float(ns.sum())
    mean_nll = tot_nll / float(tot_t)
    return {
        "n_docs": int(len(ns)),
        "total_target_tokens": tot_t,
        "nll": float(mean_nll),
        "ppl": float(math.exp(mean_nll)) if math.isfinite(mean_nll) else float("nan"),
    }


def compute_nl_paired_bootstrap(
    ref_nll_sum: np.ndarray,
    ref_n_toks: np.ndarray,
    tgt_nll_sum: np.ndarray,
    tgt_n_toks: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    if not np.array_equal(ref_n_toks, tgt_n_toks):
        raise ValueError("Target token counts differ between reference and target NL units.")
    r_st = compute_token_nll_ppl(ref_nll_sum, ref_n_toks)
    t_st = compute_token_nll_ppl(tgt_nll_sum, tgt_n_toks)
    delta_nll = float(t_st["nll"] - r_st["nll"])
    rel_ppl = float((t_st["ppl"] / r_st["ppl"] - 1.0) * 100.0)

    n_docs = len(ref_nll_sum)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    tok_b = ref_n_toks[idx].sum(axis=1).astype(np.float64)
    d_nll_b = (tgt_nll_sum[idx].sum(axis=1) - ref_nll_sum[idx].sum(axis=1)) / tok_b
    rel_ppl_b = (np.exp(d_nll_b) - 1.0) * 100.0
    return {
        "n_docs": int(n_docs),
        "total_target_tokens": int(r_st["total_target_tokens"]),
        "ref_nll": r_st["nll"],
        "ref_ppl": r_st["ppl"],
        "target_nll": t_st["nll"],
        "target_ppl": t_st["ppl"],
        "delta_nll": delta_nll,
        "delta_nll_ci95": _pct_ci95(d_nll_b),
        "rel_delta_ppl_pct": rel_ppl,
        "rel_delta_ppl_pct_ci95": _pct_ci95(rel_ppl_b),
    }


def compute_long_range_control_metrics(
    clean_full_sum: np.ndarray,
    clean_ctrl_sum: np.ndarray,
    patch_full_sum: np.ndarray,
    patch_ctrl_sum: np.ndarray,
    n_toks: np.ndarray,
    *,
    control_name: str,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    cf_st = compute_token_nll_ppl(clean_full_sum, n_toks)
    cc_st = compute_token_nll_ppl(clean_ctrl_sum, n_toks)
    pf_st = compute_token_nll_ppl(patch_full_sum, n_toks)
    pc_st = compute_token_nll_ppl(patch_ctrl_sum, n_toks)

    g_c = float(cc_st["nll"] - cf_st["nll"])
    g_p = float(pc_st["nll"] - pf_st["nll"])
    n_docs = len(n_toks)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    tok_b = n_toks[idx].sum(axis=1).astype(np.float64)
    g_c_b = (clean_ctrl_sum[idx].sum(axis=1) - clean_full_sum[idx].sum(axis=1)) / tok_b
    g_p_b = (patch_ctrl_sum[idx].sum(axis=1) - patch_full_sum[idx].sum(axis=1)) / tok_b
    g_c_ci = _pct_ci95(g_c_b)

    cfg = STABILITY_GATES[control_name]
    fail_reasons: list[str] = []
    if not (math.isfinite(g_c) and g_c >= float(cfg["min_gain_eps"])):
        fail_reasons.append(f"G_c_below_eps({g_c:.6g})")
    if not (math.isfinite(g_c_ci[0]) and g_c_ci[0] > float(cfg["min_ci_lo_eps"])):
        fail_reasons.append(f"G_c_ci_lo_fail({g_c_ci[0]:.6g})")
    if cfg.get("require_all_boot_positive") and int(np.sum(g_c_b <= 0.0)) > 0:
        fail_reasons.append("nonpos_boot_draws")
    if g_c > 0.0 and ((g_c_ci[1] - g_c_ci[0]) / (2.0 * g_c)) > float(cfg["max_rel_ci_halfwidth"]):
        fail_reasons.append("rel_ci_hw_fail")

    ok = len(fail_reasons) == 0
    out: dict[str, Any] = {
        "control": control_name,
        "G_c": g_c,
        "G_c_ci95": g_c_ci,
        "G_p": g_p,
        "G_p_ci95": _pct_ci95(g_p_b),
        "stability_gate_pass": ok,
        "stability_fail_reasons": fail_reasons,
    }
    if not ok:
        out["retention_ratio"] = "N/A"
        out["retention_ratio_ci95"] = "N/A"
        return out
    valid = g_c_b > 0.0
    out["retention_ratio"] = float(g_p / g_c)
    out["retention_ratio_ci95"] = _pct_ci95(g_p_b[valid] / g_c_b[valid])
    return out


# ---------------------------------------------------------------------------
# 3. Task B Paired Item-Level Bootstrap, McNemar & Holm-Bonferroni
# ---------------------------------------------------------------------------


def compute_task_b_paired_binary(
    ref_bits: Sequence[int] | np.ndarray,
    tgt_bits: Sequence[int] | np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    c = np.asarray(ref_bits, dtype=np.int64)
    p = np.asarray(tgt_bits, dtype=np.int64)
    if c.shape != p.shape or c.ndim != 1:
        raise ValueError("Mismatched 1D binary correctness arrays for Task B.")
    n = int(len(c))
    n_imp = int(np.sum((c == 0) & (p == 1)))
    n_deg = int(np.sum((c == 1) & (p == 0)))
    n_disc = n_imp + n_deg
    mcnemar_p = (
        1.0
        if n_disc == 0
        else float(binomtest(min(n_imp, n_deg), n_disc, p=0.5, alternative="two-sided").pvalue)
    )
    clean_pct = float(c.mean() * 100.0)
    patch_pct = float(p.mean() * 100.0)
    delta_pp = patch_pct - clean_pct

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_delta_pp = (p[boot_idx].mean(axis=1) - c[boot_idx].mean(axis=1)) * 100.0
    ci_lo, ci_hi = _pct_ci95(boot_delta_pp)
    prereg_alert = bool((delta_pp < -1.5) and (ci_hi < 0.0) and (mcnemar_p < 0.05))
    sig_drop = bool((delta_pp < 0.0) and (ci_hi < 0.0) and (mcnemar_p < 0.05))
    return {
        "n_items": n,
        "clean_pct": clean_pct,
        "patch_pct": patch_pct,
        "delta_pp": delta_pp,
        "delta_ci95_pp": [ci_lo, ci_hi],
        "n_improved": n_imp,
        "n_degraded": n_deg,
        "mcnemar_exact_two_sided_p": mcnemar_p,
        "preregistered_degradation_alert": prereg_alert,
        "stat_sig_drop_any": sig_drop,
    }


# ---------------------------------------------------------------------------
# 4. Task C Synchronized PE_acc, PE_NLL & DiD Cluster Bootstrap
# ---------------------------------------------------------------------------


def compute_task_c_synchronized_did(
    models_intact_cf: Mapping[str, tuple[Mapping[str, np.ndarray], Mapping[str, np.ndarray]]],
    *,
    did_pairs: Sequence[tuple[str, str]],
    weak_phases: Sequence[int] = LOCKED_WEAK_PHASES_S42,
    prot_phases: Sequence[int] = LOCKED_PROT_PHASES_S42,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Compute ``PE_acc``, ``PE_NLL``, and synchronized ``DiD(M1, M2) = PE(M1) - PE(M2)``
    strictly INSIDE every ``ex_id``-cluster bootstrap draw (never subtracting CIs).
    """
    weak_arr = np.array(sorted(set(int(x) for x in weak_phases)), dtype=np.int64)
    prot_arr = np.array(sorted(set(int(x) for x in prot_phases)), dtype=np.int64)

    ref_ex: np.ndarray | None = None
    ref_res: np.ndarray | None = None
    aligned_intact: dict[str, dict[str, np.ndarray]] = {}
    aligned_cf: dict[str, dict[str, np.ndarray]] = {}

    for mkey, (ia, ca) in models_intact_cf.items():
        i_ord = np.lexsort((ia["residue"], ia["base_ex_id"]))
        c_ord = np.lexsort((ca["residue"], ca["base_ex_id"]))
        i_ex, i_res = ia["base_ex_id"][i_ord], ia["residue"][i_ord]
        c_ex, c_res = ca["base_ex_id"][c_ord], ca["residue"][c_ord]
        if not (np.array_equal(i_ex, c_ex) and np.array_equal(i_res, c_res)):
            raise ValueError(f"Intact/CF alignment mismatch for model {mkey!r}")
        if ref_ex is None:
            ref_ex, ref_res = i_ex, i_res
        elif not (np.array_equal(i_ex, ref_ex) and np.array_equal(i_res, ref_res)):
            raise ValueError(f"Cross-model alignment mismatch for model {mkey!r}")
        aligned_intact[mkey] = {
            "acc": ia["full_correct"][i_ord].astype(np.float64) * 100.0,
            "nll": ia["gold_nll"][i_ord].astype(np.float64),
        }
        aligned_cf[mkey] = {
            "acc": ca["full_correct"][c_ord].astype(np.float64) * 100.0,
            "nll": ca["gold_nll"][c_ord].astype(np.float64),
        }

    assert ref_ex is not None and ref_res is not None
    uniq_ex, inv = np.unique(ref_ex, return_inverse=True)
    n_clusters = len(uniq_ex)
    ph = (ref_res % 8).astype(np.int64)

    cnt = np.zeros((n_clusters, 8), dtype=np.float64)
    np.add.at(cnt, (inv, ph), 1.0)
    if not np.all(cnt == 1.0):
        raise ValueError("Expected exact 1 row per (base_ex_id, phase_mod8) in Task C.")

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))

    pt_cache: dict[str, dict[str, np.ndarray]] = {}
    boot_cache: dict[str, dict[str, np.ndarray]] = {}
    per_model: dict[str, Any] = {}

    for mkey in models_intact_cf:
        i_acc_mat = np.zeros((n_clusters, 8), dtype=np.float64)
        c_acc_mat = np.zeros((n_clusters, 8), dtype=np.float64)
        i_nll_mat = np.zeros((n_clusters, 8), dtype=np.float64)
        c_nll_mat = np.zeros((n_clusters, 8), dtype=np.float64)
        i_acc_mat[inv, ph] = aligned_intact[mkey]["acc"]
        c_acc_mat[inv, ph] = aligned_cf[mkey]["acc"]
        i_nll_mat[inv, ph] = aligned_intact[mkey]["nll"]
        c_nll_mat[inv, ph] = aligned_cf[mkey]["nll"]

        i_acc_p, c_acc_p = i_acc_mat.mean(axis=0), c_acc_mat.mean(axis=0)
        pe_acc_p = i_acc_p - c_acc_p
        i_nll_p, c_nll_p = i_nll_mat.mean(axis=0), c_nll_mat.mean(axis=0)
        pe_nll_p = c_nll_p - i_nll_p

        i_acc_b = np.empty((n_boot, 8), dtype=np.float64)
        c_acc_b = np.empty((n_boot, 8), dtype=np.float64)
        i_nll_b = np.empty((n_boot, 8), dtype=np.float64)
        c_nll_b = np.empty((n_boot, 8), dtype=np.float64)
        for b0 in range(0, n_boot, 250):
            b1 = min(b0 + 250, n_boot)
            sl = boot_idx[b0:b1]
            i_acc_b[b0:b1] = i_acc_mat[sl].mean(axis=1)
            c_acc_b[b0:b1] = c_acc_mat[sl].mean(axis=1)
            i_nll_b[b0:b1] = i_nll_mat[sl].mean(axis=1)
            c_nll_b[b0:b1] = c_nll_mat[sl].mean(axis=1)

        pe_acc_b = i_acc_b - c_acc_b
        pe_nll_b = c_nll_b - i_nll_b

        pt_cache[mkey] = {"pe_acc": pe_acc_p, "pe_nll": pe_nll_p}
        boot_cache[mkey] = {"pe_acc": pe_acc_b, "pe_nll": pe_nll_b}
        per_phase = {
            str(r): {
                "intact_acc_pct": float(i_acc_p[r]),
                "cf_acc_pct": float(c_acc_p[r]),
                "PE_acc": _pack_stat(float(pe_acc_p[r]), pe_acc_b[:, r], unit="pp"),
                "intact_gold_nll": float(i_nll_p[r]),
                "cf_gold_nll": float(c_nll_p[r]),
                "PE_NLL": _pack_stat(float(pe_nll_p[r]), pe_nll_b[:, r], unit="nll"),
            }
            for r in range(8)
        }
        per_model[mkey] = {
            "overall": {
                "intact_acc_pct": float(i_acc_p.mean()),
                "cf_acc_pct": float(c_acc_p.mean()),
                "PE_acc": _pack_stat(float(pe_acc_p.mean()), pe_acc_b.mean(axis=1), unit="pp"),
                "intact_gold_nll": float(i_nll_p.mean()),
                "cf_gold_nll": float(c_nll_p.mean()),
                "PE_NLL": _pack_stat(float(pe_nll_p.mean()), pe_nll_b.mean(axis=1), unit="nll"),
            },
            "phase_7": per_phase["7"],
            "per_phase": per_phase,
        }

    did_out: dict[str, Any] = {}
    for m1, m2 in did_pairs:
        did_acc_p = pt_cache[m1]["pe_acc"] - pt_cache[m2]["pe_acc"]
        did_nll_p = pt_cache[m1]["pe_nll"] - pt_cache[m2]["pe_nll"]
        did_acc_b = boot_cache[m1]["pe_acc"] - boot_cache[m2]["pe_acc"]
        did_nll_b = boot_cache[m1]["pe_nll"] - boot_cache[m2]["pe_nll"]
        did_out[f"{m1}__minus__{m2}"] = {
            "overall": {
                "DiD_acc": _pack_stat(float(did_acc_p.mean()), did_acc_b.mean(axis=1), unit="pp"),
                "DiD_NLL": _pack_stat(float(did_nll_p.mean()), did_nll_b.mean(axis=1), unit="nll"),
            },
            "weak": {
                "DiD_acc": _pack_stat(
                    float(did_acc_p[weak_arr].mean()), did_acc_b[:, weak_arr].mean(axis=1), unit="pp"
                ),
                "DiD_NLL": _pack_stat(
                    float(did_nll_p[weak_arr].mean()), did_nll_b[:, weak_arr].mean(axis=1), unit="nll"
                ),
            },
            "prot": {
                "DiD_acc": _pack_stat(
                    float(did_acc_p[prot_arr].mean()), did_acc_b[:, prot_arr].mean(axis=1), unit="pp"
                ),
                "DiD_NLL": _pack_stat(
                    float(did_nll_p[prot_arr].mean()), did_nll_b[:, prot_arr].mean(axis=1), unit="nll"
                ),
            },
            "phase_7": {
                "DiD_acc": _pack_stat(float(did_acc_p[7]), did_acc_b[:, 7], unit="pp"),
                "DiD_NLL": _pack_stat(float(did_nll_p[7]), did_nll_b[:, 7], unit="nll"),
            },
        }

    return {
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "models": per_model,
        "did_contrasts": did_out,
    }


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute paired cluster-bootstrap CIs, Holm-Bonferroni adjustments, and Task C DiD statistics."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ret = sub.add_parser("retrieval", help="Paired cluster bootstrap between two retrieval eval NPZ files.")
    p_ret.add_argument("--ref-npz", type=Path, required=True, help="Reference model retrieval eval NPZ (e.g., Clean).")
    p_ret.add_argument("--target-npz", type=Path, required=True, help="Target model retrieval eval NPZ.")
    p_ret.add_argument("--weak-phases", type=int, nargs="+", default=list(LOCKED_WEAK_PHASES_S42))
    p_ret.add_argument("--prot-phases", type=int, nargs="+", default=list(LOCKED_PROT_PHASES_S42))
    p_ret.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p_ret.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    p_ret.add_argument("--output-json", type=Path, default=None)

    p_nl = sub.add_parser("nl", help="Token-weighted NL PPL paired bootstrap between two NL eval NPZ files.")
    p_nl.add_argument("--ref-npz", type=Path, required=True)
    p_nl.add_argument("--target-npz", type=Path, required=True)
    p_nl.add_argument("--slice", choices=["full", "suffix"], default="full")
    p_nl.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p_nl.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    p_nl.add_argument("--output-json", type=Path, default=None)

    p_tb = sub.add_parser("task-b", help="Task B paired item bootstrap, McNemar p, and Holm-Bonferroni correction.")
    p_tb.add_argument("--clean-json", type=Path, nargs="+", required=True, help="Clean Task B unit JSON file(s).")
    p_tb.add_argument("--target-json", type=Path, nargs="+", required=True, help="Matched target Task B unit JSON file(s).")
    p_tb.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p_tb.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    p_tb.add_argument("--output-json", type=Path, default=None)

    p_tc = sub.add_parser("task-c", help="Task C synchronized PE_acc, PE_NLL, and DiD cluster bootstrap.")
    p_tc.add_argument("--ref-intact-npz", type=Path, required=True, help="Reference model intact FW-Repeat NPZ.")
    p_tc.add_argument("--ref-cf-npz", type=Path, required=True, help="Reference model CF FW-Repeat NPZ.")
    p_tc.add_argument("--target-intact-npz", type=Path, required=True, help="Target model intact FW-Repeat NPZ.")
    p_tc.add_argument("--target-cf-npz", type=Path, required=True, help="Target model CF FW-Repeat NPZ.")
    p_tc.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p_tc.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED)
    p_tc.add_argument("--output-json", type=Path, default=None)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out: dict[str, Any]

    if args.command == "retrieval":
        ref = _load_npz_dict(args.ref_npz)
        tgt = _load_npz_dict(args.target_npz)
        if not (
            np.array_equal(ref["base_ex_id"], tgt["base_ex_id"])
            and np.array_equal(ref["residue"], tgt["residue"])
        ):
            raise ValueError("Alignment mismatch in base_ex_id or residue between ref and target NPZ.")
        out = {
            "full_acc": compute_retrieval_paired_bootstrap(
                ref["full_correct"],
                tgt["full_correct"],
                ref["base_ex_id"],
                ref["residue"],
                locked_weak_phases=args.weak_phases,
                locked_protected_phases=args.prot_phases,
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "gold_nll": compute_nll_paired_bootstrap(
                ref["gold_nll"],
                tgt["gold_nll"],
                ref["base_ex_id"],
                ref["residue"],
                n_boot=args.n_boot,
                seed=args.seed,
            ),
        }
        if "cand_correct" in ref and "cand_correct" in tgt:
            out["cand_acc"] = compute_retrieval_paired_bootstrap(
                ref["cand_correct"],
                tgt["cand_correct"],
                ref["base_ex_id"],
                ref["residue"],
                locked_weak_phases=args.weak_phases,
                locked_protected_phases=args.prot_phases,
                n_boot=args.n_boot,
                seed=args.seed,
            )

    elif args.command == "nl":
        ref = _load_npz_dict(args.ref_npz)
        tgt = _load_npz_dict(args.target_npz)
        out = compute_nl_paired_bootstrap(
            ref[f"{args.slice}_nll_sum"],
            ref[f"{args.slice}_n_target_tokens"],
            tgt[f"{args.slice}_nll_sum"],
            tgt[f"{args.slice}_n_target_tokens"],
            n_boot=args.n_boot,
            seed=args.seed,
        )

    elif args.command == "task-b":
        if len(args.clean_json) != len(args.target_json):
            raise ValueError("--clean-json and --target-json must have equal counts.")
        rows: list[dict[str, Any]] = []
        raw_ps: list[float] = []
        for cp, tp in zip(args.clean_json, args.target_json):
            cdoc = json.loads(cp.read_text(encoding="utf-8"))
            tdoc = json.loads(tp.read_text(encoding="utf-8"))
            cr = cdoc.get("result", cdoc)
            tr = tdoc.get("result", tdoc)
            if cr["item_order_sha256"] != tr["item_order_sha256"]:
                raise ValueError(f"item_order_sha256 mismatch between {cp.name} and {tp.name}")
            acc_st = compute_task_b_paired_binary(
                cr["correct_acc_bits"], tr["correct_acc_bits"], n_boot=args.n_boot, seed=args.seed
            )
            raw_ps.append(acc_st["mcnemar_exact_two_sided_p"])
            row: dict[str, Any] = {
                "benchmark_id": cr["benchmark_id"],
                "item_order_sha256": cr["item_order_sha256"],
                "acc": acc_st,
                "acc_norm": None,
            }
            if cr.get("correct_acc_norm_bits") is not None and tr.get("correct_acc_norm_bits") is not None:
                row["acc_norm"] = compute_task_b_paired_binary(
                    cr["correct_acc_norm_bits"],
                    tr["correct_acc_norm_bits"],
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
            rows.append(row)
        holm_ps = holm_bonferroni_adjust(raw_ps)
        for row, hp in zip(rows, holm_ps):
            row["acc"]["holm_adjusted_p"] = hp
        out = {"n_pairs": len(rows), "benchmarks": rows}

    elif args.command == "task-c":
        out = compute_task_c_synchronized_did(
            {
                "ref": (_load_npz_dict(args.ref_intact_npz), _load_npz_dict(args.ref_cf_npz)),
                "target": (_load_npz_dict(args.target_intact_npz), _load_npz_dict(args.target_cf_npz)),
            },
            did_pairs=[("target", "ref")],
            n_boot=args.n_boot,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")

    text = json.dumps(out, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
