#!/usr/bin/env python3
"""Deterministic CPU-Only Out-of-Family `xtask_v1` Benchmark Builder.

Constructs the three disjoint out-of-family phase-controlled retrieval suites
(1,000 base examples x 8 mod-8 phases = 8,000 prompts each; 24,000 total)
with zero model accuracy or perplexity filtering:

  1. ``xtask_fw_natural_repeat`` (open-vocab, Delta_KV = 1):
     Earliest repeated content-word bigram ``(A, B)`` from FineWeb-Edu shards
     prefixed by Design-A residue-balanced HQES lines in ``[900k, 930k)``.
  2. ``xtask_prose_narrative_recall`` (64-way candidate pool, Delta_KV = 4):
     Zero-shot English prose narrative with 8 entities and Design-A balanced
     prefill/postfill HQES lines in ``[930k, 965k)``.
  3. ``xtask_code_config_binding`` (64-way candidate pool, Delta_KV = 3):
     Zero-shot Python assignment/assert binding with Design-A balanced
     prefill/postfill HQES comment lines in ``[965k, 1,000k)``.

Uses exact integer-arithmetic Design-A (modulus=8, start_multiple=3, n=2;
theoretical mean L_pre = 40, variance = 83/3, max phase diff = 0.0 < 1e-12)
and honestly reports finite-sample empirical moment spread across phases.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

import numpy as np

EOS_TOKEN_ID = 151643
NL_TOKEN_ID = 198
NL2_TOKEN_ID = 271
DOT_NL2_TOKEN_ID = 382

# Exact 170-word stopword exclusion list for Suite 1 (case-folded).
SUITE1_STOPWORDS_CASEFOLD: tuple[str, ...] = (
    "about", "above", "across", "after", "again", "against", "almost", "along",
    "already", "also", "although", "always", "among", "another", "around", "back",
    "because", "been", "before", "behind", "being", "below", "beside", "between",
    "beyond", "both", "cannot", "could", "despite", "does", "doing", "done",
    "down", "during", "each", "either", "enough", "even", "every", "except",
    "first", "found", "from", "good", "great", "have", "having", "here",
    "high", "however", "inside", "instead", "into", "just", "know", "large",
    "last", "less", "like", "little", "long", "look", "made", "make",
    "many", "means", "might", "more", "most", "much", "must", "near",
    "need", "neither", "never", "next", "often", "once", "only", "other",
    "outside", "over", "part", "people", "place", "rather", "regarding", "said",
    "same", "says", "seem", "seems", "several", "shall", "should", "show",
    "since", "small", "some", "something", "sometimes", "state", "states", "still",
    "such", "system", "take", "tell", "than", "that", "their", "them",
    "then", "there", "therefore", "these", "they", "thing", "things", "think",
    "this", "those", "though", "three", "through", "throughout", "time", "today",
    "together", "toward", "towards", "turn", "under", "unlike", "until", "upon",
    "used", "using", "versus", "very", "want", "ways", "week", "well",
    "went", "were", "what", "when", "where", "whether", "which", "while",
    "whole", "whom", "whose", "wide", "will", "with", "within", "without",
    "word", "words", "work", "world", "would", "year", "years", "your",
)

# Locked 64x64 Suite 2 vocabulary pool (landmarks/structures -> materials/minerals).
SUITE2_KEYS: tuple[tuple[str, str, int], ...] = (
    ("dock", " dock", 27549), ("outpost", " outpost", 95578), ("forge", " forge", 56628),
    ("fortress", " fortress", 69838), ("bay", " bay", 22708), ("cellar", " cellar", 75775),
    ("pier", " pier", 21944), ("shrine", " shrine", 73548), ("coast", " coast", 13648),
    ("hollow", " hollow", 41802), ("terrace", " terrace", 51478), ("basin", " basin", 57209),
    ("fort", " fort", 11845), ("attic", " attic", 73621), ("cabin", " cabin", 13386),
    ("waterfall", " waterfall", 69051), ("stable", " stable", 15175), ("shore", " shore", 30184),
    ("mansion", " mansion", 51428), ("plateau", " plateau", 64288), ("cape", " cape", 64292),
    ("museum", " museum", 23971), ("slope", " slope", 30232), ("jungle", " jungle", 44420),
    ("channel", " channel", 5496), ("ridge", " ridge", 57833), ("arch", " arch", 5325),
    ("castle", " castle", 32584), ("harbor", " harbor", 56411), ("reef", " reef", 70045),
    ("forest", " forest", 13638), ("creek", " creek", 64405), ("highway", " highway", 26736),
    ("terminal", " terminal", 15022), ("brewery", " brewery", 49195), ("sanctuary", " sanctuary", 50539),
    ("quarry", " quarry", 36070), ("corridor", " corridor", 45879), ("monument", " monument", 36897),
    ("swamp", " swamp", 66072), ("hall", " hall", 13994), ("chapel", " chapel", 82149),
    ("marsh", " marsh", 31996), ("alley", " alley", 52950), ("stream", " stream", 4269),
    ("summit", " summit", 28948), ("chamber", " chamber", 24220), ("barn", " barn", 32319),
    ("avenue", " avenue", 61703), ("plain", " plain", 14396), ("tunnel", " tunnel", 25629),
    ("market", " market", 3081), ("beach", " beach", 11321), ("cottage", " cottage", 45622),
    ("mound", " mound", 72166), ("estate", " estate", 12394), ("dam", " dam", 3739),
    ("mine", " mine", 10485), ("temple", " temple", 26752), ("hill", " hill", 23946),
    ("library", " library", 6733), ("valley", " valley", 33581), ("warehouse", " warehouse", 30112),
    ("cathedral", " cathedral", 79150),
)

SUITE2_VALUES: tuple[tuple[str, str, int], ...] = (
    ("clay", " clay", 36048), ("fir", " fir", 33992), ("zinc", " zinc", 48501),
    ("uranium", " uranium", 53844), ("plaster", " plaster", 61927), ("crystal", " crystal", 25055),
    ("maple", " maple", 54380), ("nylon", " nylon", 51055), ("steel", " steel", 9509),
    ("bronze", " bronze", 39807), ("lavender", " lavender", 80360), ("jade", " jade", 85015),
    ("iron", " iron", 11001), ("wool", " wool", 38540), ("gravel", " gravel", 41523),
    ("ebony", " ebony", 53096), ("copper", " copper", 23285), ("platinum", " platinum", 62227),
    ("calcium", " calcium", 34619), ("porcelain", " porcelain", 77642), ("leather", " leather", 17553),
    ("ceramic", " ceramic", 42024), ("rubber", " rubber", 22674), ("concrete", " concrete", 14175),
    ("fleece", " fleece", 91990), ("mud", " mud", 26183), ("sulfur", " sulfur", 71491),
    ("tar", " tar", 12183), ("ash", " ash", 23828), ("lead", " lead", 2990),
    ("helium", " helium", 96507), ("quartz", " quartz", 51155), ("resin", " resin", 53514),
    ("slate", " slate", 50580), ("rose", " rose", 16009), ("linen", " linen", 54015),
    ("foil", " foil", 46399), ("vinyl", " vinyl", 33449), ("chrome", " chrome", 26429),
    ("brass", " brass", 36038), ("cork", " cork", 89324), ("marble", " marble", 41290),
    ("velvet", " velvet", 71326), ("oak", " oak", 37871), ("charcoal", " charcoal", 60103),
    ("pine", " pine", 33597), ("violet", " violet", 79736), ("potassium", " potassium", 61175),
    ("iris", " iris", 63942), ("ivory", " ivory", 69816), ("elm", " elm", 42205),
    ("diamond", " diamond", 22205), ("titanium", " titanium", 70304), ("moss", " moss", 77243),
    ("silicon", " silicon", 50592), ("asphalt", " asphalt", 45262), ("shale", " shale", 74005),
    ("lithium", " lithium", 56807), ("cotton", " cotton", 23522), ("coral", " coral", 52003),
    ("sand", " sand", 9278), ("pearl", " pearl", 69623), ("canvas", " canvas", 10041),
    ("mortar", " mortar", 57460),
)

# Locked 64x64 Suite 3 vocabulary pool (Python config identifiers -> string values).
SUITE3_KEYS: tuple[tuple[str, str, int], ...] = (
    ("units", " units", 8153), ("entry", " entry", 4343), ("orbit", " orbit", 26507),
    ("layer", " layer", 6193), ("reset", " reset", 7585), ("title", " title", 2265),
    ("field", " field", 2070), ("probe", " probe", 21730), ("staff", " staff", 5570),
    ("notes", " notes", 8388), ("pause", " pause", 18087), ("query", " query", 3239),
    ("start", " start", 1191), ("pulse", " pulse", 27235), ("solve", " solve", 11625),
    ("sleep", " sleep", 6084), ("error", " error", 1465), ("ports", " ports", 20325),
    ("shard", " shard", 52069), ("hosts", " hosts", 18432), ("waits", " waits", 46936),
    ("modal", " modal", 13228), ("close", " close", 3265), ("ready", " ready", 5527),
    ("proxy", " proxy", 13291), ("steps", " steps", 7354), ("rooms", " rooms", 12026),
    ("files", " files", 3542), ("style", " style", 1707), ("suite", " suite", 16182),
    ("build", " build", 1936), ("stand", " stand", 2498), ("views", " views", 6194),
    ("roots", " roots", 19703), ("pipes", " pipes", 31175), ("merge", " merge", 10880),
    ("draft", " draft", 9960), ("sizes", " sizes", 12282), ("specs", " specs", 32247),
    ("trace", " trace", 11655), ("scene", " scene", 6109), ("unity", " unity", 30326),
    ("hooks", " hooks", 29677), ("walls", " walls", 14285), ("macro", " macro", 18072),
    ("users", " users", 3847), ("shell", " shell", 12528), ("ratio", " ratio", 11341),
    ("rules", " rules", 5601), ("ultra", " ultra", 23998), ("block", " block", 2504),
    ("mutex", " mutex", 30863), ("prior", " prior", 4867), ("peers", " peers", 25029),
    ("gauge", " gauge", 30890), ("limit", " limit", 3930), ("panel", " panel", 6945),
    ("chord", " chord", 43221), ("click", " click", 4205), ("spans", " spans", 44295),
    ("stage", " stage", 6430), ("lists", " lists", 11469), ("token", " token", 3950),
    ("react", " react", 13767),
)

SUITE3_VALUES: tuple[tuple[str, str, int], ...] = (
    ("cross", "cross", 28842), ("equal", "equal", 25795), ("assign", "assign", 6983),
    ("public", "public", 888), ("extend", "extend", 25048), ("north", "north", 61895),
    ("render", "render", 7322), ("west", "west", 11039), ("backup", "backup", 31371),
    ("alter", "alter", 37277), ("basic", "basic", 22342), ("export", "export", 1533),
    ("cancel", "cancel", 18515), ("brace", "brace", 31237), ("south", "south", 66484),
    ("east", "east", 60501), ("window", "window", 5507), ("dense", "dense", 80286),
    ("shader", "shader", 45534), ("direct", "direct", 19798), ("secure", "secure", 25132),
    ("fiber", "fiber", 82945), ("deploy", "deploy", 35794), ("expect", "expect", 17119),
    ("crawl", "crawl", 94899), ("toggle", "toggle", 17703), ("decode", "decode", 18196),
    ("master", "master", 13629), ("append", "append", 5090), ("reject", "reject", 46996),
    ("insert", "insert", 4208), ("bench", "bench", 27024), ("parser", "parser", 9657),
    ("buffer", "buffer", 7573), ("alpha", "alpha", 7141), ("blast", "blast", 63317),
    ("double", "double", 4331), ("bonus", "bonus", 57469), ("encode", "encode", 6180),
    ("kernel", "kernel", 23248), ("module", "module", 4352), ("normal", "normal", 8252),
    ("board", "board", 2482), ("curve", "curve", 50051), ("adjust", "adjust", 38719),
    ("craft", "craft", 7712), ("sector", "sector", 44757), ("stride", "stride", 47057),
    ("region", "region", 3943), ("azure", "azure", 39495), ("built", "built", 46239),
    ("omega", "omega", 32696), ("fixed", "fixed", 22021), ("cipher", "cipher", 67586),
    ("brown", "brown", 64461), ("daily", "daily", 48074), ("tester", "tester", 73358),
    ("listen", "listen", 36337), ("basis", "basis", 88826), ("domain", "domain", 12204),
    ("gamma", "gamma", 32214), ("blind", "blind", 92909), ("theta", "theta", 15976),
    ("carry", "carry", 73765),
)


# ---------------------------------------------------------------------------
# 1. Self-Contained Exact Rational Design-A Protocol & Native Mask Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DesignA:
    """Exact integer arithmetic for Design-A residue-balanced prefill lengths."""

    modulus: int = 8
    start_multiple: int = 3
    n: int = 2

    @property
    def filler_width(self) -> int:
        return 2 * self.n * self.modulus - 3 * (self.modulus - 1)

    @property
    def offset(self) -> int:
        return self.start_multiple * self.modulus

    def to_dict(self) -> dict[str, int]:
        return {**asdict(self), "filler_width": self.filler_width}


DESIGN_A_LOCKED = DesignA(modulus=8, start_multiple=3, n=2)


def exact_design_a_counts(design: DesignA = DESIGN_A_LOCKED) -> dict[int, int]:
    counts: Counter[int] = Counter({0: 1})
    for width in (
        design.modulus - 1,
        design.modulus - 1,
        design.modulus - 1,
        design.filler_width,
    ):
        nxt: Counter[int] = Counter()
        for subtotal, mult in counts.items():
            for draw in range(width + 1):
                nxt[subtotal + draw] += mult
        counts = nxt
    return {design.offset + L: counts[L] for L in range(min(counts), max(counts) + 1)}


def conditional_pmf(residue: int, design: DesignA = DESIGN_A_LOCKED) -> dict[int, Fraction]:
    raw = {
        L: cnt
        for L, cnt in exact_design_a_counts(design).items()
        if L % design.modulus == (residue % design.modulus)
    }
    denom = sum(raw.values())
    return {L: Fraction(cnt, denom) for L, cnt in raw.items()}


def raw_moment(dist: Mapping[int, Fraction], order: int) -> Fraction:
    total = Fraction(0)
    for L, prob in dist.items():
        total += (Fraction(L) ** order) * prob
    return total


def verify_design_a_moments(design: DesignA = DESIGN_A_LOCKED, *, tol: float = 1e-12) -> dict[str, Any]:
    """Verify exact residue-independence of theoretical mean and variance."""
    means_f, vars_f, masses_f = [], [], []
    means_q, vars_q = [], []
    for r in range(design.modulus):
        pmf = conditional_pmf(r, design)
        mass = sum(pmf.values(), Fraction(0))
        m1 = raw_moment(pmf, 1)
        m2 = raw_moment(pmf, 2)
        var = m2 - m1 * m1
        masses_f.append(float(mass))
        means_f.append(float(m1))
        vars_f.append(float(var))
        means_q.append(m1)
        vars_q.append(var)

    max_mean_diff = max(abs(x - means_f[0]) for x in means_f)
    max_var_diff = max(abs(x - vars_f[0]) for x in vars_f)
    exact_eq = all(m == means_q[0] for m in means_q) and all(v == vars_q[0] for v in vars_q)
    if not (exact_eq and max_mean_diff < tol and max_var_diff < tol):
        raise AssertionError(
            f"Design-A moment check failed: max_mean_diff={max_mean_diff:.3e}, max_var_diff={max_var_diff:.3e}"
        )
    return {
        "ok": True,
        "design": design.to_dict(),
        "theoretical_mean_L_pre": means_f[0],
        "theoretical_var_L_pre": vars_f[0],
        "theoretical_mean_L_pre_exact": f"{means_q[0].numerator}/{means_q[0].denominator}",
        "theoretical_var_L_pre_exact": f"{vars_q[0].numerator}/{vars_q[0].denominator}",
        "theoretical_max_mean_diff": float(max_mean_diff),
        "theoretical_max_var_diff": float(max_var_diff),
        "exact_rational_identity": exact_eq,
    }


def sample_design_a_length(rng: random.Random, design: DesignA, residue: int) -> int:
    pmf = conditional_pmf(residue % design.modulus, design)
    lengths = [int(k) for k in pmf.keys()]
    weights = [float(v) for v in pmf.values()]
    return int(rng.choices(lengths, weights=weights, k=1)[0])


def check_rescsa_c0_native_mask(t_k: int, t_v: int, t_x: int, *, stride: int = 8, local_t: int = 16) -> bool:
    """Exact native ResCSA C0 (W=8, S=8, T=16) mask check: both t_K and t_V are strictly
    outside T_x's local window and their compressed entries are causally closed at T_x.
    """
    if not (0 <= t_k < t_v < t_x):
        return False
    outside_local = (t_k <= t_x - local_t) and (t_v <= t_x - local_t)
    comp_closed = (((t_k // stride) + 1) * stride - 1 <= t_x) and (
        ((t_v // stride) + 1) * stride - 1 <= t_x
    )
    return bool(outside_local and comp_closed)


def compute_empirical_moments_by_phase(
    t_k_arr: Sequence[int] | np.ndarray,
    phase_arr: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Honestly report finite-sample empirical mean, variance, min, and max of t_K by phase."""
    tk = np.asarray(t_k_arr, dtype=np.float64)
    ph = np.asarray(phase_arr, dtype=np.int64) % 8
    by_phase: dict[str, Any] = {}
    means, variances = [], []
    for r in range(8):
        sub = tk[ph == r]
        m = float(sub.mean())
        v = float(sub.var(ddof=0))
        means.append(m)
        variances.append(v)
        by_phase[str(r)] = {
            "count": int(len(sub)),
            "mean_tK": m,
            "var_tK": v,
            "min_tK": int(sub.min()),
            "max_tK": int(sub.max()),
        }
    return {
        "by_phase": by_phase,
        "empirical_max_mean_diff": float(max(means) - min(means)),
        "empirical_max_var_diff": float(max(variances) - min(variances)),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. HQES Filler Curator & Multi-Sentence Composer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolEntry:
    source_word: str
    text: str
    token_id: int


@dataclass(frozen=True)
class CuratedFiller:
    line_index: int
    raw_text: str
    rendered_text: str
    token_ids: tuple[int, ...]


def curate_hqes_bins(
    hqes_path: Path,
    tokenizer: Any,
    *,
    line_start: int,
    line_end: int,
    min_len: int,
    max_len: int,
    max_per_bin: int,
    shuffle_seed: int,
    render_fn: Any,
    boundary_check_pairs: Sequence[tuple[str, str]],
    forbidden_token_ids: Collection[int],
    excluded_texts: Collection[str] = (),
    excluded_line_indices: Collection[int] = (),
) -> dict[int, tuple[CuratedFiller, ...]]:
    """Curate exact-length, boundary-additive HQES fillers strictly from ``[line_start, line_end)``."""
    forbid = (
        frozenset(int(x) for x in forbidden_token_ids)
        | set(getattr(tokenizer, "all_special_ids", ()) or ())
        | {EOS_TOKEN_ID}
    )
    excl_t = frozenset(excluded_texts)
    excl_l = frozenset(int(x) for x in excluded_line_indices)

    raw_rows: list[tuple[int, str]] = []
    opener = gzip.open if hqes_path.suffix == ".gz" else open
    with opener(hqes_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < line_start:
                continue
            if idx >= line_end:
                break
            if idx in excl_l:
                continue
            s = line.strip()
            if not s or s in excl_t or "\n" in s or "\r" in s:
                continue
            raw_rows.append((idx, s))

    rng = np.random.default_rng(shuffle_seed)
    order = rng.permutation(len(raw_rows))

    pre_enc_pairs = [
        (
            pre_s,
            post_s,
            tuple(tokenizer.encode(pre_s, add_special_tokens=False)) if pre_s else (),
            tuple(tokenizer.encode(post_s, add_special_tokens=False)) if post_s else (),
        )
        for pre_s, post_s in boundary_check_pairs
    ]

    bins: dict[int, list[CuratedFiller]] = {L: [] for L in range(min_len, max_len + 1)}
    seen_texts: set[str] = set()
    chunk_sz = 4096

    def _full() -> bool:
        return all(len(bins[L]) >= max_per_bin for L in range(min_len, max_len + 1))

    for pos in range(0, len(order), chunk_sz):
        if _full():
            break
        batch_meta: list[tuple[int, str, str]] = []
        for idx_r in order[pos : pos + chunk_sz]:
            li, raw_s = raw_rows[int(idx_r)]
            if raw_s in seen_texts:
                continue
            seen_texts.add(raw_s)
            batch_meta.append((li, raw_s, render_fn(raw_s)))
        if not batch_meta:
            continue
        encs = tokenizer([m[2] for m in batch_meta], add_special_tokens=False)["input_ids"]
        for (li, raw_s, rendered), enc in zip(batch_meta, encs):
            L = len(enc)
            if L < min_len or L > max_len or len(bins[L]) >= max_per_bin:
                continue
            t_ids = tuple(int(x) for x in enc)
            if forbid.intersection(t_ids):
                continue
            if tokenizer.decode(list(t_ids)) != rendered:
                continue
            ok_bound = True
            for pre_s, post_s, pre_ids, post_ids in pre_enc_pairs:
                if tuple(tokenizer.encode(pre_s + rendered + post_s, add_special_tokens=False)) != (
                    *pre_ids,
                    *t_ids,
                    *post_ids,
                ):
                    ok_bound = False
                    break
            if ok_bound:
                bins[L].append(
                    CuratedFiller(line_index=li, raw_text=raw_s, rendered_text=rendered, token_ids=t_ids)
                )

    missing = [L for L in range(min_len, max_len + 1) if len(bins[L]) < 2]
    if missing:
        raise RuntimeError(f"Insufficient HQES bins in [{line_start}, {line_end}): missing={missing[:15]}")
    return {L: tuple(v) for L, v in bins.items()}


def compose_multi_sentence_filler(
    target_length: int,
    bins: Mapping[int, Sequence[CuratedFiller]],
    *,
    min_chunk: int,
    max_chunk: int,
    rng: random.Random,
    tokenizer: Any,
    forbidden_line_indices: Collection[int] = (),
) -> tuple[str, tuple[int, ...], list[int], list[str]]:
    forb_base = set(forbidden_line_indices)
    for _ in range(128):
        rem = target_length
        chosen: list[CuratedFiller] = []
        used = set(forb_base)
        ok = True
        while rem > 0:
            if min_chunk <= rem <= max_chunk:
                c_len = rem
            else:
                hi = min(max_chunk, rem - min_chunk)
                lo = min_chunk
                if hi < lo:
                    ok = False
                    break
                c_len = rng.randint(lo, hi)
            pool = [c for c in bins[c_len] if c.line_index not in used]
            if not pool:
                ok = False
                break
            pick = rng.choice(pool)
            chosen.append(pick)
            used.add(pick.line_index)
            rem -= c_len
        if not ok:
            continue
        text = "".join(c.rendered_text for c in chosen)
        ids = tuple(t for c in chosen for t in c.token_ids)
        if len(ids) == target_length and tuple(tokenizer.encode(text, add_special_tokens=False)) == ids:
            return text, ids, [c.line_index for c in chosen], [c.raw_text for c in chosen]
    raise RuntimeError(f"Failed to compose additive multi-sentence filler of length {target_length}")


# ---------------------------------------------------------------------------
# 3. Suite 1: `xtask_fw_natural_repeat`
# ---------------------------------------------------------------------------


def build_suite1_eligible_token_table(
    tokenizer: Any,
    stopwords_cf: Collection[str] = SUITE1_STOPWORDS_CASEFOLD,
    *,
    pattern: str = r"^ [A-Za-z]{4,}$",
) -> dict[int, str]:
    rx = re.compile(pattern)
    sw = {w.strip().casefold() for w in stopwords_cf}
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ()) | {EOS_TOKEN_ID}
    eligible: dict[int, str] = {}
    for tid in range(len(tokenizer)):
        if tid in special_ids:
            continue
        s = tokenizer.decode([tid])
        if "\ufffd" in s or not rx.fullmatch(s):
            continue
        cf = s.strip().casefold()
        if cf in sw:
            continue
        if tokenizer.encode(s, add_special_tokens=False) != [tid]:
            continue
        eligible[tid] = cf
    return eligible


def find_earliest_valid_repeat_bigram(
    doc_toks: Sequence[int],
    tokenizer: Any,
    eligible_tokens: Mapping[int, str],
    *,
    c_doc: int = 16,
    min_dist: int = 48,
    max_dist: int = 320,
    special_ids: Collection[int] = (EOS_TOKEN_ID,),
) -> dict[str, Any] | None:
    """Purely phase-independent deterministic finder for the earliest valid repeated bigram."""
    n = len(doc_toks)
    if n < c_doc + min_dist + 3:
        return None
    sp = frozenset(int(x) for x in special_ids)

    pos_map: dict[int, list[int]] = {}
    for i in range(n - 1):
        tid = int(doc_toks[i])
        if tid in eligible_tokens:
            pos_map.setdefault(tid, []).append(i)

    candidates: list[tuple[int, int, int, int]] = []
    for tok_a, positions in pos_map.items():
        if len(positions) < 2:
            continue
        a_cf = eligible_tokens[tok_a]
        for idx_p in range(len(positions) - 1):
            s_k = positions[idx_p]
            if s_k < c_doc:
                continue
            s_0 = s_k - c_doc
            if idx_p > 0 and positions[idx_p - 1] >= s_0:
                continue
            s_q = positions[idx_p + 1]
            dist = s_q - (s_k + 1)
            if dist < min_dist or dist > max_dist or s_q + 1 >= n:
                continue
            tok_b = int(doc_toks[s_k + 1])
            if int(doc_toks[s_q + 1]) != tok_b:
                continue
            if tok_b not in eligible_tokens or eligible_tokens[tok_b] == a_cf:
                continue
            candidates.append((s_q, s_k, tok_a, tok_b))

    if not candidates:
        return None
    candidates.sort()

    for s_q, s_k, tok_a, tok_b in candidates:
        s_0 = s_k - c_doc
        slice_ids = [int(x) for x in doc_toks[s_0 : s_q + 1]]
        if any(t in sp for t in slice_ids) or tok_b in sp:
            continue
        if slice_ids.count(tok_a) != 2 or slice_ids[c_doc] != tok_a or slice_ids[-1] != tok_a:
            continue
        if slice_ids[c_doc + 1] != tok_b:
            continue
        doc_slice_text = tokenizer.decode(slice_ids)
        b_text = tokenizer.decode([tok_b])
        if "\ufffd" in doc_slice_text or "\ufffd" in b_text:
            continue
        if tokenizer.encode(doc_slice_text, add_special_tokens=False) != slice_ids:
            continue
        if tokenizer.encode("\n\n" + doc_slice_text, add_special_tokens=False) != (
            [NL2_TOKEN_ID] + slice_ids
        ):
            continue
        if tokenizer.encode("\n\n" + doc_slice_text + b_text, add_special_tokens=False) != (
            [NL2_TOKEN_ID] + slice_ids + [tok_b]
        ):
            continue
        return {
            "s_0": int(s_0),
            "s_K": int(s_k),
            "s_Q": int(s_q),
            "A": int(tok_a),
            "B": int(tok_b),
            "a_text": tokenizer.decode([tok_a]),
            "b_text": b_text,
            "dist_Tx_minus_tV": int(s_q - (s_k + 1)),
            "doc_slice_ids": slice_ids,
            "doc_slice_text": doc_slice_text,
        }
    return None


def _load_historical_fw_dedup(paths: Sequence[Path]) -> dict[str, set[str]]:
    doc_ids: set[str] = set()
    doc_urls: set[str] = set()
    text_shas: set[str] = set()
    token_shas: set[str] = set()
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            if "input_ids" in files:
                for row in z["input_ids"]:
                    token_shas.add(_sha256_bytes(np.ascontiguousarray(row, dtype=np.uint32).tobytes()))
            if "doc_ids" in files:
                doc_ids.update(str(x).strip() for x in z["doc_ids"].tolist() if str(x).strip())
            if "doc_urls" in files:
                doc_urls.update(str(x).strip() for x in z["doc_urls"].tolist() if str(x).strip())
            if "doc_text_sha256s" in files:
                text_shas.update(str(x).strip().lower() for x in z["doc_text_sha256s"].tolist() if str(x).strip())
    return {"doc_ids": doc_ids, "doc_urls": doc_urls, "text_shas": text_shas, "token_shas": token_shas}


def build_suite1_fw_natural_repeat(
    *,
    fw_dir: Path,
    hqes_path: Path,
    tokenizer: Any,
    output_dir: Path,
    n_base: int = 1000,
    hist_fw_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    parquet_files = sorted(fw_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No FineWeb-Edu .parquet shards found under {fw_dir}")

    moment_rep = verify_design_a_moments(DESIGN_A_LOCKED, tol=1e-12)
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ()) | {EOS_TOKEN_ID}
    eligible_tokens = build_suite1_eligible_token_table(tokenizer)
    hist_fw = _load_historical_fw_dedup(hist_fw_paths)

    s1_bins = curate_hqes_bins(
        hqes_path,
        tokenizer,
        line_start=900_000,
        line_end=930_000,
        min_len=24,
        max_len=56,
        max_per_bin=128,
        shuffle_seed=20270621,
        render_fn=lambda s: s + "\n\n",
        boundary_check_pairs=[("", "Regional survey notes.")],
        forbidden_token_ids=special_ids,
    )

    seen_doc_ids = set(hist_fw["doc_ids"])
    seen_urls = set(hist_fw["doc_urls"])
    seen_text_shas = set(hist_fw["text_shas"])
    seen_tok_shas = set(hist_fw["token_shas"])
    base_docs: list[dict[str, Any]] = []

    for shard_idx, pq_path in enumerate(parquet_files):
        if len(base_docs) >= n_base:
            break
        pf = pq.ParquetFile(str(pq_path))
        col_names = set(pf.schema_arrow.names)
        read_cols = [c for c in ("text", "id", "url") if c in col_names]
        table = pf.read(columns=read_cols)
        n_rows = table.num_rows
        order = np.random.default_rng(20270611 + shard_idx).permutation(n_rows)
        texts_col = table["text"]
        ids_col = table["id"] if "id" in col_names else None
        urls_col = table["url"] if "url" in col_names else None

        for row_i_np in order:
            if len(base_docs) >= n_base:
                break
            row_i = int(row_i_np)
            raw_text = texts_col[row_i].as_py()
            if not isinstance(raw_text, str) or len(raw_text) < 400:
                continue
            doc_id = str(ids_col[row_i].as_py()) if ids_col is not None else f"{pq_path.name}:{row_i}"
            url = str(urls_col[row_i].as_py()) if urls_col is not None else ""
            if doc_id in seen_doc_ids or (url and url in seen_urls):
                continue
            stripped_sha = _sha256_bytes(raw_text.strip().encode("utf-8"))
            if stripped_sha in seen_text_shas:
                continue
            toks = tokenizer.encode(raw_text, add_special_tokens=False)
            if len(toks) >= 2048:
                tok2048_sha = _sha256_bytes(np.asarray(toks[:2048], dtype=np.uint32).tobytes())
                if tok2048_sha in seen_tok_shas:
                    continue
            else:
                tok2048_sha = ""
            found = find_earliest_valid_repeat_bigram(
                toks, tokenizer, eligible_tokens, c_doc=16, min_dist=48, max_dist=320, special_ids=special_ids
            )
            if found is None:
                continue
            slice_sha = _sha256_bytes(np.asarray(found["doc_slice_ids"], dtype=np.uint32).tobytes())
            if slice_sha in seen_tok_shas:
                continue
            base_docs.append(
                {
                    "ex_id": len(base_docs),
                    "doc_id": doc_id,
                    "url": url,
                    "stripped_text_sha256": stripped_sha,
                    "slice_sha256": slice_sha,
                    **found,
                }
            )
            seen_doc_ids.add(doc_id)
            if url:
                seen_urls.add(url)
            seen_text_shas.add(stripped_sha)
            if tok2048_sha:
                seen_tok_shas.add(tok2048_sha)
            seen_tok_shas.add(slice_sha)

    if len(base_docs) != n_base:
        raise RuntimeError(f"Collected only {len(base_docs)}/{n_base} base FineWeb-Edu documents.")

    ids_flat: list[int] = []
    offsets: list[int] = [0]
    residues: list[int] = []
    golds: list[int] = []
    ex_ids_out: list[int] = []
    source_positions: list[int] = []
    value_positions: list[int] = []
    scoring_positions: list[int] = []
    delta_kvs: list[int] = []
    used_lines: set[int] = set()

    for doc in base_docs:
        ex_id = int(doc["ex_id"])
        tok_a, tok_b = int(doc["A"]), int(doc["B"])
        doc_slice_ids: list[int] = doc["doc_slice_ids"]
        doc_slice_text: str = doc["doc_slice_text"]
        b_text: str = doc["b_text"]

        for r in range(8):
            draw_rng = random.Random(f"20270631:{ex_id}:{r}")
            l_pre = sample_design_a_length(draw_rng, DESIGN_A_LOCKED, r)
            cands = [c for c in s1_bins[l_pre] if tok_a not in c.token_ids]
            draw_rng.shuffle(cands)
            picked = None
            prompt_ids: list[int] = []
            for cand in cands:
                p_ids = list(cand.token_ids) + doc_slice_ids
                p_txt = cand.rendered_text + doc_slice_text
                if (
                    tokenizer.encode(p_txt, add_special_tokens=False) == p_ids
                    and tokenizer.encode(p_txt + b_text, add_special_tokens=False) == p_ids + [tok_b]
                ):
                    picked = cand
                    prompt_ids = p_ids
                    break
            if picked is None:
                raise RuntimeError(f"Suite 1: failed boundary-clean prefix for ex_id={ex_id}, r={r}")
            t_k = l_pre + 16
            t_v = t_k + 1
            t_x = len(prompt_ids) - 1
            if not (t_k % 8 == r and prompt_ids.count(tok_a) == 2 and check_rescsa_c0_native_mask(t_k, t_v, t_x)):
                raise AssertionError(f"Suite 1 invariant failure at ex_id={ex_id}, r={r}")
            used_lines.add(picked.line_index)
            ids_flat.extend(prompt_ids)
            offsets.append(len(ids_flat))
            residues.append(r)
            golds.append(tok_b)
            ex_ids_out.append(ex_id)
            source_positions.append(t_k)
            value_positions.append(t_v)
            scoring_positions.append(t_x)
            delta_kvs.append(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "xtask_fw_natural_repeat.npz"
    np.savez_compressed(
        npz_path,
        ids=np.asarray(ids_flat, dtype=np.uint32),
        offsets=np.asarray(offsets, dtype=np.int64),
        residues=np.asarray(residues, dtype=np.int16),
        golds=np.asarray(golds, dtype=np.uint32),
        ex_ids=np.asarray(ex_ids_out, dtype=np.int32),
        has_candidates=np.array(False, dtype=np.bool_),
        source_positions=np.asarray(source_positions, dtype=np.int64),
        value_positions=np.asarray(value_positions, dtype=np.int64),
        scoring_positions=np.asarray(scoring_positions, dtype=np.int64),
        delta_kv=np.asarray(delta_kvs, dtype=np.int16),
        used_filler_line_indices=np.asarray(sorted(used_lines), dtype=np.int64),
        schema_version=np.array(1, dtype=np.int64),
        template_id=np.array("xtask_fw_natural_repeat"),
    )
    lens = np.diff(np.asarray(offsets, dtype=np.int64))
    return {
        "suite": "xtask_fw_natural_repeat",
        "file": npz_path.name,
        "sha256": _sha256_file(npz_path),
        "n_prompts": len(residues),
        "seq_len_min": int(lens.min()),
        "seq_len_max": int(lens.max()),
        "seq_len_mean": float(lens.mean()),
        "design_a_theoretical_moments": moment_rep,
        "empirical_moments": compute_empirical_moments_by_phase(source_positions, residues),
    }


# ---------------------------------------------------------------------------
# 4. Suite 2 (`xtask_prose_narrative_recall`) & Suite 3 (`xtask_code_config_binding`)
# ---------------------------------------------------------------------------


def build_suite2_prose_narrative(
    *,
    hqes_path: Path,
    tokenizer: Any,
    output_dir: Path,
    n_base: int = 1000,
) -> dict[str, Any]:
    moment_rep = verify_design_a_moments(DESIGN_A_LOCKED, tol=1e-12)
    keys = [PoolEntry(*x) for x in SUITE2_KEYS]
    vals = [PoolEntry(*x) for x in SUITE2_VALUES]
    all_val_ids = [v.token_id for v in vals]
    forbid_ids = {e.token_id for e in keys} | {e.token_id for e in vals}

    intro = "Regional survey notes."
    intro_ids = tokenizer.encode(intro, add_special_tokens=False)
    pre_k = tokenizer.encode(" The", add_special_tokens=False)
    mid_kv = tokenizer.encode(" was known for", add_special_tokens=False)
    dot_ids = tokenizer.encode(".", add_special_tokens=False)
    q_pre = tokenizer.encode("In summary, the", add_special_tokens=False)

    bins = curate_hqes_bins(
        hqes_path,
        tokenizer,
        line_start=930_000,
        line_end=965_000,
        min_len=24,
        max_len=60,
        max_per_bin=96,
        shuffle_seed=20270632,
        render_fn=lambda s: s + "\n\n",
        boundary_check_pairs=[("", intro), (".\n\n", "In summary, the"), ("\n\n", "In summary, the")],
        forbidden_token_ids=forbid_ids,
    )

    ids_flat: list[int] = []
    offsets: list[int] = [0]
    residues: list[int] = []
    golds: list[int] = []
    ex_ids_out: list[int] = []
    candidates_out: list[list[int]] = []
    source_positions: list[int] = []
    value_positions: list[int] = []
    scoring_positions: list[int] = []
    delta_kvs: list[int] = []
    used_lines: set[int] = set()

    for ex_id in range(n_base):
        sem_rng = random.Random(f"20270622:{ex_id}")
        sel_k = sem_rng.sample(keys, 8)
        sel_v = sem_rng.sample(vals, 8)
        gold_k, gold_v = sel_k[3], sel_v[3]
        body_ids: list[int] = list(intro_ids)
        for j in range(8):
            tail = [DOT_NL2_TOKEN_ID] if j == 7 else dot_ids
            body_ids.extend([*pre_k, sel_k[j].token_id, *mid_kv, sel_v[j].token_id, *tail])
        query_ids = [*q_pre, gold_k.token_id, *mid_kv]

        for r in range(8):
            draw_rng = random.Random(f"20270642:{ex_id}:{r}")
            l_pre = sample_design_a_length(draw_rng, DESIGN_A_LOCKED, (r - 26) % 8)
            l_post = 304 - l_pre
            pre_f = draw_rng.choice(bins[l_pre])
            _, post_ids, post_lines, _ = compose_multi_sentence_filler(
                l_post, bins, min_chunk=24, max_chunk=60, rng=draw_rng, tokenizer=tokenizer,
                forbidden_line_indices={pre_f.line_index},
            )
            prompt_ids = [*pre_f.token_ids, *body_ids, *post_ids, *query_ids]
            t_k, t_v, t_x = l_pre + 26, l_pre + 30, len(prompt_ids) - 1
            if not (
                len(prompt_ids) == 372
                and t_k % 8 == r
                and prompt_ids[t_k] == gold_k.token_id
                and prompt_ids[t_v] == gold_v.token_id
                and check_rescsa_c0_native_mask(t_k, t_v, t_x)
            ):
                raise AssertionError(f"Suite 2 invariant failure at ex_id={ex_id}, r={r}")
            used_lines.add(pre_f.line_index)
            used_lines.update(post_lines)
            ids_flat.extend(prompt_ids)
            offsets.append(len(ids_flat))
            residues.append(r)
            golds.append(gold_v.token_id)
            ex_ids_out.append(ex_id)
            candidates_out.append(all_val_ids)
            source_positions.append(t_k)
            value_positions.append(t_v)
            scoring_positions.append(t_x)
            delta_kvs.append(4)

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "xtask_prose_narrative_recall.npz"
    np.savez_compressed(
        npz_path,
        ids=np.asarray(ids_flat, dtype=np.uint32),
        offsets=np.asarray(offsets, dtype=np.int64),
        residues=np.asarray(residues, dtype=np.int16),
        golds=np.asarray(golds, dtype=np.uint32),
        ex_ids=np.asarray(ex_ids_out, dtype=np.int32),
        has_candidates=np.array(True, dtype=np.bool_),
        candidates=np.asarray(candidates_out, dtype=np.uint32),
        source_positions=np.asarray(source_positions, dtype=np.int64),
        value_positions=np.asarray(value_positions, dtype=np.int64),
        scoring_positions=np.asarray(scoring_positions, dtype=np.int64),
        delta_kv=np.asarray(delta_kvs, dtype=np.int16),
        used_filler_line_indices=np.asarray(sorted(used_lines), dtype=np.int64),
        schema_version=np.array(1, dtype=np.int64),
        template_id=np.array("xtask_prose_narrative_recall"),
    )
    return {
        "suite": "xtask_prose_narrative_recall",
        "file": npz_path.name,
        "sha256": _sha256_file(npz_path),
        "n_prompts": len(residues),
        "seq_len_exact": 372,
        "design_a_theoretical_moments": moment_rep,
        "empirical_moments": compute_empirical_moments_by_phase(source_positions, residues),
    }


def build_suite3_code_config(
    *,
    hqes_path: Path,
    tokenizer: Any,
    output_dir: Path,
    n_base: int = 1000,
) -> dict[str, Any]:
    moment_rep = verify_design_a_moments(DESIGN_A_LOCKED, tol=1e-12)
    keys = [PoolEntry(*x) for x in SUITE3_KEYS]
    vals = [PoolEntry(*x) for x in SUITE3_VALUES]
    all_val_ids = [v.token_id for v in vals]
    forbid_ids = {e.token_id for e in keys} | {e.token_id for e in vals}

    header = "def verify_config():\n"
    header_ids = tokenizer.encode(header, add_special_tokens=False)
    ind3 = tokenizer.encode("   ", add_special_tokens=False)
    eq_q = tokenizer.encode(' = "', add_special_tokens=False)
    end_q = tokenizer.encode('"\n', add_special_tokens=False)
    q_pre = tokenizer.encode("    assert", add_special_tokens=False)
    q_mid = tokenizer.encode(' == "', add_special_tokens=False)

    pre_bins = curate_hqes_bins(
        hqes_path,
        tokenizer,
        line_start=965_000,
        line_end=982_500,
        min_len=24,
        max_len=56,
        max_per_bin=96,
        shuffle_seed=20270633,
        render_fn=lambda s: f"# {s}\n",
        boundary_check_pairs=[("", header)],
        forbidden_token_ids=forbid_ids,
    )
    post_bins = curate_hqes_bins(
        hqes_path,
        tokenizer,
        line_start=982_500,
        line_end=1_000_000,
        min_len=24,
        max_len=60,
        max_per_bin=96,
        shuffle_seed=20270634,
        render_fn=lambda s: f"    # {s}\n",
        boundary_check_pairs=[('"\n', "    assert "), ("\n", "    # next\n")],
        forbidden_token_ids=forbid_ids,
    )

    ids_flat: list[int] = []
    offsets: list[int] = [0]
    residues: list[int] = []
    golds: list[int] = []
    ex_ids_out: list[int] = []
    candidates_out: list[list[int]] = []
    source_positions: list[int] = []
    value_positions: list[int] = []
    scoring_positions: list[int] = []
    delta_kvs: list[int] = []
    used_lines: set[int] = set()

    for ex_id in range(n_base):
        sem_rng = random.Random(f"20270623:{ex_id}")
        sel_k = sem_rng.sample(keys, 8)
        sel_v = sem_rng.sample(vals, 8)
        gold_k, gold_v = sel_k[3], sel_v[3]
        body_ids: list[int] = list(header_ids)
        for j in range(8):
            body_ids.extend([*ind3, sel_k[j].token_id, *eq_q, sel_v[j].token_id, *end_q])
        query_ids = [*q_pre, gold_k.token_id, *q_mid]

        for r in range(8):
            draw_rng = random.Random(f"20270643:{ex_id}:{r}")
            l_pre = sample_design_a_length(draw_rng, DESIGN_A_LOCKED, (r - 23) % 8)
            l_post = 312 - l_pre
            pre_f = draw_rng.choice(pre_bins[l_pre])
            _, post_ids, post_lines, _ = compose_multi_sentence_filler(
                l_post, post_bins, min_chunk=24, max_chunk=60, rng=draw_rng, tokenizer=tokenizer,
                forbidden_line_indices={pre_f.line_index},
            )
            prompt_ids = [*pre_f.token_ids, *body_ids, *post_ids, *query_ids]
            t_k, t_v, t_x = l_pre + 23, l_pre + 26, len(prompt_ids) - 1
            if not (
                len(prompt_ids) == 369
                and t_k % 8 == r
                and prompt_ids[t_k] == gold_k.token_id
                and prompt_ids[t_v] == gold_v.token_id
                and check_rescsa_c0_native_mask(t_k, t_v, t_x)
            ):
                raise AssertionError(f"Suite 3 invariant failure at ex_id={ex_id}, r={r}")
            used_lines.add(pre_f.line_index)
            used_lines.update(post_lines)
            ids_flat.extend(prompt_ids)
            offsets.append(len(ids_flat))
            residues.append(r)
            golds.append(gold_v.token_id)
            ex_ids_out.append(ex_id)
            candidates_out.append(all_val_ids)
            source_positions.append(t_k)
            value_positions.append(t_v)
            scoring_positions.append(t_x)
            delta_kvs.append(3)

    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "xtask_code_config_binding.npz"
    np.savez_compressed(
        npz_path,
        ids=np.asarray(ids_flat, dtype=np.uint32),
        offsets=np.asarray(offsets, dtype=np.int64),
        residues=np.asarray(residues, dtype=np.int16),
        golds=np.asarray(golds, dtype=np.uint32),
        ex_ids=np.asarray(ex_ids_out, dtype=np.int32),
        has_candidates=np.array(True, dtype=np.bool_),
        candidates=np.asarray(candidates_out, dtype=np.uint32),
        source_positions=np.asarray(source_positions, dtype=np.int64),
        value_positions=np.asarray(value_positions, dtype=np.int64),
        scoring_positions=np.asarray(scoring_positions, dtype=np.int64),
        delta_kv=np.asarray(delta_kvs, dtype=np.int16),
        used_filler_line_indices=np.asarray(sorted(used_lines), dtype=np.int64),
        schema_version=np.array(1, dtype=np.int64),
        template_id=np.array("xtask_code_config_binding"),
    )
    return {
        "suite": "xtask_code_config_binding",
        "file": npz_path.name,
        "sha256": _sha256_file(npz_path),
        "n_prompts": len(residues),
        "seq_len_exact": 369,
        "design_a_theoretical_moments": moment_rep,
        "empirical_moments": compute_empirical_moments_by_phase(source_positions, residues),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the three out-of-family xtask_v1 suites (FW-Repeat, Prose Narrative, "
            "Code Config) with Design-A residue-balanced prefill lengths."
        )
    )
    parser.add_argument(
        "--fw-dir",
        type=Path,
        default=None,
        help="Directory containing FineWeb-Edu .parquet shard(s) (required for fw_natural_repeat).",
    )
    parser.add_argument(
        "--hqes-path",
        type=Path,
        default=None,
        help="Path to HQES train.txt or train.txt.gz (lines 900,000..1,000,000).",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Path to local Qwen3-0.6B tokenizer directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/xtask_v1"),
        help="Output directory for generated .npz suites and manifest JSON.",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=[
            "xtask_fw_natural_repeat",
            "xtask_prose_narrative_recall",
            "xtask_code_config_binding",
        ],
        choices=[
            "xtask_fw_natural_repeat",
            "xtask_prose_narrative_recall",
            "xtask_code_config_binding",
        ],
        help="Subset of xtask_v1 suites to build.",
    )
    parser.add_argument(
        "--historical-fw-npz",
        type=Path,
        nargs="*",
        default=[],
        help="Optional historical FineWeb-Edu NPZ files to deduplicate against.",
    )
    parser.add_argument(
        "--n-base",
        type=int,
        default=1000,
        help="Number of base examples per suite (x 8 phases; default: 1000).",
    )
    parser.add_argument(
        "--verify-design-a-only",
        action="store_true",
        help="Verify exact rational Design-A theoretical moments and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_design_a_only:
        print(json.dumps(verify_design_a_moments(DESIGN_A_LOCKED), indent=2))
        return 0

    if args.hqes_path is None or args.tokenizer_dir is None:
        raise SystemExit("Error: --hqes-path and --tokenizer-dir are required unless --verify-design-a-only is set.")
    if "xtask_fw_natural_repeat" in args.suites and args.fw_dir is None:
        raise SystemExit("Error: --fw-dir is required to build xtask_fw_natural_repeat.")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), use_fast=True, local_files_only=True)
    reports: dict[str, Any] = {}
    if "xtask_fw_natural_repeat" in args.suites:
        reports["xtask_fw_natural_repeat"] = build_suite1_fw_natural_repeat(
            fw_dir=args.fw_dir,
            hqes_path=args.hqes_path,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            n_base=args.n_base,
            hist_fw_paths=args.historical_fw_npz,
        )
    if "xtask_prose_narrative_recall" in args.suites:
        reports["xtask_prose_narrative_recall"] = build_suite2_prose_narrative(
            hqes_path=args.hqes_path,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            n_base=args.n_base,
        )
    if "xtask_code_config_binding" in args.suites:
        reports["xtask_code_config_binding"] = build_suite3_code_config(
            hqes_path=args.hqes_path,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            n_base=args.n_base,
        )

    manifest = {
        "schema_version": "xtask_v1_manifest_v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "zero_model_accuracy_or_ppl_filtering": True,
        "suites": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "xtask_v1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
