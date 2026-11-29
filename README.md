# Mitigating Periodic Retrieval Weak Spots in Chunked KV Compression via Zero-Gradient Weight Editing

**Xuyao Zhang**<sup>1</sup> · [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--9421--6199-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-9421-6199)  
<sup>1</sup>Gaoping No. 4 Middle School · `xuyao.zhang@outlook.com`

[![Preprint (2026) PDF](https://img.shields.io/badge/Preprint%20(2026)-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](docs/Preprint_Named_Final.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1F6FEB?logo=githubpages&logoColor=white)](https://xuyao-zhang.github.io/periodic-weak-spots-wsp/)
[![Hugging Face Patches](https://img.shields.io/badge/HuggingFace-Safetensors%20Patches-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/BeichenSi/periodic-weak-spots-wsp)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-DOI-0077B5?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.24652968)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F.svg)](LICENSE)

---

## TL;DR

This preprint studies how to mitigate the periodic retrieval weak spots (phase sensitivity) that Zhu et al. ([arXiv:2609.36322](https://arxiv.org/abs/2609.36322)) reported in chunked KV-cache compression (including DeepSeek-V4 and Qwen3-0.6B). On a 552.47M-parameter ResCSA C0 checkpoint (1.75B tokens, seed 42), a checkpoint-specific 9-tensor zero-gradient weight edit lifts worst-phase retrieval accuracy by +6.07 to +20.00 percentage points across five held-out list suites and improves natural-text repeat recall by +1.51 pp (+4.20 pp at boundary phase 7; +1.78 pp over matched-corpus SFT) with 0/45 downstream alerts. Transfer to DeepSeek-V4 remains untested.

中文简介：针对字节 Seed 团队在 DeepSeek-V4 与 Qwen3-0.6B 分块 KV 缓存压缩中指出的周期性检索弱点（相位敏感性，[arXiv:2609.36322](https://arxiv.org/abs/2609.36322)），本文在 552.47M 参数 ResCSA C0 模型上验证了零梯度 9-tensor 权重编辑可显著提升最差相位检索准确率并迁移至自然文本召回（向 DeepSeek-V4 的跨模型迁移仍待后续验证）。

On `552.47M`-parameter `ResCSA C0` (`W=8, S=8, T=16`, pretrained for `1.75B` tokens, seed `42`), clean retrieval accuracy collapses to **`3.00%`** at chunk-boundary phase `7` despite **`95.0%–100.0%`** target-slot linear probe readability (`97.1%–100.0%` pre-norm), while a fixed automated edit (`C13`) passes `10/10` gates on two dev-seen checkpoints yet fails `5/10` (`0/5` retrieval) on this unseen checkpoint. Diagnosing this checkpoint yields a static 9-tensor closed-form edit—RoPE-band key rescaling, rank-2 `L17` common-mode attenuation (`I - 0.60 U_2 U_2^T`, retaining `40%` amplitude / `16%` squared norm), and ridge-filtered `W_O` balancing—instantiated strictly from unlabeled FineWeb-Edu covariances (`fwCalOnly`, primary; `withProt` side-by-side) in **`24.01 s`** GPU (`34.76 s` cold E2E, `1.53 GiB` peak allocated VRAM, inheriting `1.51 h` / `88` DEV configs of prior FIT/DEV discovery cost). On post-freeze benchmarks, `fwCalOnly` lifts worst-phase accuracy on all `5/5` list suites (`+6.07` to `+20.00 pp`, narrowing full-phase range on `3/5` and widening on `2/5`), improves natural-text `FW-Repeat` (`94–389` tokens, mean `180.7`) to **`84.00%`** vs. Clean `82.49%` (`+1.51 pp [+1.11, +1.91]`, `Ph7 +4.20 pp`, narrowing `56.5%` / `70.0%` of the Clean–FullAttn gap, and leading post-hoc matched-corpus 9-tensor SFT at `82.23%` by **`+1.78 pp [+1.36, +2.21]`**), strengthens counterfactual prior-evidence dependence (`DiD_acc = +2.05 pp [+1.55, +2.56]`, `Ph7 +4.50 pp`), and triggers **`0/45`** downstream alerts at **`+0.74%`** FineWeb-Edu PPL.

![Hero Overview](assets/fig1_hero_main.png)

> **Terminology & Scope Note:** Throughout this repository, *"zero-gradient"* refers strictly to **executing** the locked discrete 9-tensor edit without backpropagation, gradients, or optimizer states; prior mechanistic diagnosis and structural discovery used labeled FIT/DEV retrieval feedback (`1.51 h` GPU, `88` DEV configs). Similarly, `1.75B` and `3.5B` denote **pretraining token budgets** (`552.47M` unique parameters for `ResCSA C0`; `544.67M` for `FullAttn`), not parameter counts.

---

## Core Results

All numbers below match Tables 1–3 and Appendix Tables D, F, and G of the [Preprint (2026) PDF](docs/Preprint_Named_Final.pdf) verbatim. Pointwise 95% paired cluster-bootstrap CIs (`B = 2,000`) quantify test-sample uncertainty for fixed weights, prescription, and protocol.

### Table 1: General `C13` Confirmatory Transfer (Panel A) and Post-Freeze `holdout_v3` (Panel B)

#### Panel A — One-Shot `C13` Confirmatory Evaluation Across Three `ResCSA C0` Checkpoints ($\Delta$ pp vs. Matched C0 Clean)

| Checkpoint (`ResCSA C0`, `552.47M` params) | Exposure | Gates | Prefix $\Delta$Mean | Prefix $\Delta$Ph7 | ProtMin | OOD-L650 $\Delta$ | FW $\Delta$PPL |
|---|---|---|---:|---:|---:|---:|---:|
| `3.5B` tokens, seed `42` | Dev-seen | 10/10 (PASS) | +14.53 | +24.60 | +0.63 | +8.99 | +0.34% |
| `1.75B` tokens, seed `43` | Dev-seen | 10/10 (PASS) | +10.27 | +24.97 | -1.03 | +8.24 | +0.39% |
| `1.75B` tokens, seed `42` | Strictly unseen | **5/10 (FAIL)** | **-3.75** | +0.40 | **-7.47** | **-2.66** | +0.19% |

#### Panel B — Post-Freeze `holdout_v3` Full-Vocab Accuracy (%, $\Delta$ pp vs. C0 Clean) on `1.75B tokens, seed 42`

| Model (`1.75B` tokens, seed `42`) | Prefix | InSeq | Local-Long | OOD-L300 | OOD-L650 | Prefix Ph7 | Prefix Range |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 Clean | 37.12 | 15.43 | 38.65 | 47.66 | 47.76 | 3.00 | 50.97 |
| PhaseWSP v1.1.1 (`C13`) | 33.88 (-3.24) | 15.15 (-0.28) | 33.75 (-4.90) | 44.50 (-3.16) | 44.24 (-3.53) | 4.00 | 43.40 |
| **Bespoke WSP (`fwCalOnly`, primary)** | **47.79 (+10.67)** | **21.85 (+6.43)** | **51.64 (+12.99)** | **56.03 (+8.36)** | **57.65 (+9.89)** | **20.43** | **38.50** |
| Bespoke WSP (`withProt`, 26/26 pass\*) | 48.68 (+11.55) | 22.39 (+6.97) | 52.61 (+13.96) | 55.86 (+8.20) | 57.15 (+9.39) | 21.10 | 39.03 |
| FullAttn (Independent Ref., `544.67M`) | 64.26 | 23.54 | 57.90 | 58.44 | 56.25 | 64.40 | 2.33 |

- **Worst-phase vs. suite-mean & range honesty:** Across all five `holdout_v3` suites, `fwCalOnly` lifts worst-phase accuracy by **`+6.07` to `+20.00 pp`** (`withProt`: `+6.23` to `+20.50 pp`) and suite-mean accuracy by `+6.43` to `+12.99 pp` (`withProt`: `+6.97` to `+13.96 pp`). Both narrow full-phase range on `3/5` suites (`Prefix`, `Local-Long`, `OOD-L300`) but **widen** range on `2/5` (`InSeq`: `23.47 -> 33.27/34.17 pp`; `OOD-L650`: `57.10 -> 61.30/61.70 pp`).
- **List-supervised gradient baselines on `holdout_v3`:** All four NIAH+NL LoRAs achieve higher list mean accuracy (`91.53%–100.00%`) and a smaller best-to-worst phase gap than `fwCalOnly` on `5/5` suites (`0.00–28.80 pp`; `lora_r8_read` `0.00–21.00 pp`, mean `92.31%–100.00%`). `sft_bespoke_9tensor` (`78.76%–99.71%` mean) has a smaller gap on `3/5`, ties `OOD-L300` (`51.50 pp`), and slightly exceeds `fwCalOnly` on `OOD-L650` (`61.90` vs. `61.30 pp`).
- **Display variant disclosure:** Selecting `fwCalOnly` (zero NIAH covariances) as the primary display variant was a paper-writing decision (not pre-registered); `withProt` retains its original frozen identity (`26/26` Phase 4 acceptance criteria\*) side-by-side everywhere.

---

### Table 2: In-Family `holdout_v3`, Out-of-Family `xtask_v1`, and `fw_holdout_v3` Perplexity (`1.75B tokens, seed 42`)

| Model (`1.75B` tokens, seed `42`) | Regime | Prefix | OOD-L300 | OOD-L650 | FW-Repeat | Ph7 | Gold NLL | Prose | Code | FW Full $\Delta$PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 Clean | Base | 37.12 | 47.66 | 47.76 | 82.49 | 79.60 | 0.8356 | 7.06 | 1.38 | 15.72 (base) |
| **Bespoke WSP (`fwCalOnly`, primary)** | 0-grad / FW-cal | **47.79 (+10.67)** | **56.03 (+8.36)** | **57.65 (+9.89)** | **84.00 (+1.51)** | **83.80** | **0.7582 (-0.0774)** | **10.06 (+3.00)** | **3.16 (+1.79)** | **+0.74%** |
| Bespoke WSP (`withProt`, side-by-side) | 0-grad / +Prot | 48.68 (+11.55) | 55.86 (+8.20) | 57.15 (+9.39) | 84.00 (+1.51) | 83.80 | 0.7586 (-0.0770) | 9.88 (+2.81) | 3.21 (+1.84) | +0.74% |
| PhaseWSP v1.1.1 (`C13`) | 0-grad / Gen. | 33.88 (-3.24) | 44.50 (-3.16) | 44.24 (-3.53) | 82.59 (+0.10) | 80.50 | 0.8276 (-0.0080) | 7.46 (+0.40) | 1.40 (+0.02) | +0.14% |
| LoRA `r8-read` (Best LoRA) | Grad / NIAH+NL | 100.00 (+62.88) | 94.09 (+46.43) | 92.31 (+44.55) | 82.61 (+0.13) | 80.20 | 0.8231 (-0.0124) | 7.91 (+0.85) | 3.60 (+2.23) | +0.16% |
| LoRA `r16-read` | Grad / NIAH+NL | 99.99 (+62.87) | 93.66 (+46.00) | 92.09 (+44.33) | 82.67 (+0.19) | 79.80 | 0.8241 (-0.0115) | 7.96 (+0.90) | 3.94 (+2.56) | +0.17% |
| LoRA `r8-attn` | Grad / NIAH+NL | 100.00 (+62.88) | 94.23 (+46.56) | 93.18 (+45.41) | 82.63 (+0.14) | 79.80 | 0.8217 (-0.0138) | 8.50 (+1.44) | 5.09 (+3.71) | +0.17% |
| LoRA `r16-attn` | Grad / NIAH+NL | 99.99 (+62.87) | 93.36 (+45.70) | 91.53 (+43.76) | 82.68 (+0.19) | 80.20 | 0.8180 (-0.0175) | 7.94 (+0.88) | 3.64 (+2.26) | +0.19% |
| SFT-9 bespoke tensors | Grad / NIAH+NL | 99.71 (+62.59) | 82.82 (+35.16) | 78.76 (+31.00) | 82.66 (+0.18) | 80.00 | 0.8220 (-0.0136) | 8.41 (+1.35) | 2.46 (+1.09) | +0.05% |
| SFT-9 random tensors (`seed=20270601`) | Grad / NIAH+NL | 100.00 (+62.88) | 89.11 (+41.45) | 86.93 (+39.16) | 82.61 (+0.13) | 79.70 | 0.8258 (-0.0097) | 7.91 (+0.85) | 2.46 (+1.09) | +0.05% |
| SFT-9 same9 FW-cal CE (post-hoc)$^\dagger$ | Grad / FW-cal | --- | --- | --- | 82.23 (-0.26) | 79.10 | 0.8400 (+0.0045) | --- | --- | -0.01% |
| FullAttn (Independent Ref.) | No KV comp. | 64.26 | 58.44 | 56.25 | 85.16 | 85.60 | 0.7020 | 3.39 | 14.24 | 15.58 (ref) |

$^\dagger$`sft_same9_fwcal_ce` is a **post-hoc matched-corpus control** (`fw_dev`-selected `lr=1e-4`, epoch 1, 32 steps, AdamW `beta=(0.9, 0.999)`), matching base checkpoint, exact 9 tensor names, and 128 `fw_cal` document source (`fwCalOnly` uses 128 docs in Pass 1 and 64 docs in Pass 2; `---` indicates suites not evaluated for this control). `fwCalOnly` leads `sft_same9_fwcal_ce` on `FW-Repeat` by **`+1.78 pp [+1.36, +2.21]`** (`Ph7 +4.70 pp [+3.40, +6.00]`, `-0.0818` gold NLL), while incurring `+0.74%` token-weighted FineWeb-Edu Full PPL (Suffix `+0.74%` / `+0.75%`, retaining `99.18%`/`99.71%` remote-context gain on `local_t16`/`ctx512` for `fwCalOnly` and `99.14%`/`99.63%` for `withProt`).

---

### Table 3: Task C Counterfactual Prior-Evidence Sensitivity (`xtask_fw_natural_repeat_cf`, `N=8,000`, `1,000` Clusters)

Replacing the prior repeated bigram `(A, B)` with a four-way-distinct donor bigram `(A', B')` (`8,000/8,000` BPE round-trip checks) measures prior-evidence dependence $\mathrm{PE}_{\text{acc}} = \mathrm{Acc}_{\text{intact}} - \mathrm{Acc}_{\text{CF}}$ and synchronized $\mathrm{DiD}(M, \text{Clean}) = \mathrm{PE}(M) - \mathrm{PE}(\text{Clean})$:

| Model (`1.75B` tokens, seed `42`) | Intact / CF (%) | $\mathrm{PE}_{\text{acc}}$ (pp) | $\mathrm{DiD}_{\text{acc}}$ vs. Clean | Ph7 $\mathrm{DiD}_{\text{acc}}$ | $\mathrm{DiD}_{\text{NLL}}$ |
|---|---:|---:|---:|---:|---:|
| C0 Clean | 82.49 / 54.31 | 28.18 | 0.00 | 0.00 | 0.000 |
| **fwCalOnly (primary)** | 84.00 / 53.78 | **30.22** | **+2.05 [+1.55, +2.56]** | **+4.50 [+3.00, +6.00]** | **+0.103 [+0.091, +0.115]** |
| withProt (side-by-side) | 84.00 / 53.86 | 30.14 | +1.96 | +4.60 | +0.102 |
| LoRA `r8-read` | 82.61 / 54.28 | 28.34 | +0.16 | +0.60 | +0.016 |
| SFT-9 bespoke | 82.66 / 54.28 | 28.39 | +0.21 | +0.40 | +0.015 |
| FullAttn (Ref.)$^\ddagger$ | 85.16 / 54.45 | 30.71 | +2.54 | +6.10 | +0.106 |

$^\ddagger$Wide `DiD_acc` CIs against `FullAttn` (`fwCalOnly`: `-0.49 [-2.34, +1.41]`; `withProt`: `-0.57 [-2.43, +1.29]`) preclude claiming equivalence to `FullAttn`. Bigram substitution also introduces donor tokens and does not isolate single-layer compressed KV branches from other pathways.

### Public Downstream Capability Shifts and Pre-Registered Degradation Alerts (Task B) & Compute Parity

- **Downstream Safety (Task B):** Across 5 zero-shot public benchmarks (`LAMBADA-OpenAI`, `HellaSwag`, `PIQA`, `ARC-Easy`, `SciQ`) and 5 modified models (`45` pre-registered checks: `25 acc + 20 acc_norm`; alert rule $\Delta < -1.5\text{ pp}$, $\text{CI}_{\text{hi}} < 0$, two-sided McNemar $p < 0.05$), **`0/45` alerts** and **`0` statistically significant drops** occur (Holm-25 minimum adjusted `p = 0.4970`; exploratory shifts do not survive Holm-25).
- **Compute Accounting (Single RTX 5080):** Locked `fwCalOnly` rebuilds in **`24.01 s`** GPU (**`34.76 s`** cold E2E excl. probe; **`1.53 GiB`** peak `max_memory_allocated()`), **paired with** its inherited **`1.51 h`** (`88` DEV configs) FIT/DEV discovery cost (excl. unpriced cloud AI usage), compared against `1.56 h` for all four LoRA grids (`4.69 GiB` alloc. for `lora_r8_read`) and `148.8 s` for the 6-checkpoint `sft_same9_fwcal_ce` grid (`4.49 GiB` alloc. / `4.81 GiB` res.). Every static edit and merged LoRA/SFT runs with **`0` forward/backward hooks** (architectural and theoretical forward FLOPs parity; latency is not benchmarked).

---

## Quick Reproduction (3 Steps)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
# Install upstream ResCSA architecture implementation (MIT License, ShengenWu/phase-sensitive-kv):
git clone https://github.com/ShengenWu/phase-sensitive-kv.git third_party/phase-sensitive-kv
# Either pip install -e third_party/phase-sensitive-kv or pass --rescsa-repo third_party/phase-sensitive-kv
```

### Step 2: Download & SHA-256-Verify Upstream Base Assets

This repository does **not** redistribute multi-GB third-party weights or raw corpora. Fetch `wsedoc/phase-sensitive-kv` (`c0-1p75b/seed-42.pt`) and the pinned `Qwen/Qwen3-0.6B` tokenizer files (never official Qwen3 weights) with automatic SHA-256 verification:

```bash
python scripts/download_upstream_assets.py --output-dir models
# Verifies c0-1p75b/seed-42.pt SHA-256 == a1b6c19884e8ccd3570bff48b748a85920aed00083470dc591b51f8e0153b543
```

### Step 3A: Apply & Bit-Exact-Verify Released `.safetensors` Patch (Fast Path)

Download the lightweight `~25 MB` `.safetensors` patches from `https://huggingface.co/BeichenSi/periodic-weak-spots-wsp` into `patches/`, then verify the base checkpoint file SHA-256 **before** deserializing along with bit-exact `patched_state_dict_sha256`, `56/56` QK-norm preservation (`0.0` diff), and `0` hooks via `src/wsp/apply_patch.py`:

```bash
python src/wsp/apply_patch.py \
  --base-ckpt models/phase-sensitive-kv/c0-1p75b/seed-42.pt \
  --patch-path patches/c0_bespoke_fwCalOnly_9tensor.safetensors \
  --expected-sha256 9522d30b531e45cf865e72fa72f4aaa9fb525f33c3b1f7cd899386f1e5bec34e \
  --check-base-file-sha256 \
  --verify-only
```

Or in Python (verifying the base `.pt` SHA-256 before deserializing):

```python
from src.wsp.apply_patch import apply_safetensors_patch, load_base_checkpoint, sha256_file

base_ckpt = "models/phase-sensitive-kv/c0-1p75b/seed-42.pt"
assert sha256_file(base_ckpt) == "a1b6c19884e8ccd3570bff48b748a85920aed00083470dc591b51f8e0153b543"
base_sd, _, _ = load_base_checkpoint(base_ckpt)
patched_sd, report = apply_safetensors_patch(
    base_sd,
    "patches/c0_bespoke_fwCalOnly_9tensor.safetensors",
    expected_sha256="9522d30b531e45cf865e72fa72f4aaa9fb525f33c3b1f7cd899386f1e5bec34e",
)
assert report["ok"] and report["total_hooks"] == 0 and report["qk_norm_max_abs_diff"] == 0.0
```

### Step 3B: Rebuild the 9-Tensor Patch From Scratch (`24.01 s` GPU / `34.76 s` Cold E2E)

```bash
# 1. Build the 128-doc L=2048 FineWeb-Edu calibration split (requires Step 2 tokenizer):
python scripts/build_fw_cal_npz.py \
  --tokenizer-dir models/qwen3-0.6b-tokenizer \
  --output-npz data/fw_cal_L2048.npz

# 2. Verify zero backpropagation / autograd / optimizer imports via built-in AST audit:
python src/wsp/build_fwcal_patch.py --self-check-ast

# 3. Rebuild c0_bespoke_fwCalOnly_9tensor.safetensors from FineWeb-Edu calibration docs:
python src/wsp/build_fwcal_patch.py \
  --base-ckpt models/phase-sensitive-kv/c0-1p75b/seed-42.pt \
  --fw-cal-npz data/fw_cal_L2048.npz \
  --rescsa-repo third_party/phase-sensitive-kv \
  --output-safetensors rebuilt_patches/c0_bespoke_fwCalOnly_9tensor.safetensors
```

> **Calibration Rebuild & SHA-256 Note:** `scripts/build_fw_cal_npz.py` pins `HuggingFaceFW/fineweb-edu` (`sample-10BT`, shard `sample/10BT/013_00000.parquet`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`), the `Qwen/Qwen3-0.6B` tokenizer (`9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439`), the `12,000,000`-token held-out `rescsa` validation prefix, and seed `20261110`, and compares the rebuilt `.npz` against our recorded original `fw_cal_L2048.npz` SHA-256 (`f84626244941108b7708f1eb07cd44e0645fce43e421103399fcef11d48164c3`). Due to potential upstream Hugging Face dataset streaming shard order, revision/library differences, or `.npz` compression metadata, an external rebuild may exhibit minor document-order or archive-level differences compared against our recorded original `fw_cal_L2048.npz` SHA-256; users seeking the bit-exact paper patches (`patched_state_dict_sha256 = 9522d30b531e45cf...`) can directly use the `.safetensors` files published on Hugging Face (Step 3A).

#### Verified Patch Checksums (Full Ledger in [`manifests/verified_checksums.json`](manifests/verified_checksums.json))

| Artifact (`patches/*.safetensors`) | Modified / Total Tensors | File SHA-256 (16-hex) | `patched_state_dict_sha256` (16-hex) |
|---|---:|---|---|
| `c0_bespoke_fwCalOnly_9tensor.safetensors` (primary) | 9 / 479 | `55aa835a9d299ead` | `9522d30b531e45cf` |
| `c0_bespoke_withProt_9tensor.safetensors` (side-by-side) | 9 / 479 | `8825c72673f424fc` | `d0279d1aaef67114` |
| `c0_c13_4tensor.safetensors` (general failure case) | 4 / 479 | `75a41740d3cb03b4` | `46fa5abc750bed80` |
| `sft_same9_fwcal_ce_9tensor.safetensors` (post-hoc control) | 9 / 479 | `94a7c81c175dd6ef` | `25bf85df7bf46e7a` |

---

## Repository Structure

```text
periodic-weak-spots-wsp/
├── README.md                              # Project overview, tables, reproduction guide
├── LICENSE                                # MIT License (Copyright 2026 Xuyao Zhang)
├── THIRD_PARTY_NOTICES.md                 # Full attribution & license notices for 6 upstream assets
├── requirements.txt                       # Python dependencies
├── .gitignore
├── assets/                                # High-resolution PNG figures (Figures 1-4)
│   ├── fig1_hero_main.png
│   ├── fig2_mechanistic.png
│   ├── fig3_xtask_ppl.png
│   └── fig4_multi_ckpt_taskbc.png
├── docs/                                  # Static GitHub Pages site + Preprint PDF
│   ├── index.html
│   ├── Preprint_Named_Final.pdf
│   ├── robots.txt
│   ├── sitemap.xml
│   └── assets/
├── manifests/
│   └── verified_checksums.json            # Full SHA-256 & QK-norm/hook verification manifest
├── scripts/
│   ├── build_fw_cal_npz.py                # FineWeb-Edu (sample-10BT) calibration split builder + SHA-256 check
│   └── download_upstream_assets.py        # Upstream checkpoint & tokenizer fetcher + SHA-256 verifier
└── src/
    ├── wsp/
    │   ├── __init__.py
    │   ├── apply_patch.py                 # Standalone .safetensors patch applier & bit-exact verifier
    │   └── build_fwcal_patch.py           # Zero-gradient 9-tensor closed-form builder + AST auditor
    ├── eval/
    │   ├── __init__.py
    │   ├── build_xtask_v1.py              # Design-A out-of-family xtask_v1 dataset builder
    │   ├── build_cf_dataset.py            # Task C deterministic counterfactual bigram-splice builder
    │   ├── eval_retrieval_and_cf.py       # Zero-hook retrieval/CF & NL PPL (full/ctx512/local_t16) runner
    │   ├── eval_task_b_lm_eval.py         # Zero-hook 5-benchmark Task B runner + item_order_sha256
    │   └── bootstrap_stats.py             # Paired cluster bootstrap (B=2000), Holm-Bonferroni, Task C DiD
    └── baselines/
        ├── __init__.py
        ├── run_fwcal_matched_sft.py       # Post-hoc matched-corpus 9-tensor CE SFT control
        └── train_list_baselines.py        # List-supervised LoRA & 9-tensor SFT baseline trainer
```

---

## Honest Scope Boundaries & Limitations

Six explicit boundaries scope the findings in this project:

1. **Single-checkpoint bespoke scope:** `fwCalOnly` and `withProt` were discovered and evaluated solely on `ResCSA C0` (`1.75B tokens, seed 42`). General `C13` failed `5/10` confirmatory gates on this unseen checkpoint, Task A couples operator, seed, and pretraining token budget, and automated cross-scale generalization remains open.
2. **Residual periodicity & list-task trade-offs:** Worst-phase accuracy improves `5/5` on `holdout_v3`, yet periodicity persists and full-phase range widens on `InSeq` and `OOD-L650`. List-supervised LoRA/SFT achieve higher list mean accuracy, and LoRA yields smaller phase gaps on `5/5` suites.
3. **Perplexity & total cost transparency:** `fwCalOnly` incurs `+0.74%` FineWeb-Edu Full PPL (vs. `-0.01%` for `sft_same9_fwcal_ce`), and its `24.01 s` / `34.76 s` locked rebuild inherits `1.51 h` (`88` DEV configs) of prior GPU discovery plus unpriced cloud AI usage. Merged LoRA/SFT also run with `0` hooks; we report architectural and theoretical forward FLOPs parity without measured latency benchmarks.
4. **Statistical inference bounds:** Pointwise 95% cluster-bootstrap CIs quantify only test-sample uncertainty for fixed weights, prescription, and protocol—not seed, cross-checkpoint, or discovery variance (`sft_random_9tensor` is a single draw, `seed=20270601`). Multiplicity correction (Holm-Bonferroni) is tracked for Task B.
5. **Natural-text evaluation scope:** `xtask_fw_natural_repeat` evaluates filtered FineWeb-Edu passages of `94–389` tokens (mean `180.7`), not 10k-token or unconstrained text; escaping the `T=16` local window does not exclude multi-layer local propagation across `28` layers, and overlap with base pretraining data is unverified on disk.
6. **Causal & probing bounds:** `xtask_v1` shifts distance, length, and answer space jointly relative to `holdout_v3`; target-slot linear probes do not establish unknown-address binding; counterfactual bigram substitution tests one replacement intervention without isolating single-layer compressed KV pathways or establishing equivalence to `FullAttn`.

---

## AI Assistance Disclosure

Multi-role AI coding and reasoning agents were used extensively throughout this research project, including in experimental design iteration, mechanistic diagnosis, mathematical formulation, implementation of calibration and evaluation scripts, data analysis, figure generation, independently implemented computational verification (AI-agent audits of frozen manifests, zero-hook integrity, and recomputed statistics—not third-party human audits), and manuscript drafting and editing. In addition, the human author used interactive large language models (including the Gemini and GPT families) to assist with research ideation, experimental design discussion, mechanistic analysis, and pre-release review and verification, without fabricating unlogged sub-version identifiers. Every quantitative claim, table, and equation is directly grounded in executed code and saved on-disk experimental artifacts, and the human author has directly reviewed the core scientific claims, numerical summaries, figures, limitations, and scope of AI assistance, taking full academic and ethical responsibility for the work.

---

## Citation

```bibtex
@article{zhang2026mitigating,
  title   = {Mitigating Periodic Retrieval Weak Spots in Chunked {KV} Compression via Zero-Gradient Weight Editing},
  author  = {Zhang, Xuyao},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/xuyao-zhang/periodic-weak-spots-wsp},
  note    = {DOI: https://doi.org/10.5281/zenodo.24652968}
}
```

## Acknowledgments & Third-Party Notices

We gratefully acknowledge the open-source authors of `Periodic-Weak-Spots` (Zhu et al., 2026), `phase-sensitive-kv` (Wu, 2026), `Qwen3` (Yang et al., 2025), `FineWeb-Edu` (Penedo et al., 2024), `High-Quality English Sentences` (`agentlans`, 2024), and `lm-evaluation-harness` (Gao et al., 2024). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete license texts, attributions, and redistribution boundaries.
