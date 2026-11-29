# Third-Party Notices and Attribution

This repository contains original zero-gradient weight-editing scripts, evaluation harnesses, statistical bootstrap tools, and verification manifests released under the MIT License (`LICENSE`). It **does not** redistribute multi-gigabyte third-party pretrained model weights or raw third-party corpora. All upstream assets are fetched directly from their canonical sources via user-executed scripts.

We gratefully acknowledge the six upstream open-source assets and benchmark ecosystems used in this study:

## 1. Qwen3-0.6B Architecture and Tokenizer
- **Upstream Source:** `Qwen/Qwen3-0.6B` (pinned revision `9d4bfd9a94aa5f2ab18d77fa457c306da0b8e439`)
- **License:** Apache License 2.0 (Apache-2.0)
- **Citation:** Yang et al. (2025), *Qwen3 Technical Report*, `arXiv:2505.09388`.
- **Attribution & Scope Notice:** Only the Qwen3-0.6B Transformer architecture specification and tokenizer were used by the upstream `phase-sensitive-kv` codebase to pretrain `ResCSA` and `FullAttn` checkpoints from scratch. This study **never** evaluates Alibaba's official pretrained Qwen3-0.6B weights.

## 2. `phase-sensitive-kv` Codebase and Pretrained Checkpoints
- **Upstream Source:** Code at `https://github.com/ShengenWu/phase-sensitive-kv`; pretrained checkpoints at `https://huggingface.co/wsedoc/phase-sensitive-kv`
- **License:** MIT License (`Copyright (c) 2026 ShengenWu`) — full verbatim license text included at [`./licenses/LICENSE_phase-sensitive-kv.txt`](./licenses/LICENSE_phase-sensitive-kv.txt)
- **Citation:** Shengen Wu (2026), *phase-sensitive-kv: Independent From-Scratch Reproduction of Periodic Weak Spots in Chunked KV-Cache Compression*.
- **Attribution & Redistribution Notice:** All `ResCSA C0` (`552,468,928` unique parameters) and `FullAttn` (`544,669,696` unique parameters) checkpoints used in this work originate from `wsedoc/phase-sensitive-kv`. This repository distributes only lightweight static weight-editing scripts, verification manifests, and SHA-256 pointers rather than redistributing upstream checkpoint binaries.

## 3. `Periodic-Weak-Spots` Reference Code and Design-A Protocol
- **Upstream Source:** `https://github.com/UltimateJupiter/Periodic-Weak-Spots`
- **License:** MIT License (`Copyright (c) 2026 Xingyu Zhu et al.`)
- **Citation:** Xingyu Zhu, Pu Yi, Ziheng Cheng, Ang Lv, Jing Liu, Lexing Ying, Yiyuan Ma, and Xin Dong (2026), *Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression*, `arXiv:2609.36322`.
- **Attribution Notice:** Our study builds directly on the periodic weak spots phenomenon and adopts the exact integer-arithmetic Design-A residue-balanced prefill-length protocol from `Periodic-Weak-Spots`.

## 4. FineWeb-Edu (`sample-10BT` / Common Crawl Shards)
- **Upstream Source:** `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (pinned revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`)
- **License:** Open Data Commons Attribution License v1.0 (ODC-BY 1.0)
- **Citation:** Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf (2024), *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*, NeurIPS 2024 Datasets and Benchmarks Track (`arXiv:2406.17557`).
- **Attribution & Redistribution Notice:** FineWeb-Edu documents were used for unlabeled calibration (`fw_cal`), development (`fw_dev`), perplexity holdout (`fw_holdout_v3`), and out-of-family natural-text bigram extraction (`xtask_fw_natural_repeat`). Raw corpus shards are not redistributed here; only deterministic construction and filtering scripts are provided.

## 5. High-Quality English Sentences (HQES)
- **Upstream Source:** `https://huggingface.co/datasets/agentlans/high-quality-english-sentences` (pinned revision `5dfcb23`, `train` split, `text` field)
- **License:** Open Data Commons Attribution License v1.0 (ODC-BY 1.0)
- **Citation:** `agentlans` (2024), *High-Quality English Sentences*, Hugging Face Dataset.
- **Attribution & Redistribution Notice:** Disjoint line ranges of HQES sentences were used as natural-language filler text for residue-balanced synthetic and cross-task suites. Raw dataset text is not redistributed here; only deterministic construction scripts and line-range specifications are provided.

## 6. Downstream Evaluation Benchmarks and `lm-evaluation-harness`
- **Harness Source:** `EleutherAI/lm-evaluation-harness` v0.4.3 (`doi:10.5281/zenodo.12608602`), **MIT License**.
  - Citation: Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, et al. (2024), *A Framework for Few-Shot Language Model Evaluation*.
- **Five Zero-Shot Benchmarks Evaluated (Task B):**
  1. **LAMBADA-OpenAI** — Denis Paperno et al. (2016), *The LAMBADA Dataset: Word Prediction Requiring a Broad Discourse Context* (ACL 2016); OpenAI split from Alec Radford et al. (2019), *Language Models Are Unsupervised Multitask Learners*.
  2. **HellaSwag** — Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi (2019), *HellaSwag: Can a Machine Really Finish Your Sentence?* (ACL 2019).
  3. **PIQA** — Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi (2020), *PIQA: Reasoning About Physical Commonsense in Natural Language* (AAAI 2020).
  4. **ARC-Easy** — Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord (2018), *Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge* (`arXiv:1803.05457`).
  5. **SciQ** — Johannes Welbl, Nelson F. Liu, and Matt Gardner (2017), *Crowdsourcing Multiple Choice Science Questions* (W-NUT 2017).
- **Redistribution Notice:** Each benchmark remains subject to its respective upstream open license. This repository releases only deterministic evaluation code and item-order SHA-256 verification logic rather than repackaging raw third-party test sets.
