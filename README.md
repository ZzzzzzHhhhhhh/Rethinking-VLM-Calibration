# Rethinking Calibration for Vision–Language Model Weight Pruning

<div align="center">

### Source Selection, Stream Design, and Module-Specific Sensitivity

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-purple.svg)](https://aaai.org/)
[![GitHub](https://img.shields.io/badge/GitHub-Code-black.svg)](https://github.com/ZzzzzzHhhhhhh/Rethinking-VLM-Calibration)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AAAI 2027 (Main Technical Track)**

**Hanyun Cui<sup>1,\*</sup>, Fansen Meng<sup>2,\*</sup>, Yuan Meng<sup>1</sup>, Yufeng Yao<sup>2</sup>, Kangye Ji<sup>1</sup>, Zhi Wang<sup>1,†</sup>**

<sup>1</sup>Tsinghua University &nbsp;·&nbsp; <sup>2</sup>South China University of Technology  
<sub>\* Equal contribution &nbsp;·&nbsp; † Corresponding author &nbsp;·&nbsp; Contact: [cuihj26@mails.tsinghua.edu.cn](mailto:cuihj26@mails.tsinghua.edu.cn), [202364800101@mail.scut.edu.cn](mailto:202364800101@mail.scut.edu.cn)</sub>

[Code](https://github.com/ZzzzzzHhhhhhh/Rethinking-VLM-Calibration) | [Overview](#overview) | [Installation](#installation) | [Reproduction](#reproduction) | [Citation](#citation)

<p align="center">
  <img src="figure/framework.png" width="90%" alt="Joint and Factorized Calibration Overview">
</p>

</div>

---

## Overview

Post-training weight pruning is a practical way to compress vision–language models (VLMs) without retraining, yet existing pipelines typically rely on a fixed paired calibration dataset and a single end-to-end multimodal forward stream across heterogeneous modules. Changing the calibration data alone can shift post-pruning accuracy as much as, or more than, changing the pruning algorithm (e.g., variance **21.11** across calibration sources vs. **4.00** across pruning methods on BLIP-2 FlanT5-XL).

This repository provides the core, deduplicated implementation for our systematic study of **calibration-source selection**, **calibration-stream design (joint vs. factorized)**, and **module-specific sensitivity** across **five VLM backbones** (**BLIP-2 FlanT5-XL**, **Qwen2-VL-7B**, **Qwen3-VL-8B**, **LLaVA-NeXT-8B**, and **Cosmos3-Edge**) and **five pruning methods** (**SparseGPT**, **Wanda**, **TAMP**, **ATV**, and **ECoFLaP**).

### Key Findings

- **Task matching is an unreliable source-selection heuristic**: Input-representation proximity to the target benchmark — whether measured by centroid cosine similarity, sample-level kNN, or distribution-level MMD — does not reliably predict post-pruning activation fidelity or downstream accuracy.
- **Joint vs. factorized calibration follows LLM multimodal adaptation**: Both streams induce a modality trade-off where joint calibration better preserves visual-token representations and factorized calibration better preserves text-token representations. Across all five backbones, the preferred stream aligns with whether the language model was multimodally adapted during training:
  - **Frozen LLM** (BLIP-2 FlanT5-XL): **Factorized calibration** outperforms joint calibration in 35/48 comparisons (+1.68 average).
  - **Multimodally adapted LLM** (Qwen2-VL-7B, Qwen3-VL-8B, LLaVA-NeXT-8B, Cosmos3-Edge): **Joint calibration** consistently improves average performance (+0.61 on Qwen2-VL-7B, +0.54 on LLaVA-NeXT-8B, +0.88 on Qwen3-VL-8B, +4.50 on Cosmos3-Edge), holding across sparsity levels (40% / 50% / 60%) and calibration budgets (64 / 128 / 256).
- **Asymmetric module-specific sensitivity**: Under factorization, vision-encoder calibration is broadly robust across natural-image and domain-shifted sources (0.87 / 0.64 average range on BLIP-2 for SparseGPT / Wanda, and 1.20 range across DomainNet Real / Sketch / Clipart on Qwen3-VL-8B), whereas language-model calibration degrades on generic web text (C4) and benefits from visually grounded text (CC3M captions and VQA/multiple-choice prompts).

<p align="center">
  <img src="figure/text_structure.png" width="90%" alt="Calibration-Text Structure under Factorized Calibration">
</p>

<details>
<summary><b>Layer-wise Activation Drift Visualizations (BLIP-2 T5 Encoder & Qwen2-VL LLM)</b></summary>

<p align="center">
  <img src="figure/t5_activation_drift.png" width="90%" alt="Layer-wise Activation Drift in BLIP-2 T5 Encoder">
</p>

<p align="center">
  <img src="figure/qwen2vl_activation_drift.png" width="90%" alt="Layer-wise Activation Drift in Qwen2-VL-7B LLM">
</p>

</details>

---

## Supported Backbones & Pruning Methods

| Backbone | LLM Training Regime | Recommended Stream | Pruning Methods | Core Module |
| --- | --- | --- | --- | --- |
| **BLIP-2 FlanT5-XL** | Frozen LLM | Factorized | SparseGPT, Wanda, TAMP, ATV, ECoFLaP | `vlm_calib/blip2/` |
| **Qwen2-VL-7B** | Multimodally adapted | Joint | ATV, TAMP (40–60% sparsity, 64–256 samples) | `vlm_calib/qwen2vl/` |
| **Qwen3-VL-8B** | Multimodally adapted | Joint | ATV, TAMP (native adapter + locked kernel) | `vlm_calib/qwen3vl/` |
| **LLaVA-NeXT-8B** | Multimodally adapted | Joint | SparseGPT, Wanda, TAMP, ATV | `vlm_calib/llava/` |
| **Cosmos3-Edge** | Multimodally adapted | Joint | SparseGPT, Wanda, TAMP, ATV | `vlm_calib/cosmos/` |

Evaluated benchmarks include **MMBench**, **MMMU**, **OK-VQA**, **MathVista**, and **ChartQA**, together with **CC3M**, **C4**, and **DomainNet** as additional calibration sources.

---

## Installation

Because the five VLM backbones rely on different `transformers` versions, we recommend using separate conda/virtual environments per backbone family. Model weights and benchmark datasets are not bundled and must be downloaded separately.

### 1. Clone and Install Core Package

```bash
git clone https://github.com/ZzzzzzHhhhhhh/Rethinking-VLM-Calibration.git
cd Rethinking-VLM-Calibration

pip install -e .
pip install -r requirements/protocol.txt
```

### 2. Backbone-Specific Environments

- **BLIP-2 FlanT5-XL** (overlay onto upstream [ECoFLaP / LAVIS](https://github.com/ylsung/ECoFLaP)):
  ```bash
  git clone https://github.com/ylsung/ECoFLaP.git third_party/ECoFLaP
  bash scripts/install_blip2_overlay.sh third_party/ECoFLaP/LAVIS
  pip install -r requirements/blip2.txt
  pip install -e third_party/ECoFLaP/LAVIS
  ```
- **Qwen2-VL-7B & Qwen3-VL-8B**:
  ```bash
  pip install -r requirements/qwen.txt
  ```
- **LLaVA-NeXT-8B** (overlay onto upstream [TAMP](https://github.com/GJWLee/TAMP)):
  ```bash
  git clone https://github.com/GJWLee/TAMP.git third_party/TAMP
  bash scripts/install_llava_overlay.sh third_party/TAMP
  pip install -r requirements/llava.txt
  pip install -e third_party/TAMP
  ```
- **Cosmos3-Edge**:
  ```bash
  pip install -r requirements/cosmos.txt
  ```

---

## Calibration & Disjoint Evaluation Protocol

`vlm_calib/protocol/` provides a single canonical, fail-closed calibration and evaluation isolation contract shared across all backbones:

- **Reference-answer forward contract** (`calibration_answers.py`): QA reference answers enter the calibration forward pass and are never leaked into generation prompts at evaluation time.
- **Content-grouped 20/80 splits** (`partition_core.py`, `build_data.py`): Splits benchmark datasets into fixed grouped 20% calibration-candidate and 80% evaluation partitions, drawing 128 calibration examples solely from the candidate pool.
- **Fail-closed exclusion guards** (`disjoint_eval.py`, `full_eval_policy.py`): Excludes the entire candidate partition plus exact ID, image-RGB, and QA overlaps at evaluation time via checkpoint-bound manifests.
- **Full MathVista offline scoring** (`mathvista_scoring.py`, `mathvista_lmms.py`, `mathvista_blip_eval.py`): Deterministic typed exact-match scoring across both multiple-choice and free-form questions.

### Run CPU Verification & Protocol Tests

```bash
# Stdlib-only verification of locked Qwen2/Qwen3 kernel hash and grouped partition invariants
python -m unittest tests/test_science_hash.py tests/test_partitions.py

# Full protocol suite (requires Pillow)
python -m unittest tests/test_disjoint_eval.py tests/test_full_eval.py tests/test_partition_integration.py
```

---

## Reproduction

### 1. BLIP-2 FlanT5-XL (Tables 1–2 & Appendix)

Run joint (`multimodal`) or factorized (`t5_c4_text` + `vit_image_only`) calibration with SparseGPT, Wanda, TAMP, or ATV:

```bash
# Joint calibration (e.g., Wanda on MMBench)
CFG_PATH=path/to/calib_mmbench.yaml \
PRUNING_METHOD=blipt5_wanda_pruner \
CALIB_MODE=multimodal \
KEEP_RATIO=0.5 \
bash scripts/run_blip2.sh

# Factorized calibration: language module on text-only source
CFG_PATH=path/to/calib_t5.yaml \
PRUNING_METHOD=blipt5_wanda_pruner \
CALIB_MODE=t5_c4_text \
TEXT_CALIB_JSON=data/calibration/text_only/mmbench.json \
KEEP_RATIO=0.5 \
bash scripts/run_blip2.sh

# Factorized calibration: vision encoder on image-only source
CFG_PATH=path/to/calib_cc3m.yaml \
PRUNING_METHOD=blipt5_wanda_pruner \
CALIB_MODE=vit_image_only \
KEEP_RATIO=0.5 \
bash scripts/run_blip2.sh
```

To evaluate factorized cross-source combinations (Table 2), load independent ViT and T5 pruned checkpoints via `--vit_pruned_checkpoint` and `--t5_pruned_checkpoint` (or `vlm_calib/blip2/load_blip2_t5_split_ckpts.py`).

### 2. Qwen2-VL-7B (Table 3, Sparsity & Budget Sweeps)

```bash
# Joint calibration (ATV, 50% sparsity, 128 samples)
MODEL_PATH=models/Qwen2-VL-7B-Instruct \
DATA_PATH=data/calibration/sharegpt4v/mmbench_calibration_sharegpt4v.json \
TASK_SPLIT_PATH=data/calibration/sharegpt4v/mmbench_task_split.json \
PRUNE_METHOD=atv \
MODALITY=multimodal \
SPARSITY=0.5 \
NSAMPLES=128 \
bash scripts/run_qwen2vl.sh

# Factorized (text-only) calibration — vary SPARSITY (0.4/0.5/0.6) or NSAMPLES (64/128/256)
MODEL_PATH=models/Qwen2-VL-7B-Instruct \
DATA_PATH=data/calibration/sharegpt4v/mmbench_calibration_sharegpt4v.json \
TASK_SPLIT_PATH=data/calibration/sharegpt4v/mmbench_task_split.json \
PRUNE_METHOD=tamp \
MODALITY=text \
SPARSITY=0.6 \
NSAMPLES=128 \
bash scripts/run_qwen2vl.sh
```

### 3. Qwen3-VL-8B (Native Adapter + Locked Numerical Kernel)

`vlm_calib/qwen3vl/science.py` verifies the SHA-256 digest of `vlm_calib/qwen2vl/activation_aware_pruner.py` before extracting the ATV and TAMP kernels to guarantee numerical parity across Qwen2-VL and Qwen3-VL:

```bash
ROOT_DIR=path/to/workspace \
RUN_DIR=path/to/run \
READINESS_JSON=path/to/readiness.json \
VARIANT=atv_joint \
SOURCE=mmbench \
PHASE=prune \
bash scripts/run_qwen3vl.sh
```

### 4. LLaVA-NeXT-8B (Appendix)

```bash
MODEL_PATH=models/llava-v1.6-mistral-7b-or-llama3-8b \
DATA_PATH=data/calibration/sharegpt4v/mmbench_calibration_sharegpt4v.json \
TASK_SPLIT_PATH=data/calibration/sharegpt4v/mmbench_task_split.json \
PRUNE_METHOD=atv \
MODALITY=multimodal \
LLM_SPARSITY=0.5 \
bash scripts/run_llava.sh
```

### 5. Cosmos3-Edge

Edit `vlm_calib/cosmos/presets/calibration_presets_{lm,vlm}.json` to point to your local calibration files, then run:

```bash
MODEL_PATH=models/Cosmos3-Edge \
METHOD=atv \
PROTOCOL=joint \
CALIB_PRESET=mmbench \
AR_SPARSITY=0.5 \
bash scripts/run_cosmos.sh
```

### 6. Mechanistic Analysis (Figures 2, 4, and 5)

- **Semantic proximity in LLM input space (Fig. 2)**:
  - `vlm_calib/analysis/extract_llm_embeddings.py`
  - `vlm_calib/analysis/analyze_llm_embeddings.py`
  - `vlm_calib/analysis/plot_semantic_and_drift.py`
- **Layer-wise relative $\ell_2$ activation drift (Figs. 2, 4, and 5)**:
  - BLIP-2 T5 encoder & decoder: `vlm_calib/analysis/blip2_activation_drift.py` and `vlm_calib/analysis/token_group_drift.py`
  - Qwen2-VL-7B LLM: `vlm_calib/analysis/qwen2vl_activation_drift.py` and `vlm_calib/analysis/summarize_qwen2vl_drift.py`

---

## Project Structure

```text
Rethinking-VLM-Calibration/
├── vlm_calib/
│   ├── protocol/                 # Shared 20/80 splits, exclusion guards, QA contract, MathVista scorer
│   ├── blip2/                    # BLIP-2 FlanT5-XL pruners (SparseGPT/Wanda/TAMP/ATV/ECoFLaP) & unimodal wrappers
│   ├── qwen2vl/                  # Qwen2-VL-7B ATV/TAMP pruner (SHA-256 locked kernel) & data converters
│   ├── qwen3vl/                  # Qwen3-VL-8B native adapter, locked-kernel loader, generation & audit
│   ├── llava/                    # LLaVA-NeXT-8B pruners & sanitized local lmms-eval tasks
│   ├── cosmos/                   # Cosmos3-Edge unified Wanda/SparseGPT/TAMP/ATV pruners & lmms plugin
│   └── analysis/                 # Semantic proximity & layer-wise activation drift scripts (Figs. 2, 4, 5)
├── scripts/                      # Portable backbone launchers & upstream overlay helpers
├── requirements/                 # Per-backbone dependency lists
├── tests/                        # CPU unit & protocol regression tests
├── figure/                       # Paper overview and analysis figures
├── THIRD_PARTY_NOTICES.md        # Retained upstream license attributions
├── LICENSE                       # MIT License
└── setup.py
```

---

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{cui2027rethinking,
  title={Rethinking Calibration for Vision--Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity},
  author={Cui, Hanyun and Meng, Fansen and Meng, Yuan and Yao, Yufeng and Ji, Kangye and Wang, Zhi},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

---

## Acknowledgments

This work builds on several open-source projects:

- [ECoFLaP](https://github.com/ylsung/ECoFLaP) & [LAVIS](https://github.com/salesforce/LAVIS) — BLIP-2 pruning framework and backbone implementation
- [TAMP](https://github.com/GJWLee/TAMP) & [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) — Token-adaptive layerwise pruning and LLaVA backbone
- [ATV-Pruning](https://github.com/LezJ/ATV-Pruning) — Asymmetric text-visual pruning for Qwen-VL
- [SparseGPT](https://github.com/IST-DASLab/sparsegpt) & [Wanda](https://github.com/locuslab/wanda) — One-shot post-training weight pruning criteria
- [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) — Multimodal benchmark evaluation suite

We thank the authors of these projects for their open-source contributions.

---

## License

Original code in this repository is released under the MIT License — see [LICENSE](LICENSE) for details. Adapted third-party components remain governed by their respective upstream licenses as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
