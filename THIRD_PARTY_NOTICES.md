# Third-Party Notices

This repository contains original research code as well as research modifications
and adaptations of upstream open-source pruning and vision-language model
implementations. Original copyright notices and license headers are retained in
all adapted source files. This release does not claim authorship of upstream
methods or override their license terms.

## Upstream Projects & Licenses

- **ECoFLaP** (`https://github.com/ylsung/ECoFLaP`) — MIT License, copyright Yi-Lin Sung.
  Adapted in `vlm_calib/blip2/` (BLIP-2 FlanT5-XL pruners and evaluation driver).
- **LAVIS** (`https://github.com/salesforce/LAVIS`) — BSD 3-Clause License, copyright Salesforce, Inc.
  Adapted in `vlm_calib/blip2/blip2_t5.py`.
- **TAMP** (`https://github.com/GJWLee/TAMP`) — Apache License 2.0.
  Adapted in `vlm_calib/llava/` and TAMP (AMIA / DAS) modules across backbones.
- **LLaVA / LLaVA-NeXT** (`https://github.com/LLaVA-VL/LLaVA-NeXT`) — Apache License 2.0.
- **ATV-Pruning** (`https://github.com/LezJ/ATV-Pruning`) — Adapted in `vlm_calib/qwen2vl/` and ATV modules across backbones.
- **SparseGPT** (`https://github.com/IST-DASLab/sparsegpt`) and **Wanda** (`https://github.com/locuslab/wanda`) — Upstream one-shot pruning criteria adapted across backbones.
- **lmms-eval** (`https://github.com/EvolvingLMMs-Lab/lmms-eval`) — Apache License 2.0.

Pretrained model weights (BLIP-2, Qwen2-VL, Qwen3-VL, LLaVA-NeXT, Cosmos3-Edge)
and evaluation/calibration datasets (MMBench, MMMU, OK-VQA, MathVista, ChartQA,
CC3M, C4, DomainNet) are not distributed in this repository and must be obtained
separately under their respective licenses.
