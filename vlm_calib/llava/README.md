# LLaVA-NeXT-8B Core Overlay

`vlm_calib/llava/` contains **only** the core LLaVA-NeXT-8B calibration,
pruning, and local evaluation task definitions (excluding untouched upstream
`LLaVA`, `VideoLLaMA2`, and `TRL` boilerplate):

- `evaluate.py`: unified LLaVA-NeXT-8B pruning entrypoint supporting SparseGPT, Wanda, TAMP, and ATV under both `--calibration_modality multimodal` (joint) and `--calibration_modality text` (factorized).
- `pruners/`: `wanda_pruner.py` (Wanda + TAMP AMIA + `LLaVALayerATVPruner`), `sparsegpt_pruner.py`, `layer_single_base_pruner.py`, `magnitude_pruner.py`, `data_loader.py`, and `base_pruner.py`.
- `lmms_tasks/`: sanitized local `lmms-eval` task configs for MMBench, MMMU, OK-VQA, and MathVista.

## Applying the Overlay to Upstream TAMP

```bash
git clone https://github.com/GJWLee/TAMP.git third_party/TAMP
bash scripts/install_llava_overlay.sh third_party/TAMP
```
