# BLIP-2 FlanT5-XL Core Overlay

To keep this repository clean and free of duplicated upstream framework files,
`vlm_calib/blip2/` contains **only** the core calibration, pruning, and data
modules developed for BLIP-2 FlanT5-XL:

- `evaluate_blip.py`: unified entrypoint for SparseGPT, Wanda, TAMP (`blipt5_tamp_pruner`), ATV (`blipt5_atv_pruner`), and ECoFLaP under both **joint** and **factorized** calibration.
- `unimodal_prune.py`: unimodal wrappers (`T5Seq2SeqTextOnlyView`, `VisualEncoderImageOnlyView`) for factorized language-only and vision-only calibration.
- `blip2_t5.py`: modified BLIP-2 T5 model exposing visual/text token masks (`temp_label`, `temp_encoder_atts`) and reference-answer calibration checks (`qa_t5_check`).
- `pruners/`: SparseGPT, Wanda, TAMP (AMIA + DAS `ActivationDensity`), ATV (`WrappedATV`), and global ECoFLaP pruners.
- `load_blip2_t5_split_ckpts.py`: loads a factorized BLIP-2 model from independent ViT and T5 pruned checkpoints for cross-source module-sensitivity evaluation (Table 2).
- `data/`: calibration format converters for MMBench, MMMU, MathVista, text-only sets, and hybrid C4-text joint calibration (Appendix).

## Applying the Overlay to Upstream ECoFLaP / LAVIS

```bash
git clone https://github.com/ylsung/ECoFLaP.git third_party/ECoFLaP
bash scripts/install_blip2_overlay.sh third_party/ECoFLaP/LAVIS
```
