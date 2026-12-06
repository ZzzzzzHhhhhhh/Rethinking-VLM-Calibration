import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import torch
import torch.nn as nn


def _load_pruner_symbols():
    """Load the real module, with minimal stubs only in the CPU smoke env."""
    if importlib.util.find_spec("transformers") is not None:
        from vlm_calib.llava.pruners.wanda_pruner import (
            LLaVALayerATVPruner,
            WrappedATV,
            compute_atv_text_only_selection,
            compute_atv_visual_token_selection,
        )

        return (
            LLaVALayerATVPruner,
            WrappedATV,
            compute_atv_text_only_selection,
            compute_atv_visual_token_selection,
        )

    llava_module = types.ModuleType("llava")
    llava_module.__path__ = []
    pruners_module = types.ModuleType("llava.pruners")
    pruners_module.__path__ = []
    base_module = types.ModuleType(
        "llava.pruners.layer_single_base_pruner"
    )
    utils_module = types.ModuleType("llava.pruners.utils")

    class LayerWiseBasePruner:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class LayerSparsity:
        pass

    base_module.LayerWiseBasePruner = LayerWiseBasePruner
    base_module.LayerSparsity = LayerSparsity
    utils_module.print_time = lambda function: function

    sys.modules["llava"] = llava_module
    sys.modules["llava.pruners"] = pruners_module
    sys.modules[
        "llava.pruners.layer_single_base_pruner"
    ] = base_module
    sys.modules["llava.pruners.utils"] = utils_module

    transformer_modules = (
        "transformers",
        "transformers.models",
        "transformers.models.llama",
        "transformers.models.llama.modeling_llama",
        "transformers.models.qwen2",
        "transformers.models.qwen2.modeling_qwen2",
    )
    for module_name in transformer_modules:
        sys.modules[module_name] = types.ModuleType(module_name)
    llama_modeling = sys.modules[
        "transformers.models.llama.modeling_llama"
    ]
    qwen_modeling = sys.modules[
        "transformers.models.qwen2.modeling_qwen2"
    ]
    llama_modeling.apply_rotary_pos_emb = lambda *args, **kwargs: args[:2]
    llama_modeling.repeat_kv = lambda value, groups: value
    qwen_modeling.apply_rotary_pos_emb = lambda *args, **kwargs: args[:2]
    qwen_modeling.repeat_kv = lambda value, groups: value

    module_path = (
        Path(__file__).resolve().parents[1]
        / "vlm_calib"
        / "llava"
        / "pruners"
        / "wanda_pruner.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_atv_wanda_pruner_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return (
        module.LLaVALayerATVPruner,
        module.WrappedATV,
        module.compute_atv_text_only_selection,
        module.compute_atv_visual_token_selection,
    )


(
    LLaVALayerATVPruner,
    WrappedATV,
    compute_atv_text_only_selection,
    compute_atv_visual_token_selection,
) = _load_pruner_symbols()


class ATVVisualTokenSelectionTests(unittest.TestCase):
    def setUp(self):
        self.layer_input = torch.tensor(
            [
                [
                    [0.0, 1.0],  # text
                    [1.0, 0.0],  # image: high layer change
                    [1.0, 0.0],  # image: no layer change
                    [0.0, 2.0],  # text
                    [0.0, 3.0],  # text
                ]
            ]
        )
        self.layer_output = self.layer_input.clone()
        self.layer_output[0, 1] = torch.tensor([-1.0, 0.0])
        self.image_mask = torch.tensor(
            [[False, True, True, False, False]]
        )

    def test_official_alpha_k_formula_and_topk(self):
        selected, stats = compute_atv_visual_token_selection(
            [self.layer_input],
            [self.layer_output],
            [self.image_mask],
            alpha=0.25,
        )

        self.assertTrue(
            torch.equal(selected[0], torch.tensor([0], dtype=torch.long))
        )
        self.assertAlmostEqual(stats["mean_cosine_distance"], 1.0)
        self.assertAlmostEqual(stats["selection_scale"], 0.25)
        self.assertEqual(stats["text_tokens"], [3])
        self.assertEqual(stats["visual_tokens"], [2])
        self.assertEqual(stats["selected_visual_tokens"], [1])

    def test_alpha_zero_keeps_text_and_no_visual_tokens(self):
        selected, stats = compute_atv_visual_token_selection(
            [self.layer_input],
            [self.layer_output],
            [self.image_mask],
            alpha=0,
        )
        self.assertEqual(selected[0].numel(), 0)
        self.assertEqual(stats["selected_visual_tokens"], [0])

    def test_k_is_clamped_to_visual_token_count(self):
        selected, stats = compute_atv_visual_token_selection(
            [self.layer_input],
            [self.layer_output],
            [self.image_mask],
            alpha=100,
        )
        self.assertEqual(selected[0].numel(), 2)
        self.assertEqual(stats["selection_scale"], 1.0)

    def test_invalid_mask_alignment_fails(self):
        with self.assertRaisesRegex(RuntimeError, "mask/token mismatch"):
            compute_atv_visual_token_selection(
                [self.layer_input],
                [self.layer_output],
                [torch.tensor([[False, True]])],
                alpha=1,
            )

    def test_invalid_alpha_fails(self):
        for alpha in (-1, math.inf, math.nan):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    compute_atv_visual_token_selection(
                        [self.layer_input],
                        [self.layer_output],
                        [self.image_mask],
                        alpha=alpha,
                    )


class WrappedATVTests(unittest.TestCase):
    def test_scaler_uses_all_text_and_only_selected_visual_tokens(self):
        layer = nn.Linear(2, 1, bias=False)
        wrapped = WrappedATV(layer, layer_id=0, layer_name="test")
        hidden = torch.tensor(
            [
                [
                    [1.0, 2.0],  # text, retained
                    [3.0, 4.0],  # image, not selected
                    [5.0, 6.0],  # image, selected
                ]
            ]
        )
        image_mask = torch.tensor([[False, True, True]])

        wrapped.add_batch(
            hidden,
            out=torch.empty(0),
            image_mask=image_mask,
            selected_idxs=torch.tensor([1]),
        )

        self.assertTrue(
            torch.allclose(wrapped.scaler_row, torch.tensor([26.0, 40.0]))
        )
        self.assertEqual(wrapped.nsamples, 1)

    def test_out_of_bounds_selection_fails(self):
        layer = nn.Linear(2, 1, bias=False)
        wrapped = WrappedATV(layer)
        with self.assertRaisesRegex(RuntimeError, "out of bounds"):
            wrapped.add_batch(
                torch.ones(1, 3, 2),
                out=torch.empty(0),
                image_mask=torch.tensor([[False, True, True]]),
                selected_idxs=torch.tensor([2]),
            )

    def test_text_only_excludes_padding_from_activation_statistics(self):
        layer = nn.Linear(2, 1, bias=False)
        wrapped = WrappedATV(
            layer,
            layer_name="text_padding_test",
            calibration_mode="text_only",
        )
        hidden = torch.tensor(
            [
                [
                    [1.0, 2.0],      # valid text
                    [100.0, 200.0],  # padding: must not affect statistics
                    [3.0, 4.0],      # valid text
                ]
            ]
        )
        wrapped.add_batch(
            hidden,
            out=torch.empty(0),
            image_mask=torch.zeros(1, 3, dtype=torch.bool),
            selected_idxs=torch.empty(0, dtype=torch.long),
            token_attention_mask=torch.tensor([[True, False, True]]),
        )
        self.assertTrue(
            torch.allclose(wrapped.scaler_row, torch.tensor([10.0, 20.0]))
        )

    def test_text_only_rejects_any_selected_visual_token(self):
        layer = nn.Linear(2, 1, bias=False)
        wrapped = WrappedATV(layer, calibration_mode="text_only")
        with self.assertRaisesRegex(RuntimeError, "exactly zero"):
            wrapped.add_batch(
                torch.ones(1, 2, 2),
                out=torch.empty(0),
                image_mask=torch.zeros(1, 2, dtype=torch.bool),
                selected_idxs=torch.tensor([0]),
                token_attention_mask=torch.ones(1, 2, dtype=torch.bool),
            )


class ATVTextOnlySelectionTests(unittest.TestCase):
    def test_zero_visual_selection_and_padding_accounting(self):
        hidden = torch.randn(1, 4, 3)
        selected, stats = compute_atv_text_only_selection(
            [hidden],
            [torch.zeros(1, 4, dtype=torch.bool)],
            [torch.tensor([[True, True, False, False]])],
        )
        self.assertEqual(selected[0].numel(), 0)
        self.assertEqual(stats["mode"], "text_only_zero_visual")
        self.assertIsNone(stats["mean_cosine_distance"])
        self.assertIsNone(stats["selection_scale"])
        self.assertEqual(stats["text_tokens"], [2])
        self.assertEqual(stats["visual_tokens"], [0])
        self.assertEqual(stats["padding_tokens"], [2])
        self.assertEqual(stats["selected_visual_tokens"], [0])

    def test_text_only_rejects_nonempty_visual_mask(self):
        with self.assertRaisesRegex(RuntimeError, "all-false"):
            compute_atv_text_only_selection(
                [torch.randn(1, 3, 2)],
                [torch.tensor([[False, True, False]])],
                [torch.ones(1, 3, dtype=torch.bool)],
            )

    def test_text_only_rejects_all_padding_sample(self):
        with self.assertRaisesRegex(RuntimeError, "all-padding"):
            compute_atv_text_only_selection(
                [torch.randn(1, 3, 2)],
                [torch.zeros(1, 3, dtype=torch.bool)],
                [torch.zeros(1, 3, dtype=torch.bool)],
            )


class ATVConfigurationGuardTests(unittest.TestCase):
    def test_negative_alpha_rejected_before_model_setup(self):
        with self.assertRaisesRegex(ValueError, "alpha"):
            LLaVALayerATVPruner(alpha=-1)

    def test_vision_pruning_rejected(self):
        with self.assertRaisesRegex(ValueError, "language backbone only"):
            LLaVALayerATVPruner(alpha=1, vit_sparsity_ratio=0.5)

    def test_invalid_calibration_mode_rejected(self):
        with self.assertRaisesRegex(ValueError, "calibration_mode"):
            LLaVALayerATVPruner(calibration_mode="text")

    def test_nonuniform_layer_allocation_rejected(self):
        with self.assertRaisesRegex(ValueError, "uniform sparsity"):
            LLaVALayerATVPruner(
                alpha=1,
                vit_sparsity_ratio=0,
                sparsity_ratio_granularity="layer",
            )

    def test_external_sparsity_dictionary_rejected(self):
        with self.assertRaisesRegex(ValueError, "sparsity_dict"):
            LLaVALayerATVPruner(
                alpha=1,
                vit_sparsity_ratio=0,
                sparsity_dict="nonuniform.yaml",
            )

    def test_uniform_lookup_cannot_enter_tamp_data_aware_allocator(self):
        pruner = object.__new__(LLaVALayerATVPruner)
        sparsity = pruner.get_sparsity(
            0.37,
            sparsity_ratio_granularity=None,
        )
        self.assertEqual(sparsity["model.layers.0.self_attn.q_proj.weight"], 0.37)
        self.assertEqual(sparsity["any.other.llm.linear.weight"], 0.37)

    def test_invalid_llm_sparsity_rejected_before_model_setup(self):
        for ratio in (0, 1, -0.1, math.inf, math.nan):
            with self.subTest(ratio=ratio):
                with self.assertRaisesRegex(ValueError, "llm_sparsity_ratio"):
                    LLaVALayerATVPruner(
                        alpha=1,
                        llm_sparsity_ratio=ratio,
                        vit_sparsity_ratio=0,
                    )


if __name__ == "__main__":
    unittest.main()
