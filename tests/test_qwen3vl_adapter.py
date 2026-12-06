import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'vlm_calib/qwen3vl'))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import copy
import tempfile
import unittest
from pathlib import Path
import os

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, eager_attention_forward

from adapter import capture, decoder_output, last_query_attention, propagate, targets, tensor_sha
from science import atv_selection, load_science, row_mask
from pruning import prune_model


def tiny_model():
    c = Qwen3VLConfig(text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=96,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rope_scaling=dict(rope_type='default', mrope_section=[2, 3, 3], mrope_interleaved=True)),
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=4,
        out_hidden_size=64, deepstack_visual_indexes=[0, 1, 2], num_position_embeddings=16),
        image_token_id=100, video_token_id=101, vision_start_token_id=102, vision_end_token_id=103)
    c._attn_implementation = 'sdpa'
    return Qwen3VLForConditionalGeneration(c).to(dtype=torch.bfloat16).eval()


def batch(joint=True, padded=False):
    ids = [10, 102, 100, 100, 100, 100, 103, 11, 12] if joint else [10, 11, 12]
    mask = [1]*len(ids)
    if padded:
        ids += [0, 0]; mask += [0, 0]
    result = dict(input_ids=torch.tensor([ids]), attention_mask=torch.tensor([mask]))
    if joint:
        result.update(pixel_values=torch.randn(16, 1536), image_grid_thw=torch.tensor([[1, 4, 4]]))
    return result


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_model()

    def test_target_inventory(self):
        self.assertEqual(len(targets(self.model, False)), 28)
        with self.assertRaisesRegex(ValueError, '8B'):
            targets(self.model, True)

    def check_replay(self, joint, padded):
        inputs = batch(joint, padded)
        with torch.no_grad():
            native = self.model.model(**inputs, use_cache=False).last_hidden_state
        sample = capture(self.model, inputs, 'one', 'joint' if joint else 'separate')
        self.assertEqual(sample.calls, dict(vision=int(joint), main_merger=int(joint), deepstack_mergers=3*int(joint)))
        lm = self.model.model.language_model
        with torch.no_grad():
            for i, layer in enumerate(lm.layers):
                raw = decoder_output(layer, sample, 'cpu')
                raw_before = raw.clone()
                sample.hidden = propagate(lm, i, raw, sample)
                self.assertTrue(torch.equal(raw, raw_before), 'DeepStack corrupted raw ATV output')
            replay = lm.norm(sample.hidden)
        self.assertTrue(torch.equal(native, replay), (native-replay).abs().max().item())

    def test_native_replay_joint(self): self.check_replay(True, False)
    def test_native_replay_separate(self): self.check_replay(False, False)
    def test_native_replay_joint_padding(self): self.check_replay(True, True)
    def test_native_replay_separate_padding(self): self.check_replay(False, True)

    def test_deepstack_is_not_atv_drift(self):
        sample = capture(self.model, batch(), 'one', 'joint')
        raw = decoder_output(self.model.model.language_model.layers[0], sample, 'cpu')
        original = propagate(self.model.model.language_model, 0, raw, sample)
        sample.deepstack[0] += 3
        self.assertTrue(torch.equal(raw, decoder_output(self.model.model.language_model.layers[0], sample, 'cpu')))
        changed = propagate(self.model.model.language_model, 0, raw, sample)
        self.assertFalse(torch.equal(original, changed))
        self.assertTrue(torch.equal(original[~sample.image_mask], changed[~sample.image_mask]))

    def check_attention(self, joint, padded):
        sample = capture(self.model, batch(joint, padded), 'one', 'joint' if joint else 'separate')
        layer = self.model.model.language_model.layers[0]
        got = last_query_attention(layer, sample, 'cpu')
        with torch.no_grad():
            attn = layer.self_attn
            h = layer.input_layernorm(sample.hidden)
            shape = (*h.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            v = attn.v_proj(h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *sample.kwargs['position_embeddings'])
            length = h.shape[1]
            allowed = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
            allowed &= sample.valid_mask.reshape(1, -1)
            causal = torch.zeros(length, length, dtype=q.dtype).masked_fill(~allowed, torch.finfo(q.dtype).min)[None, None]
            _, weights = eager_attention_forward(attn, q, k, v, causal, scaling=attn.scaling)
            index = int(torch.where(sample.valid_mask[0])[0][-1])
            expected = weights[0, :, index].mean(0).masked_fill(~sample.valid_mask[0], 0)
        self.assertTrue(torch.equal(got, expected), (got-expected).abs().max().item())

    def test_attention_joint(self): self.check_attention(True, False)
    def test_attention_joint_padding(self): self.check_attention(True, True)
    def test_attention_separate(self): self.check_attention(False, False)
    def test_attention_separate_padding(self): self.check_attention(False, True)

    def test_separate_rejects_image(self):
        with self.assertRaisesRegex(ValueError, 'contains vision'):
            capture(self.model, batch(), 'one', 'separate')

    def test_joint_rejects_no_image(self):
        with self.assertRaisesRegex(ValueError, 'missing vision'):
            capture(self.model, batch(False), 'one', 'joint')

    def test_capture_cleans_hooks_on_error(self):
        bad = batch(); bad['image_grid_thw'] = torch.tensor([[1, 2, 2]])
        with self.assertRaises(ValueError): capture(self.model, bad, 'one', 'joint')
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in self.model.modules()))

    def test_row_mask_stable_and_floor(self):
        m = row_mask(torch.ones(2, 7), torch.ones(7), 0.5)
        self.assertEqual(m.tolist(), [[True]*3+[False]*4]*2)

    def test_invalid_scaler_rejected(self):
        for v in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError): row_mask(torch.ones(2, 2), torch.tensor([v, 1.]), 0.5)

    def test_atv_original_selector_formula(self):
        d = [torch.tensor([.1, .3, .8]), torch.tensor([.2, .4])]
        image = [torch.tensor([1,1,1,0,0,0,0]).bool(), torch.tensor([1,1,0,0,0]).bool()]
        valid = [torch.ones_like(m) for m in image]
        selections, _ = atv_selection(d, image, valid)
        average = torch.cat(d).mean().item()
        for dist, im, vm, got in zip(d, image, valid, selections):
            k = min(int(im.sum()), round(min(1, average)*int(((~im)&vm).sum())))
            self.assertTrue(torch.equal(got, torch.topk(dist, k).indices.sort().values))

    def test_all_four_tiny_paths(self):
        source = os.environ.get('QWEN3_SCIENCE_SOURCE', str(Path(__file__).resolve().parents[1] / 'vlm_calib' / 'qwen2vl' / 'activation_aware_pruner.py'))
        for method in ('atv', 'tamp'):
            for protocol in ('joint', 'separate'):
                with self.subTest(method=method, protocol=protocol), tempfile.TemporaryDirectory() as d:
                    model = tiny_model(); inputs = batch(protocol == 'joint')
                    proof = prune_model(model, lambda: iter([('one', copy.deepcopy(inputs))]), ['one'],
                        method=method, protocol=protocol, science_path=source, mask_dir=Path(d)/'masks', strict=False)
                    self.assertEqual(proof['target_linears'], 28)
                    self.assertTrue(proof['all_non_target_hashes_unchanged'])
                    self.assertEqual(len(proof['captures']), 2 if method == 'tamp' else 1)
                    self.assertLessEqual(proof['mask_sparsity'], .5)
                    if method == 'atv': self.assertEqual(proof['mask_sparsity'], .5)
                    self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_source_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'bad.py'; p.write_text('pass')
            with self.assertRaisesRegex(ValueError, 'hash'): load_science(p)


if __name__ == '__main__':
    unittest.main(verbosity=2)
