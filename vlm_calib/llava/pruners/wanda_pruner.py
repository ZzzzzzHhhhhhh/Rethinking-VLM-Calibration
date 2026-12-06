import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
import math
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from time import time
from copy import deepcopy
from functools import partial
from tqdm import tqdm

from llava.pruners.layer_single_base_pruner import LayerWiseBasePruner, LayerSparsity
from llava.pruners.utils import print_time
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as apply_rotary_pos_emb_llama
from transformers.models.llama.modeling_llama import repeat_kv as repeat_kv_llama
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as apply_rotary_pos_emb_qwen
from transformers.models.qwen2.modeling_qwen2 import repeat_kv as repeat_kv_qwen


class _CalibrationCatcherExit(Exception):
    """Private control-flow exception used to stop after the first LLM layer."""


def get_module_recursive(base, module_to_process):
    
    if module_to_process == "":
        return base
    
    splits = module_to_process.split(".")
    now = splits.pop(0)
    rest = ".".join(splits)
    base = getattr(base, now)

    return get_module_recursive(base, rest)


def find_layers(module, layers=[nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


class WrappedGPT:
    """
    This class wraps a GPT layer for specific operations.
    """
    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]

        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0

        self.layer_id = layer_id 
        self.layer_name = layer_name

    def add_batch(self, inp, out, image_mask=None, score=None, previous_score=None):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples


def _atv_flatten_hidden_and_mask(
    hidden_states,
    image_mask,
    context,
    allow_no_visual=False,
):
    """Return the single-sample token matrix and aligned boolean image mask."""
    if hidden_states.ndim == 3:
        if hidden_states.shape[0] != 1:
            raise RuntimeError(
                f"ATV requires calibration batch_size=1 in {context}, "
                f"got hidden_states shape={tuple(hidden_states.shape)}"
            )
        hidden_states = hidden_states[0]
    elif hidden_states.ndim != 2:
        raise RuntimeError(
            f"ATV expects [1, seq, hidden] or [seq, hidden] in {context}, "
            f"got shape={tuple(hidden_states.shape)}"
        )

    if image_mask is None:
        raise RuntimeError(f"ATV image mask is missing in {context}")
    if image_mask.ndim == 2:
        if image_mask.shape[0] != 1:
            raise RuntimeError(
                f"ATV requires one image mask per sample in {context}, "
                f"got shape={tuple(image_mask.shape)}"
            )
        image_mask = image_mask[0]
    elif image_mask.ndim != 1:
        raise RuntimeError(
            f"ATV expects a 1D or [1, seq] image mask in {context}, "
            f"got shape={tuple(image_mask.shape)}"
        )

    image_mask = image_mask.to(device=hidden_states.device, dtype=torch.bool)
    if image_mask.numel() != hidden_states.shape[0]:
        raise RuntimeError(
            f"ATV image mask/token mismatch in {context}: "
            f"mask={image_mask.numel()}, tokens={hidden_states.shape[0]}"
        )
    if not allow_no_visual and not image_mask.any():
        raise RuntimeError(f"ATV requires at least one visual token in {context}")
    if not (~image_mask).any():
        raise RuntimeError(f"ATV requires at least one text token in {context}")
    return hidden_states, image_mask


def _atv_flatten_attention_mask(
    token_attention_mask,
    token_count,
    device,
    context,
):
    """Return an aligned valid-token mask; padding positions are False."""
    if token_attention_mask is None:
        return torch.ones(token_count, dtype=torch.bool, device=device)
    if token_attention_mask.ndim == 2:
        if token_attention_mask.shape[0] != 1:
            raise RuntimeError(
                f"ATV requires one attention mask per sample in {context}, "
                f"got shape={tuple(token_attention_mask.shape)}"
            )
        token_attention_mask = token_attention_mask[0]
    elif token_attention_mask.ndim != 1:
        raise RuntimeError(
            f"ATV expects a 1D or [1, seq] attention mask in {context}, "
            f"got shape={tuple(token_attention_mask.shape)}"
        )

    token_attention_mask = token_attention_mask.to(
        device=device, dtype=torch.bool
    )
    if token_attention_mask.numel() != token_count:
        raise RuntimeError(
            f"ATV attention mask/token mismatch in {context}: "
            f"mask={token_attention_mask.numel()}, tokens={token_count}"
        )
    if not token_attention_mask.any():
        raise RuntimeError(f"ATV received an all-padding sample in {context}")
    return token_attention_mask


def compute_atv_visual_token_selection(
    inps,
    outs,
    image_masks,
    alpha,
    token_attention_masks=None,
):
    """Faithful ATV top-k visual-token selection for one decoder layer.

    This is the LLaVA-NeXT counterpart of the official Qwen implementation:
    cosine distances are computed between each visual token's layer input and
    output, their global mean determines ``k``, and each sample keeps the
    highest-distance visual tokens.
    """
    if not math.isfinite(float(alpha)) or float(alpha) < 0:
        raise ValueError(f"ATV alpha must be finite and non-negative, got {alpha}")
    if token_attention_masks is None:
        token_attention_masks = [None] * len(inps)
    if not (
        len(inps)
        == len(outs)
        == len(image_masks)
        == len(token_attention_masks)
    ):
        raise RuntimeError(
            "ATV input/output/image-mask/attention-mask sample counts must "
            f"match: {len(inps)}, {len(outs)}, {len(image_masks)}, "
            f"{len(token_attention_masks)}"
        )
    if not inps:
        raise RuntimeError("ATV received no calibration samples")

    cosine_distances = []
    token_counts = []
    for sample_index, (
        layer_input,
        layer_output,
        image_mask,
        token_attention_mask,
    ) in enumerate(
        zip(inps, outs, image_masks, token_attention_masks)
    ):
        input_tokens, flat_mask = _atv_flatten_hidden_and_mask(
            layer_input, image_mask, f"selection input sample {sample_index}"
        )
        output_tokens, output_mask = _atv_flatten_hidden_and_mask(
            layer_output, image_mask, f"selection output sample {sample_index}"
        )
        if input_tokens.shape != output_tokens.shape:
            raise RuntimeError(
                f"ATV layer input/output mismatch for sample {sample_index}: "
                f"{tuple(input_tokens.shape)} vs {tuple(output_tokens.shape)}"
            )
        if not torch.equal(flat_mask, output_mask):
            raise RuntimeError(
                f"ATV input/output masks differ for sample {sample_index}"
            )

        valid_mask = _atv_flatten_attention_mask(
            token_attention_mask,
            input_tokens.shape[0],
            input_tokens.device,
            f"selection sample {sample_index}",
        )
        if (flat_mask & ~valid_mask).any():
            raise RuntimeError(
                f"ATV visual-token mask includes padding in sample {sample_index}"
            )
        valid_visual_mask = flat_mask & valid_mask
        valid_text_mask = ~flat_mask & valid_mask
        if not valid_visual_mask.any():
            raise RuntimeError(
                f"ATV requires at least one valid visual token in sample "
                f"{sample_index}"
            )
        if not valid_text_mask.any():
            raise RuntimeError(
                f"ATV requires at least one valid text token in sample "
                f"{sample_index}"
            )

        visual_input = input_tokens[valid_visual_mask]
        visual_output = output_tokens[valid_visual_mask]
        distance = 1 - F.cosine_similarity(
            visual_input, visual_output, dim=-1
        )
        if not torch.isfinite(distance).all():
            raise RuntimeError(
                f"ATV cosine distances are non-finite for sample {sample_index}"
            )
        cosine_distances.append(distance)
        token_counts.append(
            {
                "text_tokens": int(valid_text_mask.sum().item()),
                "visual_tokens": int(valid_visual_mask.sum().item()),
                "padding_tokens": int((~valid_mask).sum().item()),
            }
        )

    mean_cosine_distance = torch.cat(cosine_distances).mean().item()
    if not math.isfinite(mean_cosine_distance):
        raise RuntimeError("ATV mean visual-token cosine distance is non-finite")

    selection_scale = min(1, float(alpha) * mean_cosine_distance)
    selected_indices = []
    selected_counts = []
    for sample_index, (distance, counts) in enumerate(
        zip(cosine_distances, token_counts)
    ):
        k = round(selection_scale * counts["text_tokens"])
        k = min(counts["visual_tokens"], k)
        if k < 0:
            raise RuntimeError(
                f"ATV computed a negative k={k} for sample {sample_index}"
            )
        indices = torch.topk(distance, k=k).indices.sort().values
        selected_indices.append(indices)
        selected_counts.append(int(k))

    statistics = {
        "mode": "multimodal_atv",
        "mean_cosine_distance": float(mean_cosine_distance),
        "selection_scale": float(selection_scale),
        "text_tokens": [counts["text_tokens"] for counts in token_counts],
        "visual_tokens": [counts["visual_tokens"] for counts in token_counts],
        "padding_tokens": [counts["padding_tokens"] for counts in token_counts],
        "selected_visual_tokens": selected_counts,
    }
    return selected_indices, statistics


def compute_atv_text_only_selection(
    inps,
    image_masks,
    token_attention_masks,
):
    """Build the explicit zero-visual-token degeneration of ATV.

    Visual cosine distance and alpha-based top-k selection are undefined when
    no visual tokens exist.  This mode therefore retains every valid language
    token, selects exactly zero visual tokens, and reports the visual-selection
    quantities as not applicable instead of fabricating zero distances.
    """
    if not (
        len(inps) == len(image_masks) == len(token_attention_masks)
    ):
        raise RuntimeError(
            "Text-only ATV input/image-mask/attention-mask sample counts must "
            f"match: {len(inps)}, {len(image_masks)}, "
            f"{len(token_attention_masks)}"
        )
    if not inps:
        raise RuntimeError("Text-only ATV received no calibration samples")

    selected_indices = []
    text_counts = []
    padding_counts = []
    for sample_index, (
        layer_input,
        image_mask,
        token_attention_mask,
    ) in enumerate(zip(inps, image_masks, token_attention_masks)):
        input_tokens, flat_image_mask = _atv_flatten_hidden_and_mask(
            layer_input,
            image_mask,
            f"text-only selection sample {sample_index}",
            allow_no_visual=True,
        )
        if flat_image_mask.any():
            raise RuntimeError(
                "Text-only ATV requires an all-false visual-token mask; "
                f"sample {sample_index} contains "
                f"{int(flat_image_mask.sum().item())} visual tokens"
            )
        valid_mask = _atv_flatten_attention_mask(
            token_attention_mask,
            input_tokens.shape[0],
            input_tokens.device,
            f"text-only selection sample {sample_index}",
        )
        text_counts.append(int(valid_mask.sum().item()))
        padding_counts.append(int((~valid_mask).sum().item()))
        selected_indices.append(
            torch.empty(0, dtype=torch.long, device=input_tokens.device)
        )

    return selected_indices, {
        "mode": "text_only_zero_visual",
        "mean_cosine_distance": None,
        "selection_scale": None,
        "text_tokens": text_counts,
        "visual_tokens": [0] * len(inps),
        "padding_tokens": padding_counts,
        "selected_visual_tokens": [0] * len(inps),
    }


class WrappedATV:
    """ATV activation statistics: all text plus selected visual tokens."""

    def __init__(
        self,
        layer,
        layer_id=0,
        layer_name="none",
        calibration_mode="multimodal",
    ):
        if calibration_mode not in ("multimodal", "text_only"):
            raise ValueError(
                f"Unsupported ATV calibration mode: {calibration_mode!r}"
            )
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0
        self.layer_id = layer_id
        self.layer_name = layer_name
        self.calibration_mode = calibration_mode

    def add_batch(
        self,
        inp,
        out,
        image_mask=None,
        score=None,
        selected_idxs=None,
        token_attention_mask=None,
    ):
        del out, score
        if selected_idxs is None:
            raise RuntimeError("ATV selected visual-token indices are missing")

        inp, image_mask = _atv_flatten_hidden_and_mask(
            inp,
            image_mask,
            f"activation hook {self.layer_name}",
            allow_no_visual=self.calibration_mode == "text_only",
        )
        valid_mask = _atv_flatten_attention_mask(
            token_attention_mask,
            inp.shape[0],
            inp.device,
            f"activation hook {self.layer_name}",
        )
        if (image_mask & ~valid_mask).any():
            raise RuntimeError(
                f"ATV visual-token mask includes padding in activation hook "
                f"{self.layer_name}"
            )
        selected_idxs = selected_idxs.to(device=inp.device, dtype=torch.long)
        visual_tokens = inp[image_mask & valid_mask]
        if selected_idxs.ndim != 1:
            raise RuntimeError(
                "ATV selected visual-token indices must be one-dimensional, "
                f"got shape={tuple(selected_idxs.shape)}"
            )
        if self.calibration_mode == "text_only":
            if image_mask.any():
                raise RuntimeError(
                    "Text-only ATV activation hook received visual tokens"
                )
            if selected_idxs.numel():
                raise RuntimeError(
                    "Text-only ATV must select exactly zero visual tokens"
                )
        if selected_idxs.numel() and (
            selected_idxs.min().item() < 0
            or selected_idxs.max().item() >= visual_tokens.shape[0]
        ):
            raise RuntimeError(
                f"ATV selected visual-token index is out of bounds for "
                f"{visual_tokens.shape[0]} visual tokens"
            )

        text_tokens = inp[~image_mask & valid_mask]
        if not text_tokens.numel():
            raise RuntimeError(
                f"ATV activation hook {self.layer_name} has no valid text tokens"
            )
        selected_visual_tokens = visual_tokens[selected_idxs]
        inp = torch.cat((text_tokens, selected_visual_tokens), dim=0)
        if isinstance(self.layer, nn.Linear):
            inp = inp.t()

        # The official ATV implementation averages one activation statistic
        # per calibration example, independent of the number of kept tokens.
        tmp = 1
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


class AdaptiveMultimodalInputActivation:
    """
    This class wraps a GPT layer for specific operations.
    """
    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0
        self.layer_id = layer_id 
        self.layer_name = layer_name
    
    def gaussian_rbf(self, X, Y, sigma=1.0):
        X_norm = (X ** 2).sum(dim=1).view(-1,1)
        Y_norm = (Y ** 2).sum(dim=1).view(1,-1)
        pairwise_dists = X_norm + Y_norm - 2.0 * torch.mm(X, Y.T)

        K = torch.exp(-pairwise_dists / (2 * sigma ** 2))
        return K

    def cos_pairwise_density(self, embeddings, image_mask):
        """Mean cosine similarity over modality pairs that actually exist.

        The published two-modality path remains the three-term average.  For
        pure-text calibration only the language-language term is defined, so
        this is the strict single-modality reduction instead of treating the
        absent visual terms as zero similarity.
        """
        if image_mask is None:
            raise RuntimeError("AMIA requires a modality mask.")
        image_mask = image_mask.to(embeddings.device, dtype=torch.bool).reshape(-1)
        if image_mask.numel() != embeddings.shape[0]:
            raise RuntimeError(
                "AMIA modality mask/token mismatch: "
                f"{image_mask.numel()} vs {embeddings.shape[0]}."
            )
        v_embeddings = embeddings[image_mask]
        l_embeddings = embeddings[~image_mask]

        def positive_pair_mean(tokens):
            similarities = torch.mm(tokens, tokens.T).triu(diagonal=1)
            values = similarities[similarities > 0]
            return values.mean().item() if values.numel() else 0.0

        terms = []
        if v_embeddings.shape[0] >= 2:
            terms.append(positive_pair_mean(v_embeddings))
        if l_embeddings.shape[0] >= 2:
            terms.append(positive_pair_mean(l_embeddings))
        if v_embeddings.shape[0] >= 1 and l_embeddings.shape[0] >= 1:
            terms.append(torch.mm(v_embeddings, l_embeddings.T).mean().item())
        if not terms:
            raise RuntimeError(
                "AMIA density is undefined because fewer than two usable tokens "
                "are available."
            )
        density = sum(terms) / len(terms)
        if not math.isfinite(density):
            raise RuntimeError(f"AMIA density is non-finite: {density}.")
        return min(1.0, max(0.0, density))

    def add_batch(
        self,
        inp,
        out,
        image_mask=None,
        score=None,
        attention_mask=None,
    ):
        if out.ndim == 3:
            if out.shape[0] != 1:
                raise RuntimeError(
                    "AMIA requires calibration batch_size=1, got output "
                    f"shape={tuple(out.shape)}."
                )
            out = out[0]
        elif out.ndim != 2:
            raise RuntimeError(
                "AMIA expects [1, seq, hidden] or [seq, hidden] output, "
                f"got shape={tuple(out.shape)}."
            )

        if inp.ndim == 2:
            inp = inp.unsqueeze(0)
        if inp.ndim != 3 or inp.shape[0] != 1:
            raise RuntimeError(
                "AMIA requires one input sample, got "
                f"shape={tuple(inp.shape)}."
            )

        if image_mask is None:
            raise RuntimeError("AMIA requires a modality mask.")
        image_mask = image_mask.to(out.device, dtype=torch.bool).reshape(-1)
        if image_mask.numel() != out.shape[0]:
            raise RuntimeError(
                "AMIA modality mask/token mismatch: "
                f"{image_mask.numel()} vs {out.shape[0]}."
            )
        if attention_mask is None:
            valid_mask = torch.ones_like(image_mask)
        else:
            valid_mask = attention_mask.to(
                out.device, dtype=torch.bool
            ).reshape(-1)
            if valid_mask.numel() != out.shape[0]:
                raise RuntimeError(
                    "AMIA attention mask/token mismatch: "
                    f"{valid_mask.numel()} vs {out.shape[0]}."
                )
        if not valid_mask.any():
            raise RuntimeError("AMIA received an all-padding sample.")

        if score is not None:
            score = score.to(out.device, dtype=torch.float32).reshape(-1)
            if score.numel() != out.shape[0]:
                raise RuntimeError(
                    "AMIA attention score/token mismatch: "
                    f"{score.numel()} vs {out.shape[0]}."
                )
            score = score[valid_mask]

        out = F.normalize(out[valid_mask], dim=-1)
        valid_image_mask = image_mask[valid_mask]
        # Compute density
        density = self.cos_pairwise_density(
            out, image_mask=valid_image_mask
        )

        # Initialize graph
        distances = 1 - torch.mm(out, out.T)
        distances = distances.clamp_min(0)

        num_tokens = out.shape[0]
        num_neigh = min(3, num_tokens - 1)
        if num_neigh < 1:
            score_mask = torch.ones(num_tokens, dtype=torch.bool, device=out.device)
            selected_indices = {0}
        else:
            if score is None:
                raise RuntimeError(
                    "AMIA requires one causal-attention score per input token."
                )
            score = torch.nan_to_num(
                score,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if score.numel() != num_tokens:
                raise RuntimeError(
                    "AMIA attention score/token mismatch: "
                    f"{score.numel()} vs {num_tokens}."
                )
            knn_indices = torch.topk(
                distances, k=num_neigh + 1, largest=False
            ).indices[:, 1:]
            # forward message pass
            neigh_dist = (
                torch.exp(-torch.gather(distances, dim=1, index=knn_indices))
                * score[knn_indices]
            )
            graph_score = score + neigh_dist.sum(dim=-1)

            K = self.gaussian_rbf(out, out)
            selected_indices = set()
            threshold = math.sqrt(max(0.0, 1.0 - density)) * 0.1
            while len(selected_indices) < num_tokens:
                available = torch.ones(
                    num_tokens, dtype=torch.bool, device=out.device
                )
                if selected_indices:
                    available[
                        torch.tensor(
                            sorted(selected_indices),
                            dtype=torch.long,
                            device=out.device,
                        )
                    ] = False
                selected = torch.argmax(
                    graph_score.masked_fill(~available, -torch.inf)
                )
                neighbors = knn_indices[selected]
                graph_score[neighbors] = graph_score[neighbors] - torch.exp(
                    -distances[selected, neighbors] * 0.2
                ) * torch.maximum(
                    graph_score[selected], torch.zeros_like(graph_score[selected])
                )
                selected_indices.add(selected.item())

                selected_tensor = torch.tensor(
                    sorted(selected_indices), dtype=torch.long, device=out.device
                )
                graph_score[selected_tensor] = torch.min(graph_score) - 1

                K_XX = K.mean()
                K_XY = K[:, selected_tensor].mean()
                K_YY = K[selected_tensor, :][:, selected_tensor].mean()
                MMD2 = K_XX + K_YY - 2 * K_XY
                if not torch.isfinite(MMD2):
                    raise RuntimeError("AMIA MMD became non-finite.")
                if MMD2.item() <= threshold + 1e-8:
                    break

            score_mask = torch.zeros(
                num_tokens, dtype=torch.bool, device=out.device
            )
            score_mask[
                torch.tensor(
                    sorted(selected_indices), dtype=torch.long, device=out.device
                )
            ] = True

        inp = inp[0, valid_mask, :][score_mask]
        inp = inp.t()
        # Since we don't zero-pad the endding tokens
        tmp = inp.shape[1]
        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples


class LLaMALayerWandaPruner(LayerWiseBasePruner):
    pruner_name = "llama_wanda_pruner"
    def __init__(
        self,
        model,
        data_loader,
        prune_spec=None,
        importance_scores_cache=None,
        keep_indices_or_masks_cache=None,
        is_strct_pruning=False,
        num_samples=128,
        is_global=False,
        model_prefix="t5_model",
        sparsity_ratio_granularity=None,
        max_sparsity_per_layer=0.8,
        score_method="obd_avg",
        num_data_first_stage=128,
        num_noise=1,
        sparsity_dict=None,
        noise_eps=1e-3,
        prune_per_model=False,
        prune_n=0,
        prune_m=0,
        **kwargs,
    ):
        super().__init__(
            model=model,
            data_loader=data_loader,
            prune_spec=prune_spec,
            is_strct_pruning=is_strct_pruning,
            importance_scores_cache=importance_scores_cache,
            keep_indices_or_masks_cache=keep_indices_or_masks_cache,
            is_global=is_global,
            num_samples=num_samples,
            model_prefix=model_prefix,
            sparsity_ratio_granularity=sparsity_ratio_granularity,
            max_sparsity_per_layer=max_sparsity_per_layer,
            score_method=score_method,
            num_data_first_stage=num_data_first_stage,
            num_noise=num_noise,
            sparsity_dict=sparsity_dict,
            noise_eps=noise_eps,
            prune_per_model=prune_per_model,
            prune_n=prune_n,
            prune_m=prune_m,
        )
                
        self.ignore_layers = [] # not used but may be used in the future
        for k in self.model_stem.state_dict():
            # don't prune embedding layers and lm_head
            if any(sub_n in k for sub_n in ["shared", "embed_tokens", "lm_head", "layer_norm"]):
                self.ignore_layers.append(k)

    def reweighting_after_pruning(self, original_weights, keep_masks):
        raise NotImplementedError

    def read_cache(self, cache_file):
        raise NotImplementedError

    @print_time
    def create_pruned_arch(self, transformer, prune_spec):
        side_config = deepcopy(transformer.config)

        num_layers, res_keep_ratio, attn_keep_ratio, ffn_keep_ratio = self.convert_spec_to_list(prune_spec)
        
        side_config.num_decoder_layers = num_layers
        side_config.num_layers = num_layers

        # unstructural
        side_config.d_model = side_config.d_model
        side_config.d_ff = side_config.d_ff
        side_config.d_kv = side_config.d_kv
            
        pruned_transformer = transformer.__class__(side_config)

        return pruned_transformer
    
    def fill_missing_scores(self, transformer, scores):
        # some weights might not have gradients because they share weights with others
        # so we need to manually assign their gradients
        device = scores[list(scores.keys())[0]].device
        
        for k, v in transformer.state_dict().items():
            if k.startswith("t5_model"):
                if k not in scores: # those are shared embeddings
                    print(f"scores doesn't have {k}. Use shared.weight for it.")
                    scores[k] = scores["t5_model.shared.weight"]

        return scores
    
    def check_sparsity(self, model, module_to_process="encoder.block"):
        use_cache = getattr(model, self.model_prefix).config.use_cache 
        getattr(model, self.model_prefix).config.use_cache = False 

        layers = get_module_recursive(model, module_to_process)
        count = 0 
        total_params = 0
        for i in range(len(layers)):
            layer = layers[i]
            subset = find_layers(layer)

            sub_count = 0
            sub_params = 0
            for name in subset:
                W = subset[name].weight.data
                count += (W==0).sum().item()
                total_params += W.numel()

                sub_count += (W==0).sum().item()
                sub_params += W.numel()

        getattr(model, self.model_prefix).config.use_cache = use_cache 
        return float(count)/total_params 
    
    # def forward_to_cache(self, model, batch):
    #     return model(batch)
    
    def prepare_calibration_input_encoder(self, model, dataloader, model_prefix, n_samples, module_to_process="encoder.block"):
        use_cache = getattr(model, model_prefix).config.use_cache
        getattr(model, model_prefix).config.use_cache = False
        # layers = model.encoder.block
        layers = get_module_recursive(model, module_to_process)

        dtype = next(iter(model.parameters())).dtype
        # inps = torch.zeros((2, max_txt_len, getattr(model, self.model_prefix).config.d_model), dtype=dtype, device=device)
        inps = []
        # TODO: make this max_leng to make zero-padding
        
        caches = []
        keys_to_cache = [
            "attention_mask", "position_ids", "cache_position",
        ]
        image_masks = []
        token_attention_masks = []
        atv_calibration_mode = getattr(
            self, "atv_calibration_mode", "multimodal"
        )
        atv_text_only = (
            getattr(self, "token_selection", None) == "atv"
            and atv_calibration_mode == "text_only"
        )
            
        class Catcher(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module
                
            def forward(self, inp, **kwargs):
                inps.append(inp)                
                cache = {}
                for k in keys_to_cache:
                    cache[k] = kwargs.get(k)
                caches.append(cache)
                raise _CalibrationCatcherExit

        original_layer = layers[0]
        layers[0] = Catcher(original_layer)
        total_samples = 0
        try:
            for i, batch in enumerate(dataloader):
                if total_samples >= n_samples:
                    break
                has_visual_inputs = "images" in batch
                if atv_text_only and has_visual_inputs:
                    raise RuntimeError(
                        "Text-only ATV received image tensors. Set "
                        "--calibration_modality text and remove image/video "
                        "fields and <image> placeholders from calibration data."
                    )
                if has_visual_inputs:
                    batch["images"] = [
                        item.to(
                            dtype=torch.float16,
                            device="cuda",
                            non_blocking=True,
                        )
                        for item in batch["images"]
                    ]
                batch["input_ids"] = batch["input_ids"].to(
                    device="cuda", non_blocking=True
                )
                batch["labels"] = batch["labels"].to(
                    device="cuda", non_blocking=True
                )
                batch["attention_mask"] = batch["attention_mask"].to(
                    device="cuda", non_blocking=True
                )
                source_attention_mask = batch["attention_mask"].detach().bool()
                total_samples += len(batch["input_ids"])

                model.temp_label = None
                model.temp_attention_mask = None
                try:
                    self.forward_to_cache(model, batch)
                except _CalibrationCatcherExit:
                    expected_shape = tuple(inps[-1].shape[:2])
                    if not has_visual_inputs:
                        # With images=None, the decoder sequence is identical
                        # to the tokenized input sequence.  Build the induced
                        # all-language modality explicitly for Text-AMIA,
                        # Text-DAS, and the ATV text ablation.  Do not trust a
                        # temp_label that may be stale from an earlier visual
                        # forward.
                        if tuple(source_attention_mask.shape) != expected_shape:
                            raise RuntimeError(
                                "Text-only attention-mask/hidden-state "
                                f"mismatch: {tuple(source_attention_mask.shape)} "
                                f"vs {expected_shape}."
                            )
                        mask = torch.zeros(
                            expected_shape,
                            dtype=torch.bool,
                            device=inps[-1].device,
                        )
                        token_attention_mask = source_attention_mask
                    else:
                        mask = model.temp_label
                        token_attention_mask = getattr(
                            model, "temp_attention_mask", None
                        )
                        if mask is None:
                            raise RuntimeError(
                                "Calibration forward did not expose a modality "
                                "mask."
                            )
                    if tuple(mask.shape) != expected_shape:
                        raise RuntimeError(
                            "Calibration modality mask/hidden-state mismatch: "
                            f"{tuple(mask.shape)} vs {expected_shape}."
                        )
                    if token_attention_mask is None:
                        raise RuntimeError(
                            "Calibration forward did not expose an aligned "
                            "padding attention mask."
                        )
                    if tuple(token_attention_mask.shape) != expected_shape:
                        raise RuntimeError(
                            "Calibration attention mask/hidden-state mismatch: "
                            f"{tuple(token_attention_mask.shape)} vs "
                            f"{expected_shape}."
                        )
                    if not token_attention_mask.bool().any():
                        raise RuntimeError(
                            "Calibration sample contains no valid non-padding "
                            "tokens."
                        )
                    image_masks.append(mask.detach().bool())
                    token_attention_masks.append(
                        token_attention_mask.detach().bool()
                    )
        finally:
            layers[0] = original_layer
            getattr(model, model_prefix).config.use_cache = use_cache

        outs = [None] * len(inps)

        return inps, outs, caches, image_masks, token_attention_masks

    @print_time
    def _prune(self, model, dataloader, model_prefix, module_to_process="encoder.block", n_samples=128, sparsity_ratio=0.5, token_selection='naive'):
        use_cache = getattr(model, model_prefix).config.use_cache 
        getattr(model, model_prefix).config.use_cache = False 

        with torch.no_grad():
            (
                inps,
                outs,
                caches,
                image_masks,
                token_attention_masks,
            ) = self.prepare_calibration_input_encoder(
                model,
                dataloader,
                model_prefix,
                n_samples,
                module_to_process,
            )

        n_samples = min(n_samples, len(inps))
        layers = get_module_recursive(model, module_to_process)

        for i in range(len(layers)):
            layer = layers[i]
            subset = find_layers(layer)

            scores = [None] * len(inps)
            selected_idxs = [None] * len(inps)

            # Casual Attention map calculation
            if token_selection == 'amia':
                for j in range(n_samples):
                    with torch.no_grad():
                        hid_state = layer.input_layernorm(inps[j])
                        bsz, q_len, _ = hid_state.size()
                        if bsz != 1:
                            raise RuntimeError(
                                f"AMIA requires calibration batch_size=1, got {bsz}"
                            )

                        q_state = layer.self_attn.q_proj(hid_state)
                        k_state = layer.self_attn.k_proj(hid_state)
                        v_state = layer.self_attn.v_proj(hid_state)
                        valid_token_mask = token_attention_masks[j].to(
                            hid_state.device, dtype=torch.bool
                        ).reshape(-1)
                        if valid_token_mask.numel() != q_len:
                            raise RuntimeError(
                                "AMIA attention mask/token mismatch: "
                                f"{valid_token_mask.numel()} vs {q_len}."
                            )
                        valid_query_indices = torch.where(valid_token_mask)[0]
                        if valid_query_indices.numel() == 0:
                            raise RuntimeError(
                                "AMIA received an all-padding calibration sample."
                            )
                        last_valid_query = int(valid_query_indices[-1].item())

                        q_state = q_state.view(bsz, q_len, layer.self_attn.num_heads, layer.self_attn.head_dim).transpose(1, 2)
                        k_state = k_state.view(bsz, q_len, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim).transpose(1, 2)
                        v_state = v_state.view(bsz, q_len, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim).transpose(1, 2)

                        if "llama" in model.config.model_type:
                            cos, sin = layer.self_attn.rotary_emb(v_state, caches[j]['position_ids'])
                            q_state, k_state = apply_rotary_pos_emb_llama(q_state, k_state, cos, sin)
                            k_state = repeat_kv_llama(k_state, layer.self_attn.num_key_value_groups)
                            v_state = repeat_kv_llama(v_state, layer.self_attn.num_key_value_groups)

                        elif "qwen" in model.config.model_type:
                            kv_seq_len = k_state.shape[-2]
                            cos, sin = layer.self_attn.rotary_emb(v_state, seq_len=kv_seq_len)
                            q_state, k_state = apply_rotary_pos_emb_qwen(q_state, k_state, cos, sin, caches[j]['position_ids'])                 
                            k_state = repeat_kv_qwen(k_state, layer.self_attn.num_key_value_groups)
                            v_state = repeat_kv_qwen(v_state, layer.self_attn.num_key_value_groups)
                        
                        else:
                            raise ValueError(f"Attention not defined for {model.config.model_type}")

                        attn_weights = torch.matmul(q_state, k_state.transpose(2, 3)) / math.sqrt(layer.self_attn.head_dim)
                        
                        def update_causal_mask(attention_mask, input_tensor, cache_position):
                            dtype, device = input_tensor.dtype, input_tensor.device

                            sequence_length = input_tensor.shape[1]
                            target_length = attention_mask.shape[-1]
                            
                            min_dtype = torch.finfo(dtype).min

                            causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
                            causal_mask = torch.triu(causal_mask, diagonal=1)
                            causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1,1)
                            causal_mask = causal_mask[None, None, :, :].expand(input_tensor.shape[0], 1, -1, -1)
                            
                            causal_mask = causal_mask.clone()
                            mask_length = attention_mask.shape[-1]
                            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
                            padding_mask = padding_mask == 0
                            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                                padding_mask, min_dtype
                            )

                            return causal_mask

                        # Causal mask
                        if model.config._attn_implementation in ['flash_attention_2', 'sdpa']:
                            temp = model.config._attn_implementation
                            try:
                                model.config._attn_implementation = 'eager'
                                attention_mask = token_attention_masks[j].to(
                                    hid_state.device, dtype=torch.bool
                                )
                                causal_mask = update_causal_mask(
                                    attention_mask,
                                    hid_state,
                                    caches[j]['cache_position'],
                                )
                            finally:
                                model.config._attn_implementation = temp
                        else:
                            causal_mask = caches[j]['attention_mask']

                        if causal_mask is not None:
                            causal_mask = causal_mask[:, :, :, : k_state.shape[-2]]
                            attn_weights = attn_weights + causal_mask
                        
                        # upcast attention to fp32 when applying softmax activation
                        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q_state.dtype)
                        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
                        # LLaVA is causal: use the final valid query position
                        # (the one that has observed the whole valid prefix),
                        # average over heads, and make padding keys contribute
                        # exactly zero.  Avoid squeeze(), which is unsafe for
                        # singleton dimensions and batch sizes.
                        scores[j] = attn_weights[
                            0, :, last_valid_query, :
                        ].mean(dim=0)
                        scores[j] = scores[j].masked_fill(
                            ~valid_token_mask, 0
                        )
                        if scores[j].ndim != 1 or scores[j].numel() != q_len:
                            raise RuntimeError(
                                "AMIA attention score must contain one value per "
                                f"input token, got shape={tuple(scores[j].shape)} "
                                f"for q_len={q_len}"
                            )
                        if image_masks[j] is None or image_masks[j].shape[-1] != q_len:
                            mask_shape = (
                                None
                                if image_masks[j] is None
                                else tuple(image_masks[j].shape)
                            )
                            raise RuntimeError(
                                "AMIA image mask must align with the input token "
                                f"sequence, got shape={mask_shape} for q_len={q_len}"
                            )

            if token_selection == 'atv':
                if getattr(
                    self, "atv_calibration_mode", "multimodal"
                ) == "text_only":
                    selected_for_samples, layer_statistics = (
                        compute_atv_text_only_selection(
                            inps[:n_samples],
                            image_masks[:n_samples],
                            token_attention_masks[:n_samples],
                        )
                    )
                else:
                    for j in range(n_samples):
                        with torch.no_grad():
                            outs[j] = layer(inps[j], **caches[j])[0]
                    selected_for_samples, layer_statistics = (
                        compute_atv_visual_token_selection(
                            inps[:n_samples],
                            outs[:n_samples],
                            image_masks[:n_samples],
                            self.atv_alpha,
                            token_attention_masks=(
                                token_attention_masks[:n_samples]
                            ),
                        )
                    )
                selected_idxs[:n_samples] = selected_for_samples
                layer_statistics["layer"] = i
                self.atv_layer_stats.append(layer_statistics)
                if layer_statistics["mode"] == "text_only_zero_visual":
                    print(
                        f"ATV layer {i}: mode=text_only_zero_visual, "
                        "mean_cosine_distance=N/A, selection_scale=N/A, "
                        f"valid_text_tokens={layer_statistics['text_tokens']}, "
                        "selected_visual_tokens="
                        f"{layer_statistics['selected_visual_tokens']}"
                    )
                else:
                    print(
                        f"ATV layer {i}: mean_cosine_distance="
                        f"{layer_statistics['mean_cosine_distance']:.8f}, "
                        f"selection_scale="
                        f"{layer_statistics['selection_scale']:.8f}, "
                        f"selected_visual_tokens="
                        f"{layer_statistics['selected_visual_tokens']}"
                    )

            wrapped_layers = {}
            for name in subset:
                if token_selection == 'naive':
                    wrapped_layers[name] = WrappedGPT(subset[name])
                elif token_selection == 'amia':
                    wrapped_layers[name] = AdaptiveMultimodalInputActivation(subset[name])
                elif token_selection == 'atv':
                    wrapped_layers[name] = WrappedATV(
                        subset[name],
                        layer_id=i,
                        layer_name=name,
                        calibration_mode=getattr(
                            self, "atv_calibration_mode", "multimodal"
                        ),
                    )
                else:
                    raise ValueError(f"token_selection {token_selection} not defined")

            def add_batch(name):
                def tmp(_, inp, out):
                    if token_selection == 'atv':
                        wrapped_layers[name].add_batch(
                            inp[0].data,
                            out.data,
                            image_mask=image_masks[j],
                            selected_idxs=selected_idxs[j],
                            token_attention_mask=token_attention_masks[j],
                        )
                    elif token_selection == 'amia':
                        wrapped_layers[name].add_batch(
                            inp[0].data,
                            out.data,
                            image_mask=image_masks[j],
                            score=scores[j],
                            attention_mask=token_attention_masks[j],
                        )
                    else:
                        # Keep the naive path identical to the original Wanda
                        # activation statistic: accumulate every input token.
                        # WrappedGPT deliberately has no attention_mask keyword.
                        wrapped_layers[name].add_batch(
                            inp[0].data,
                            out.data,
                        )
                return tmp

            handles = []
            for name in wrapped_layers:
                handles.append(subset[name].register_forward_hook(add_batch(name)))

            try:
                for j in tqdm(range(n_samples)):
                    with torch.no_grad():
                        outs[j] = layer(inps[j], **caches[j])[0]
            finally:
                for h in handles:
                    h.remove()

            for name in subset:
                W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

                setattr(subset[name].weight, "importance_score", W_metric.cpu().abs().mean().item())
                
                W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
                if self.prune_n != 0:
                    # structured n:m sparsity
                    print(f"pruning {model_prefix} layer {i} {name} at structured {self.prune_n}:{self.prune_m} sparsity")
                    for ii in range(W_metric.shape[1]):
                        if ii % self.prune_m == 0:
                            tmp = W_metric[:,ii:(ii+self.prune_m)].float()
                            W_mask.scatter_(1,ii+torch.topk(tmp, self.prune_n, dim=1, largest=False)[1], True)
                else:
                    # unstructured pruning
                    sort_res = torch.sort(W_metric, dim=-1, stable=True)
                    sparsity_key = f"{module_to_process}.{i}.{name}.weight"
                    print(f"pruning {model_prefix} layer {i} {name} at unstructured {sparsity_ratio[sparsity_key]} sparsity")

                    indices = sort_res[1][:,:int(W_metric.shape[1] * sparsity_ratio[sparsity_key])]
                    W_mask.scatter_(1, indices, True)

                setattr(subset[name], "mask", ~W_mask.bool())
                subset[name].weight.data[W_mask] = 0  ## set weights to zero `

            for j in range(n_samples):
                with torch.no_grad():
                    outs[j] = layer(inps[j], **caches[j])[0]
            inps, outs = outs, inps
                
        getattr(model, model_prefix).config.use_cache = use_cache 
        if token_selection == 'atv':
            zero_parameters = 0
            total_parameters = 0
            for layer in layers:
                for submodule in find_layers(layer).values():
                    weights = submodule.weight.data
                    zero_parameters += int((weights == 0).sum().item())
                    total_parameters += weights.numel()
            self.atv_achieved_llm_sparsity = (
                float(zero_parameters) / total_parameters
                if total_parameters
                else 0.0
            )
        # del inps, outs, caches 
        torch.cuda.empty_cache()
        gc.collect()
        
        return model
        
    @print_time
    def prune(self, importance_scores=None, keep_indices_or_masks=None):

        dtype_record, requires_grad_record, device = self.model_setup_and_record_attributes(self.model)
        if self.prune_spec is None:
            return self.model, None

        _, keep_ratio, _, _ = self.convert_spec_to_list(self.prune_spec)
        
        sparsity_ratio = 1 - keep_ratio
        
        sparsity_dict = self.get_sparsity(
            sparsity_ratio,
            sparsity_ratio_granularity=self.sparsity_ratio_granularity
        )
        
        self.model = self._prune(
            self.model, self.data_loader, device, 
            model_prefix=self.model_prefix,
            module_to_process=f"{self.model_prefix}.encoder.block",
            n_samples=self.num_samples, sparsity_ratio=sparsity_dict,
        )
        # let the pruned model has the original
        self.model_reset(self.model, dtype_record, requires_grad_record, device)
        
        return self.model, sparsity_dict


class VITLayerWandaPruner(LayerWiseBasePruner):
    pruner_name = "vit_wanda_pruner"
    def __init__(
        self,
        model,
        data_loader,
        prune_spec=None,
        importance_scores_cache=None,
        keep_indices_or_masks_cache=None,
        is_strct_pruning=False,
        num_samples=128,
        is_global=False,
        model_prefix="visual",
        sparsity_ratio_granularity=None,
        max_sparsity_per_layer=0.8,
        score_method="obd_avg",
        num_data_first_stage=128,
        num_noise=1,
        sparsity_dict=None,
        noise_eps=1e-3,
        prune_per_model=False,
        prune_n=0,
        prune_m=0,
        **kwargs,
    ):
        super().__init__(
            model=model,
            data_loader=data_loader,
            prune_spec=prune_spec,
            is_strct_pruning=is_strct_pruning,
            importance_scores_cache=importance_scores_cache,
            keep_indices_or_masks_cache=keep_indices_or_masks_cache,
            is_global=is_global,
            num_samples=num_samples,
            model_prefix=model_prefix,
            sparsity_ratio_granularity=sparsity_ratio_granularity,
            max_sparsity_per_layer=max_sparsity_per_layer,
            score_method=score_method,
            num_data_first_stage=num_data_first_stage,
            num_noise=num_noise,
            sparsity_dict=sparsity_dict,
            noise_eps=noise_eps,
            prune_per_model=prune_per_model,
            prune_n=prune_n,
            prune_m=prune_m,
        )
                
        self.ignore_layers = []
        
        for k in self.model_stem.state_dict():
            # don't prune embedding layers and output layers
            if any(sub_n in k for sub_n in ["cls_token", "pos_embed", "patch_embed", "norm"]):
                self.ignore_layers.append(k)

    def reweighting_after_pruning(self, original_weights, keep_masks):
        raise NotImplementedError

    def read_cache(self, cache_file):
        raise NotImplementedError

    @print_time
    def create_pruned_arch(self, vit, vit_prune_spec):
        num_layers, res_keep_ratio, attn_keep_ratio, ffn_keep_ratio = self.convert_spec_to_list(vit_prune_spec)
        
        if self.is_strct_pruning:
            pruned_vit = vit.__class__(
                img_size=vit.img_size,
                patch_size=vit.patch_size,
                use_mean_pooling=False,
                embed_dim=int(vit.embed_dim * res_keep_ratio),
                attn_dim=int(vit.attn_dim * attn_keep_ratio),
                depth=num_layers,
                num_heads=vit.num_heads,
                num_classes=vit.num_classes,
                mlp_ratio=vit.mlp_ratio * ffn_keep_ratio,
                qkv_bias=True,
                drop_path_rate=vit.drop_path_rate,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                use_checkpoint=vit.use_checkpoint,
            )
        else:
            pruned_vit = vit.__class__(
                img_size=vit.img_size,
                patch_size=vit.patch_size,
                use_mean_pooling=False,
                embed_dim=vit.embed_dim,
                attn_dim=vit.attn_dim,
                depth=num_layers,
                num_heads=vit.num_heads,
                num_classes=vit.num_classes,
                mlp_ratio=vit.mlp_ratio,
                qkv_bias=True,
                drop_path_rate=vit.drop_path_rate,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                use_checkpoint=vit.use_checkpoint,
            )
        
        return pruned_vit
    
    def fill_missing_scores(self, transformer, scores):
        # some weights might not have gradients because they share weights with others
        # so we need to manually assign their gradients
        device = scores[list(scores.keys())[0]].device
        
        for k, v in transformer.state_dict().items():
            if k.startswith(self.model_prefix):
                if k not in scores: # those are shared embeddings
                    print(f"scores doesn't have {k}")

        return scores
    
    def check_sparsity(self, model, module_to_process="encoder.block"):
        layers = get_module_recursive(model, module_to_process)
        count = 0 
        total_params = 0
        for i in range(len(layers)):
            layer = layers[i]
            subset = find_layers(layer)

            sub_count = 0
            sub_params = 0
            for name in subset:
                W = subset[name].weight.data
                count += (W==0).sum().item()
                total_params += W.numel()

                sub_count += (W==0).sum().item()
                sub_params += W.numel()

        return float(count)/total_params 
    
    # def forward_to_cache(self, model, batch, ):
    #     return model.encode_image(batch["image"])
    
    def prepare_calibration_input_encoder(self, model, dataloader, model_prefix, n_samples, module_to_process="encoder.block"):
        layers = get_module_recursive(model, module_to_process)

        dtype = next(iter(model.parameters())).dtype
        inps = []        
        caches = []
        
        class Catcher(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module
                
            def forward(self, hidden_states, attention_mask, causal_attention_mask, output_attentions):
                inps.append(hidden_states)
                inps[-1].requires_grad = False
                
                cache = {}
                cache['attention_mask'] = attention_mask
                cache['causal_attention_mask'] = causal_attention_mask
                cache['output_attentions'] = output_attentions
                
                caches.append(cache)
                raise ValueError

        layers[0] = Catcher(layers[0])
        
        total_samples = 0
        for i, batch in enumerate(dataloader):
            batch['images'][0] = batch['images'][0].to(dtype=torch.float16, device='cuda', non_blocking=True)
            if total_samples >= n_samples:
                break
            total_samples += len(batch["images"])
            try:
                self.forward_to_cache(model, batch)
            except ValueError:
                pass 
        layers[0] = layers[0].module

        outs = [None] * len(inps)

        return inps, outs, caches
    
    @print_time
    def _prune(self, model, dataloader, model_prefix, module_to_process="encoder.block", n_samples=128, sparsity_ratio=0.5):
        with torch.no_grad():
            inps, outs, caches = self.prepare_calibration_input_encoder(model, dataloader, model_prefix, n_samples, module_to_process)

        n_samples = min(n_samples, len(inps))

        layers = get_module_recursive(model, module_to_process)
        for i in range(len(layers)):
            layer = layers[i]
            subset = find_layers(layer)

            wrapped_layers = {}
            for name in subset:
                wrapped_layers[name] = WrappedGPT(subset[name])

            def add_batch(name):
                def tmp(_, inp, out):
                    wrapped_layers[name].add_batch(inp[0].data, out.data)
                return tmp

            handles = []
            for name in wrapped_layers:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            # print(f"caches: {caches}")
            for j in range(n_samples):
                with torch.no_grad():
                    outs[j] = layer(inps[j], **caches[j])

            for h in handles:
                h.remove()

            for name in subset:
                # assert wrapped_layers[name].nsamples == len(inps) * inps[0].shape[0]
                W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

                setattr(subset[name].weight, "importance_score", W_metric.cpu().abs().mean().item())
                
                W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
                if self.prune_n != 0:
                    # structured n:m sparsity
                    print(f"pruning {model_prefix} layer {i} {name} at structured {self.prune_n}:{self.prune_m} sparsity")
                    for ii in range(W_metric.shape[1]):
                        if ii % self.prune_m == 0:
                            tmp = W_metric[:,ii:(ii+self.prune_m)].float()
                            W_mask.scatter_(1,ii+torch.topk(tmp, self.prune_n, dim=1, largest=False)[1], True)
                else:
                    # Match the original Wanda kernel: rank inputs
                    # independently for every output row, then prune exactly
                    # floor(columns * sparsity) weights in that row.
                    sparsity_key = f"{module_to_process}.{i}.{name}.weight"
                    print(f"pruning {model_prefix} layer {i} {name} at unstructured {sparsity_ratio[sparsity_key]} sparsity")
                    sort_res = torch.sort(W_metric, dim=-1, stable=True)
                    indices = sort_res[1][
                        :,
                        :int(
                            W_metric.shape[1]
                            * sparsity_ratio[sparsity_key]
                        ),
                    ]
                    W_mask.scatter_(1, indices, True)
                    
                setattr(subset[name], "mask", ~W_mask.bool())
                subset[name].weight.data[W_mask] = 0  ## set weights to zero 

            for j in range(n_samples):
                with torch.no_grad():
                    outs[j] = layer(inps[j], **caches[j])[0]
            inps, outs = outs, inps
            
        # del inps, outs, caches 
        torch.cuda.empty_cache()
        gc.collect()

        return model

    @print_time
    def prune(self, importance_scores=None, keep_indices_or_masks=None):

        dtype_record, requires_grad_record, device = self.model_setup_and_record_attributes(self.model)

        if self.prune_spec is None:
            return self.model, None

        _, keep_ratio, _, _ = self.convert_spec_to_list(self.prune_spec)
        
        sparsity_ratio = 1 - keep_ratio
        
        sparsity_dict = self.get_sparsity(
            sparsity_ratio,
            sparsity_ratio_granularity=self.sparsity_ratio_granularity
        )
        
        self.model = self._prune(
            self.model, self.data_loader, device, 
            model_prefix=self.model_prefix,
            module_to_process=f"{self.model_prefix}.blocks",
            n_samples=self.num_samples, sparsity_ratio=sparsity_dict,
        )

        # let the pruned model has the original
        self.model_reset(self.model, dtype_record, requires_grad_record, device)
        
        return self.model, sparsity_dict


class LLaVALayerWandaPruner(LayerWiseBasePruner):
    pruner_name = "llava_wanda_pruner"
    def __init__(
        self,
        model,
        data_loader,
        llm_sparsity_ratio=None,
        vit_sparsity_ratio=None,
        llm_pruning_method=None,
        vit_pruning_method=None,
        importance_scores_cache=None,
        keep_indices_or_masks_cache=None,
        is_strct_pruning=False,
        num_samples=128,
        is_global=False,
        llm_model_prefix="t5_model",
        vit_model_prefix="visual_encoder",
        sparsity_ratio_granularity=None,
        max_sparsity_per_layer=0.8,
        score_method="obd_avg",
        num_data_first_stage=128,
        num_noise=1,
        sparsity_dict=None,
        noise_eps=1e-3,
        prune_per_model=False,
        peft_postfix="",
        prune_n=0,
        prune_m=0,
        token_selection="naive",
        atv_alpha=1.0,
        **kwargs,
    ):
        super().__init__(
            model=model,
            data_loader=data_loader,
            prune_spec=None,
            is_strct_pruning=is_strct_pruning,
            importance_scores_cache=importance_scores_cache,
            keep_indices_or_masks_cache=keep_indices_or_masks_cache,
            is_global=is_global,
            num_samples=num_samples,
            model_prefix=f"{vit_model_prefix}+{llm_model_prefix}",
            sparsity_ratio_granularity=sparsity_ratio_granularity,
            max_sparsity_per_layer=max_sparsity_per_layer,
            score_method=score_method,
            num_data_first_stage=num_data_first_stage,
            num_noise=num_noise,
            sparsity_dict=sparsity_dict,
            noise_eps=noise_eps,
            prune_per_model=prune_per_model,
            prune_n=prune_n,
            prune_m=prune_m, 
        )
        
        self.llm_sparsity_ratio = llm_sparsity_ratio
        self.vit_sparsity_ratio = vit_sparsity_ratio
        
        self.peft_postfix = peft_postfix
        self.vit_dense = True
        self.llm_dense = True
        
        assert llm_pruning_method is not None
        assert vit_pruning_method is not None
        
        self.llm_model_prefix = llm_model_prefix
        self.vit_model_prefix = vit_model_prefix

        # Strategy of token selection when calculating Wanda score
        self.token_selection = token_selection
        self.atv_alpha = float(atv_alpha)
        self.atv_layer_stats = []
        self.atv_achieved_llm_sparsity = None
        
    def get_sparsity(self, original_sparsity, sparsity_ratio_granularity=None):
        if self.sparsity_dict is not None:
            import yaml
            with open(self.sparsity_dict, "r") as f:
                return yaml.load(f, Loader=yaml.FullLoader)

        if sparsity_ratio_granularity == None or sparsity_ratio_granularity == "none":
            layer_to_group_mapping = {}
        
        else:
            def check(name, v):
                if len(v.shape) == 2 and ".layers" in name and "relative_attention_bias.weight" not in name:
                    if name.startswith(self.llm_model_prefix) and (not name.startswith(self.vit_model_prefix)) and self.llm_sparsity_ratio != 0:
                        return True
                    elif name.startswith(self.vit_model_prefix) and self.vit_sparsity_ratio != 0:
                        return True
                    else:
                        return False
                return False
            parameters_to_prune = [
                k for k, v in self.model.named_parameters() if check(k, v)
            ]

            def use_modality(name):
                if name.startswith(self.llm_model_prefix) and (not name.startswith(self.vit_model_prefix)):
                    return self.llm_sparsity_ratio != 0
                elif name.startswith(self.vit_model_prefix):
                    return self.vit_sparsity_ratio != 0
                else:
                    return False

            if sparsity_ratio_granularity == "model":
                
                def return_group(name):
                    if name.startswith(self.llm_model_prefix) and (not name.startswith(self.vit_model_prefix)):
                        return self.llm_model_prefix
                    elif name.startswith(self.vit_model_prefix):
                        return self.vit_model_prefix
                    else:
                        return "other"
                
                layer_to_group_mapping = {
                    k: return_group(k)
                    for k in parameters_to_prune if use_modality(k)
                }
                
            elif sparsity_ratio_granularity == "layer":
                layer_to_group_mapping = {
                    k: k
                    for k in parameters_to_prune if use_modality(k)
                }
                
            elif sparsity_ratio_granularity == "block":
                def return_group(name):
                    if name.startswith(self.llm_model_prefix) and (not name.startswith(self.vit_model_prefix)):
                        return ".".join(name.split(".")[:4])
                    elif name.startswith(self.vit_model_prefix):
                        return ".".join(name.split(".")[:3])
                    else:
                        return "other"

                layer_to_group_mapping = {
                    k: return_group(k)
                    for k in parameters_to_prune if use_modality(k)
                }
            else:
                raise NotImplementedError
        
        sparsity_module = LayerSparsity(
            self.model, 
            self.data_loader, 
            self.forward_to_cache, 
            self.num_data_first_stage,
            original_sparsity,
            self.max_sparsity_per_layer,
            self.score_method,
            self.num_noise,
            self.noise_eps,
            layer_to_group_mapping,
            # prune_per_model=self.prune_per_model,
            # per_model_group=[self.llm_model_prefix, self.vit_model_prefix],
            # per_model_sparsity=[llm_sparsity_ratio, vit_sparsity_ratio],
        )
        
        return sparsity_module.return_sparsity()
        
    def forward_to_cache(self, model, batch):
        return model(**batch)

    @print_time
    def prune(self, importance_scores=None, keep_indices_or_masks=None):

        dtype_record, requires_grad_record, device = self.model_setup_and_record_attributes(self.model)
        global_sparsity_dict = None

        if self.sparsity_ratio_granularity not in [None, "none"]: 

            global_sparsity_dict = self.get_sparsity(
                self.llm_sparsity_ratio, 
                sparsity_ratio_granularity=self.sparsity_ratio_granularity
            )

        self.vit_dense = True if float(1 - self.vit_sparsity_ratio) < 1. else False
        self.llm_dense = True if float(1 - self.llm_sparsity_ratio) < 1. else False
        
        if float(1 - self.vit_sparsity_ratio) < 1.:
            
            sparsity_ratio = self.vit_sparsity_ratio
            
            if global_sparsity_dict not in [None, "none"]:
                sparsity_dict = global_sparsity_dict
            else:
                sparsity_dict = self.get_sparsity(
                    sparsity_ratio,
                    # sparsity_ratio, 
                    sparsity_ratio_granularity=None
                )
            
            # print(f"vit sparsity dict: {sparsity_dict}")
            _vit_prune = partial(VITLayerWandaPruner._prune, self)
            self.prepare_calibration_input_encoder = partial(
                VITLayerWandaPruner.prepare_calibration_input_encoder,
                self,
            )
            
            self.model = _vit_prune(
                self.model, self.data_loader, 
                model_prefix=self.vit_model_prefix,
                module_to_process=f"{self.vit_model_prefix}.layers",
                n_samples=self.num_samples, sparsity_ratio=sparsity_dict,
            )
            
        if float(1 - self.llm_sparsity_ratio) < 1.:
            sparsity_ratio = self.llm_sparsity_ratio
            # print(f"sparsity_ratio: {sparsity_ratio}")
            if global_sparsity_dict is not None:
                sparsity_dict = global_sparsity_dict
            else:
                sparsity_dict = self.get_sparsity(
                    sparsity_ratio,
                    # sparsity_ratio, 
                    sparsity_ratio_granularity=None
                )
                
            # print(f"global_sparsity_dict: {global_sparsity_dict}")
            # print(f"sparsity_dict: {sparsity_dict}")
            _llm_prune = partial(LLaMALayerWandaPruner._prune, self)
            self.prepare_calibration_input_encoder = partial(
                LLaMALayerWandaPruner.prepare_calibration_input_encoder,
                self,
            )
            self.model = _llm_prune(
                self.model, self.data_loader, 
                model_prefix=self.llm_model_prefix,
                module_to_process=f"{self.llm_model_prefix}{self.peft_postfix}.layers", 
                n_samples=self.num_samples, sparsity_ratio=sparsity_dict,
                token_selection=self.token_selection
            )
            
        # let the pruned model has the original
        self.model_reset(self.model, dtype_record, requires_grad_record, device)
        
        return self.model, global_sparsity_dict
    
    def check(self, name, v, model_prefix):
        if len(v.shape) == 2 and \
                ".block" in name and \
                    "relative_attention_bias.weight" not in name and \
                        name.startswith(model_prefix):
            return True
        return False


class _ATVUniformSparsity:
    """Return one fixed sparsity ratio for every language-model weight."""

    def __init__(self, ratio):
        self.ratio = float(ratio)

    def __getitem__(self, key):
        del key
        return self.ratio


class LLaVALayerATVPruner(LLaVALayerWandaPruner):
    """ATV pruning for LLaVA-NeXT, including an explicit text-only ablation."""

    pruner_name = "llava_atv_pruner"

    def __init__(
        self,
        *args,
        alpha=1.0,
        calibration_mode="multimodal",
        **kwargs,
    ):
        if calibration_mode not in ("multimodal", "text_only"):
            raise ValueError(
                "ATV calibration_mode must be 'multimodal' or 'text_only', "
                f"got {calibration_mode!r}."
            )
        if not math.isfinite(float(alpha)) or float(alpha) < 0:
            raise ValueError(
                f"ATV alpha must be finite and non-negative, got {alpha}"
            )

        if "llm_sparsity_ratio" in kwargs:
            llm_sparsity_ratio = float(kwargs["llm_sparsity_ratio"])
            if (
                not math.isfinite(llm_sparsity_ratio)
                or not 0 < llm_sparsity_ratio < 1
            ):
                raise ValueError(
                    "ATV llm_sparsity_ratio must be finite and strictly "
                    "between 0 and 1."
                )

        vit_sparsity_ratio = float(kwargs.get("vit_sparsity_ratio", 0) or 0)
        if vit_sparsity_ratio != 0:
            raise ValueError(
                "ATV's released algorithm prunes the language backbone only; "
                "vit_sparsity_ratio must be 0."
            )

        granularity = kwargs.get("sparsity_ratio_granularity")
        if granularity not in (None, "none"):
            raise ValueError(
                "ATV must use uniform sparsity; "
                "sparsity_ratio_granularity must be omitted or 'none'."
            )
        if kwargs.get("sparsity_dict") is not None:
            raise ValueError(
                "ATV must use uniform sparsity and cannot accept sparsity_dict."
            )

        kwargs["token_selection"] = "atv"
        kwargs["atv_alpha"] = float(alpha)
        self.atv_calibration_mode = calibration_mode
        super().__init__(*args, **kwargs)

    def get_sparsity(self, original_sparsity, sparsity_ratio_granularity=None):
        """Bypass every TAMP data-aware allocator for official uniform ATV."""
        if sparsity_ratio_granularity not in (None, "none"):
            raise ValueError(
                "ATV must use uniform sparsity; "
                "sparsity_ratio_granularity must be omitted or 'none'."
            )
        ratio = float(original_sparsity)
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError(
                "ATV uniform sparsity must be finite and strictly between 0 and 1."
            )
        return _ATVUniformSparsity(ratio)
