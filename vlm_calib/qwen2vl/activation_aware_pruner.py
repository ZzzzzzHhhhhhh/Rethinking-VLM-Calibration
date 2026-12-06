import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
import json
import math
import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from tqdm import tqdm

from utils import print_time, model_setup_and_record_attributes, model_reset
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as apply_rotary_pos_emb_llama
from transformers.models.llama.modeling_llama import repeat_kv as repeat_kv_llama
from transformers.models.qwen2_vl.modeling_qwen2_vl import \
    apply_multimodal_rotary_pos_emb as apply_multimodal_rotary_pos_emb_qwen
from transformers.models.qwen2.modeling_qwen2 import repeat_kv as repeat_kv_qwen


def normalize_rank(scores: torch.Tensor):
    """
    Rank-based normalization to [0,1].
    Args:
        scores: (N,) tensor
    """
    ranks = torch.argsort(torch.argsort(scores))  # 0..N-1
    normed = ranks.float() / (scores.numel() - 1 + 1e-8)
    return normed.to(scores.dtype)


def get_module_recursive(base, module_to_process):
    if module_to_process == "":
        return base

    splits = module_to_process.split(".")
    now = splits.pop(0)
    rest = ".".join(splits)
    base = getattr(base, now)

    return get_module_recursive(base, rest)


def compute_avg_cos_dist(x):
    x_norm = F.normalize(x, p=2, dim=-1)
    sim = x_norm @ x_norm.T
    n = x.size(0)
    sim.fill_diagonal_(0.0)
    avg_sim = sim.sum(dim=1) / (n - 1)
    avg_dist = 1 - avg_sim

    return avg_dist


class _CalibrationCatcherExit(RuntimeError):
    """Internal control-flow exception used to stop after caching layer inputs."""


def _atv_flatten_hidden_and_mask(hidden_states, image_mask, context):
    """Return one-sample [seq, hidden] states and [seq] image mask."""
    if hidden_states.dim() == 3:
        if hidden_states.size(0) != 1:
            raise ValueError(
                f"{context}: ATV calibration currently expects batch size 1, "
                f"got hidden_states shape {tuple(hidden_states.shape)}."
            )
        hidden_states = hidden_states[0]
    elif hidden_states.dim() != 2:
        raise ValueError(
            f"{context}: expected hidden states with rank 2 or 3, "
            f"got shape {tuple(hidden_states.shape)}."
        )

    if image_mask.dim() == 2:
        if image_mask.size(0) != 1:
            raise ValueError(
                f"{context}: expected a one-sample image mask, "
                f"got shape {tuple(image_mask.shape)}."
            )
        image_mask = image_mask[0]
    elif image_mask.dim() != 1:
        raise ValueError(
            f"{context}: expected image mask with rank 1 or 2, "
            f"got shape {tuple(image_mask.shape)}."
        )

    if hidden_states.size(0) != image_mask.numel():
        raise ValueError(
            f"{context}: hidden sequence length {hidden_states.size(0)} does "
            f"not match image mask length {image_mask.numel()}."
        )

    return hidden_states, image_mask.to(device=hidden_states.device, dtype=torch.bool)


def _atv_flatten_attention_mask(attention_mask, seq_len, device, context):
    """Return a one-sample [seq] token-validity mask."""
    if attention_mask is None:
        return torch.ones(seq_len, device=device, dtype=torch.bool)

    if attention_mask.dim() == 2:
        if attention_mask.size(0) != 1:
            raise ValueError(
                f"{context}: expected a one-sample attention mask, "
                f"got shape {tuple(attention_mask.shape)}."
            )
        attention_mask = attention_mask[0]
    elif attention_mask.dim() != 1:
        raise ValueError(
            f"{context}: expected attention mask with rank 1 or 2, "
            f"got shape {tuple(attention_mask.shape)}."
        )

    if attention_mask.numel() != seq_len:
        raise ValueError(
            f"{context}: sequence length {seq_len} does not match attention "
            f"mask length {attention_mask.numel()}."
        )

    return attention_mask.to(device=device).bool()


def compute_atv_text_only_selection(inps, image_masks, token_attention_masks=None):
    """
    ATV text-only calibration contract.

    This is intentionally a zero-visual-token ablation: text calibration rows
    must not contain image tokens, so ATV's visual-token selector is replaced
    by an empty selection while the wrapped linear layers still collect
    activation norms from all valid text tokens.
    """
    selected_idxs = []
    text_tokens = []
    visual_tokens = []
    selected_visual_tokens = []
    padding_tokens = []
    sequence_lengths = []

    if token_attention_masks is None:
        token_attention_masks = [None] * len(inps)

    for sample_index, (hidden_states, image_mask, attention_mask) in enumerate(
            zip(inps, image_masks, token_attention_masks)
    ):
        context = f"ATV text-only sample {sample_index}"
        hidden_states, image_mask = _atv_flatten_hidden_and_mask(
            hidden_states, image_mask, context
        )
        valid_mask = _atv_flatten_attention_mask(
            attention_mask, hidden_states.size(0), hidden_states.device, context
        )

        if image_mask.any():
            raise ValueError(
                f"{context}: found {int(image_mask.sum().item())} image token(s). "
                "Text-only ATV calibration must contain no Qwen image tokens."
            )

        text_mask = valid_mask & ~image_mask
        text_count = int(text_mask.sum().item())
        if text_count <= 0:
            raise ValueError(f"{context}: no valid text tokens were found.")

        selected_idxs.append(
            torch.empty(0, dtype=torch.long, device=hidden_states.device)
        )
        text_tokens.append(text_count)
        visual_tokens.append(0)
        selected_visual_tokens.append(0)
        sequence_lengths.append(int(hidden_states.size(0)))
        padding_tokens.append(int((~valid_mask).sum().item()))

    layer_statistics = {
        "mode": "text_only_zero_visual",
        "sample_count": len(selected_idxs),
        "text_tokens": text_tokens,
        "visual_tokens": visual_tokens,
        "selected_visual_tokens": selected_visual_tokens,
        "padding_tokens": padding_tokens,
        "sequence_lengths": sequence_lengths,
        "min_text_tokens": min(text_tokens) if text_tokens else 0,
        "max_text_tokens": max(text_tokens) if text_tokens else 0,
        "total_text_tokens": sum(text_tokens),
        "total_visual_tokens": 0,
        "total_selected_visual_tokens": 0,
        "visual_token_selection": "forced_zero",
        "alpha_effective": False,
    }
    return selected_idxs, layer_statistics


def cos_pairwise_density(embeddings, image_mask, attention_mask=None):
    """Return cosine similarities for the modality-pair terms that exist.

    This is the DAS definition used by the LLaVA text-only TAMP path.  Padding
    is excluded from every modality.  When calibration is pure text, the only
    defined term is language-language similarity, so downstream DAS becomes
    3 * (1 - s_l) instead of silently counting absent visual terms.
    """
    image_mask = image_mask.to(embeddings.device, dtype=torch.bool).reshape(-1)
    if image_mask.numel() != embeddings.shape[0]:
        raise RuntimeError(
            "DAS modality mask/token mismatch: "
            f"{image_mask.numel()} vs {embeddings.shape[0]}."
        )
    if attention_mask is None:
        valid_mask = torch.ones_like(image_mask)
    else:
        valid_mask = attention_mask.to(
            embeddings.device, dtype=torch.bool
        ).reshape(-1)
        if valid_mask.numel() != embeddings.shape[0]:
            raise RuntimeError(
                "DAS attention mask/token mismatch: "
                f"{valid_mask.numel()} vs {embeddings.shape[0]}."
            )
    if not valid_mask.any():
        raise RuntimeError("DAS received an all-padding calibration sample.")

    embeddings = F.normalize(embeddings.float(), dim=-1, eps=1e-8)
    v_embeddings = embeddings[image_mask & valid_mask]
    l_embeddings = embeddings[(~image_mask) & valid_mask]

    def positive_pair_mean(tokens):
        similarities = torch.mm(tokens, tokens.T).triu(diagonal=1)
        values = similarities[similarities > 0]
        return values.mean().item() if values.numel() else 0.0

    v_density = (
        positive_pair_mean(v_embeddings) if v_embeddings.shape[0] >= 2 else 0.0
    )
    l_density = (
        positive_pair_mean(l_embeddings) if l_embeddings.shape[0] >= 2 else 0.0
    )
    vl_density = (
        torch.mm(v_embeddings, l_embeddings.T).mean().item()
        if v_embeddings.shape[0] >= 1 and l_embeddings.shape[0] >= 1
        else 0.0
    )
    defined = tuple(
        name
        for name, condition in (
            ("v", v_embeddings.shape[0] >= 2),
            ("l", l_embeddings.shape[0] >= 2),
            (
                "vl",
                v_embeddings.shape[0] >= 1 and l_embeddings.shape[0] >= 1,
            ),
        )
        if condition
    )
    return v_density, l_density, vl_density, defined


def das_diversity_score(v_density, l_density, vl_density, defined):
    """Map measurable similarities to TAMP's original three-term scale."""
    values = {
        "v": v_density,
        "l": l_density,
        "vl": vl_density,
    }
    terms = [1.0 - values[name] for name in defined]
    if not terms:
        raise RuntimeError("DAS could not measure any modality-pair diversity.")
    score = sum(terms) * (3.0 / len(terms))
    if not math.isfinite(score):
        raise RuntimeError(f"DAS diversity score is non-finite: {score}.")
    return score


def allocate_tamp_layer_sparsity(
        target_sparsity,
        group_scores,
        group_num_parameters,
        max_sparsity_per_layer,
):
    """Allocate layer sparsities with exact integer keep budget and DAS cap."""
    if not 0 < target_sparsity < 1:
        raise ValueError(f"TAMP target sparsity must be in (0, 1), got {target_sparsity}.")
    if not target_sparsity <= max_sparsity_per_layer <= 1:
        raise ValueError(
            "TAMP max_sparsity_per_layer must be >= target_sparsity and <= 1, "
            f"got target={target_sparsity}, max={max_sparsity_per_layer}."
        )
    if not group_scores:
        raise RuntimeError("DAS has no parameter groups to allocate.")

    names = list(group_scores.keys())
    scores = torch.tensor(
        [
            float(value.detach().double().sum().item())
            if isinstance(value, torch.Tensor)
            else float(value)
            for value in group_scores.values()
        ],
        dtype=torch.float64,
    )
    scores = torch.nan_to_num(
        scores, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min_(0.0)
    num_parameters = torch.tensor(
        [int(group_num_parameters[name]) for name in names],
        dtype=torch.int64,
    )
    total_parameters = int(num_parameters.sum().item())
    total_parameters_to_keep = int(total_parameters * (1 - target_sparsity))

    parameters_to_keep = torch.zeros_like(num_parameters, dtype=torch.int64)
    minimum_keep = torch.ceil(
        num_parameters.to(torch.float64) * (1 - max_sparsity_per_layer)
    ).to(dtype=torch.int64)
    parameters_to_keep += minimum_keep

    if int(minimum_keep.sum().item()) > total_parameters_to_keep:
        raise RuntimeError(
            "DAS max_sparsity_per_layer cap is too strict for the requested "
            "global sparsity."
        )

    while int(parameters_to_keep.sum().item()) < total_parameters_to_keep:
        total_ratio = torch.sum(scores)
        if not torch.isfinite(total_ratio) or total_ratio <= 0:
            scores = (parameters_to_keep < num_parameters).to(dtype=torch.float64)
            total_ratio = torch.sum(scores)
            if total_ratio <= 0:
                raise RuntimeError(
                    "DAS cannot satisfy the global keep budget: no parameter "
                    "group has remaining capacity."
                )

        rest_to_keep = total_parameters_to_keep - int(parameters_to_keep.sum().item())
        parameters_to_add = torch.ceil(
            (scores / total_ratio) * rest_to_keep
        ).to(dtype=torch.int64)
        parameters_to_keep = parameters_to_keep + parameters_to_add
        scores[parameters_to_keep >= num_parameters] = 0
        parameters_to_keep = torch.clamp(parameters_to_keep, max=num_parameters)

        if int(parameters_to_add.sum().item()) == 0:
            need_to_add = total_parameters_to_keep - int(parameters_to_keep.sum().item())
            while need_to_add > 0:
                added_this_round = 0
                for index in torch.where(scores > 0)[0]:
                    capacity = int((num_parameters[index] - parameters_to_keep[index]).item())
                    add = min(need_to_add, capacity)
                    parameters_to_keep[index] += add
                    need_to_add -= add
                    added_this_round += add
                    if need_to_add == 0:
                        break
                if added_this_round == 0:
                    raise RuntimeError(
                        "DAS could not add enough kept parameters without "
                        "exceeding group capacity."
                    )

        if int(parameters_to_keep.sum().item()) > total_parameters_to_keep:
            need_to_remove = int(parameters_to_keep.sum().item()) - total_parameters_to_keep
            while need_to_remove > 0:
                removed_this_round = 0
                for index in torch.argsort(parameters_to_keep, descending=True, stable=True):
                    removable = max(
                        0,
                        int((parameters_to_keep[index] - minimum_keep[index]).item()),
                    )
                    remove = min(need_to_remove, removable)
                    parameters_to_keep[index] -= remove
                    need_to_remove -= remove
                    removed_this_round += remove
                    if need_to_remove == 0:
                        break
                if removed_this_round == 0:
                    raise RuntimeError(
                        "DAS could not remove rounded excess parameters without "
                        "violating max_sparsity_per_layer."
                    )

    if int(parameters_to_keep.sum().item()) != total_parameters_to_keep:
        raise RuntimeError(
            "DAS allocation did not preserve the global keep budget: "
            f"{int(parameters_to_keep.sum().item())} != {total_parameters_to_keep}."
        )
    if torch.any(parameters_to_keep < minimum_keep):
        raise RuntimeError("DAS allocation violated max_sparsity_per_layer.")
    if torch.any(parameters_to_keep > num_parameters):
        raise RuntimeError("DAS allocation exceeded a group's capacity.")

    layer_sparsity = {}
    keep_counts = {}
    for name, keep_count, max_count in zip(names, parameters_to_keep, num_parameters):
        keep_count_int = int(keep_count.item())
        max_count_int = int(max_count.item())
        keep_counts[name] = keep_count_int
        layer_sparsity[name] = min(
            1.0, max(0.0, 1.0 - keep_count_int / max_count_int)
        )

    computed_keep = sum(
        (1.0 - layer_sparsity[name]) * int(group_num_parameters[name])
        for name in names
    )
    if not math.isclose(
            computed_keep,
            total_parameters_to_keep,
            rel_tol=1e-12,
            abs_tol=1e-6,
    ):
        raise RuntimeError(
            "DAS sparsity-ratio conversion changed the exact keep budget: "
            f"{computed_keep} != {total_parameters_to_keep}."
        )

    return layer_sparsity, {
        "total_parameters": total_parameters,
        "target_sparsity": float(target_sparsity),
        "target_keep_parameters": total_parameters_to_keep,
        "allocated_keep_parameters": int(parameters_to_keep.sum().item()),
        "max_sparsity_per_layer": float(max_sparsity_per_layer),
        "group_count": len(names),
        "keep_counts": keep_counts,
    }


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


class WrappedWanda:
    """
    Wanda layer-wise activation statistics.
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

    def add_batch(
            self,
            inp,
            out,
            image_mask=None,
            score=None,
            selected_idxs=None,
            token_attention_mask=None,
    ):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]

        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


class WrappedATV:
    """
    ATV-Pruning layer-wise activation statistics.
    """

    def __init__(self, layer, layer_id=0, layer_name="none", calibration_mode="multimodal"):
        if calibration_mode not in ("multimodal", "text_only"):
            raise ValueError(
                "WrappedATV calibration_mode must be 'multimodal' or "
                f"'text_only', got {calibration_mode!r}."
            )
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.calibration_mode = calibration_mode

        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0

        self.layer_id = layer_id
        self.layer_name = layer_name

    # selected_idxs: selected top salient visual token indexes
    def add_batch(
            self,
            inp,
            out,
            image_mask=None,
            score=None,
            selected_idxs=None,
            token_attention_mask=None,
    ):
        assert image_mask is not None
        assert selected_idxs is not None
        context = f"ATV wrapper layer={self.layer_id} name={self.layer_name}"
        inp, image_mask = _atv_flatten_hidden_and_mask(inp, image_mask, context)
        valid_mask = _atv_flatten_attention_mask(
            token_attention_mask, inp.size(0), inp.device, context
        )
        selected_idxs = selected_idxs.to(device=inp.device, dtype=torch.long)
        tmp = 1

        if self.calibration_mode == "text_only":
            if image_mask.any():
                raise ValueError(
                    f"{context}: text-only ATV received "
                    f"{int(image_mask.sum().item())} image token(s)."
                )
            if selected_idxs.numel() != 0:
                raise ValueError(
                    f"{context}: text-only ATV must not select visual tokens."
                )
            inp = inp[valid_mask]
        else:
            text_token = inp[(~image_mask) & valid_mask]
            all_image_tokens = inp[image_mask]
            if selected_idxs.numel() > all_image_tokens.size(0):
                raise ValueError(
                    f"{context}: selected {selected_idxs.numel()} visual tokens "
                    f"from only {all_image_tokens.size(0)} image tokens."
                )
            image_token = all_image_tokens[selected_idxs]
            inp = torch.cat((text_token, image_token), dim=0)
        # print('$$$$$', text_token.shape, text_token.shape, inp.shape)
        if inp.numel() == 0:
            raise ValueError(f"{context}: no tokens selected for ATV statistics.")

        if isinstance(self.layer, nn.Linear):
            inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


# For TAMP only
class AdaptiveMultimodalInputActivation:
    """
    TAMP's AMIA layer-wise activation statistics.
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
        X_norm = (X ** 2).sum(dim=1).view(-1, 1)
        Y_norm = (Y ** 2).sum(dim=1).view(1, -1)
        pairwise_dists = X_norm + Y_norm - 2.0 * torch.mm(X, Y.T)

        K = torch.exp(-pairwise_dists / (2 * sigma ** 2))
        return K

    def cos_pairwise_density(self, embeddings, image_mask):
        v_density, l_density, vl_density, defined = cos_pairwise_density(
            embeddings, image_mask=image_mask
        )
        values = {
            "v": v_density,
            "l": l_density,
            "vl": vl_density,
        }
        terms = [values[name] for name in defined]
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
            selected_idxs=None,
            token_attention_mask=None,
            attention_mask=None,
    ):
        if attention_mask is None:
            attention_mask = token_attention_mask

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

        out = F.normalize(out[valid_mask].float(), dim=-1, eps=1e-8)
        valid_image_mask = image_mask[valid_mask]
        density = self.cos_pairwise_density(out, image_mask=valid_image_mask)

        # Initialize graph
        distances = 1 - torch.mm(out, out.T)
        distances = distances.clamp_min(0)

        num_tokens = out.shape[0]
        num_neigh = min(3, num_tokens - 1)
        if num_neigh < 1:
            score_mask = torch.ones(num_tokens, dtype=torch.bool, device=out.device)
        else:
            if score is None:
                raise RuntimeError(
                    "AMIA requires one causal-attention score per input token."
                )
            score = torch.nan_to_num(
                score, nan=0.0, posinf=0.0, neginf=0.0
            )
            if score.numel() != num_tokens:
                raise RuntimeError(
                    "AMIA attention score/token mismatch: "
                    f"{score.numel()} vs {num_tokens}."
                )
            knn_indices = torch.topk(
                distances, k=num_neigh + 1, largest=False
            ).indices[:, 1:]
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
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


class ActivationDensity:
    """TAMP DAS layer-wise output density statistics."""

    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.v_density = 0.0
        self.l_density = 0.0
        self.vl_density = 0.0
        self.v_count = 0
        self.l_count = 0
        self.vl_count = 0
        self.nsamples = 0
        self.layer_id = layer_id
        self.layer_name = layer_name

    def add_batch(self, inp, out, image_mask=None, attention_mask=None):
        if out.ndim == 3:
            if out.shape[0] != 1:
                raise RuntimeError(
                    "DAS requires calibration batch_size=1, got output "
                    f"shape={tuple(out.shape)}."
                )
            out = out[0]
        elif out.ndim != 2:
            raise RuntimeError(
                "DAS expects [1, seq, hidden] or [seq, hidden] output, "
                f"got shape={tuple(out.shape)}."
            )

        v_density, l_density, vl_density, defined = cos_pairwise_density(
            out,
            image_mask=image_mask,
            attention_mask=attention_mask,
        )
        if "v" in defined:
            self.v_density += v_density
            self.v_count += 1
        if "l" in defined:
            self.l_density += l_density
            self.l_count += 1
        if "vl" in defined:
            self.vl_density += vl_density
            self.vl_count += 1
        self.nsamples += 1

    def get_stats(self):
        v_density = self.v_density / self.v_count if self.v_count else 0.0
        l_density = self.l_density / self.l_count if self.l_count else 0.0
        vl_density = self.vl_density / self.vl_count if self.vl_count else 0.0
        defined = tuple(
            name
            for name, count in (
                ("v", self.v_count),
                ("l", self.l_count),
                ("vl", self.vl_count),
            )
            if count
        )
        return v_density, l_density, vl_density, defined


class ActivationAwarePruner:
    pruner_name = "activation_aware_pruner"

    def __init__(
            self,
            model,
            data_loader,
            sparsity_ratio,
            pruning_method,
            num_samples=128,
            alpha=1,
            prune_n=0,
            prune_m=0,
            model_prefix='language_model',
            module_to_process='language_model.layers',
            calibration_mode="multimodal",
            max_sparsity_per_layer=None,
            text_data_loader=None,
            text_num_samples=0,
            atv_multimodal_weight=0.5,
            atv_selection_cache_in=None,
            atv_selection_cache_out=None,
            atv_selection_cache_context=None,
            **kwargs,
    ):
        if calibration_mode not in ("multimodal", "text_only", "mixed_frozen"):
            raise ValueError(
                "ActivationAwarePruner calibration_mode must be 'multimodal', "
                f"'text_only', or 'mixed_frozen', got {calibration_mode!r}."
            )
        if calibration_mode == "text_only" and pruning_method not in ("atv", "tamp"):
            raise ValueError(
                "Qwen text-only calibration is implemented only for ATV/TAMP. "
                f"Got pruning_method={pruning_method!r}."
            )
        if calibration_mode == "mixed_frozen":
            if pruning_method != "atv":
                raise ValueError(
                    "Mixed frozen-selection calibration is an ATV-only extension."
                )
            if text_data_loader is None or int(text_num_samples) <= 0:
                raise ValueError(
                    "Mixed frozen-selection ATV requires a non-empty independent "
                    "text calibration loader."
                )
            if not 0.0 < float(atv_multimodal_weight) < 1.0:
                raise ValueError(
                    "Mixed frozen-selection ATV requires "
                    "0 < atv_multimodal_weight < 1."
                )
            if not atv_selection_cache_in:
                raise ValueError(
                    "Mixed frozen-selection ATV requires a selection cache from "
                    "a paired official multimodal ATV run."
                )
        if atv_selection_cache_in and atv_selection_cache_out:
            raise ValueError(
                "Use either atv_selection_cache_in or atv_selection_cache_out, "
                "not both."
            )
        self.model = model
        self.data_loader = data_loader
        self.sparsity_ratio = sparsity_ratio
        self.pruning_method = pruning_method
        self.num_samples = num_samples
        self.alpha = alpha
        self.prune_n = prune_n
        self.prune_m = prune_m
        self.model_prefix = model_prefix
        self.module_to_process = module_to_process
        self.calibration_mode = calibration_mode
        self.atv_calibration_mode = calibration_mode
        self.atv_layer_stats = []
        self.atv_achieved_llm_sparsity = None
        self.text_data_loader = text_data_loader
        self.text_num_samples = int(text_num_samples)
        self.atv_multimodal_weight = float(atv_multimodal_weight)
        self.atv_selection_cache_in = atv_selection_cache_in
        self.atv_selection_cache_out = atv_selection_cache_out
        self.atv_selection_cache_context = atv_selection_cache_context or {}
        self.atv_selection_cache = None
        self.atv_selection_cache_layers = []
        self.atv_stream_counts = None
        self.atv_mixed_statistics = None
        if self.atv_selection_cache_in:
            with open(self.atv_selection_cache_in, "r", encoding="utf-8") as handle:
                self.atv_selection_cache = json.load(handle)
            if self.atv_selection_cache.get("schema_version") != 1:
                raise ValueError(
                    "Unsupported ATV selection-cache schema: "
                    f"{self.atv_selection_cache.get('schema_version')!r}."
                )
            cached_context = self.atv_selection_cache.get("context")
            if cached_context != self.atv_selection_cache_context:
                raise ValueError(
                    "ATV frozen-selection cache context does not match the "
                    "current multimodal calibration stream.\n"
                    f"cached={json.dumps(cached_context, sort_keys=True)}\n"
                    f"current={json.dumps(self.atv_selection_cache_context, sort_keys=True)}"
                )
        if max_sparsity_per_layer is None:
            max_sparsity_per_layer = min(1.0, float(sparsity_ratio) + 0.1)
        self.max_sparsity_per_layer = float(max_sparsity_per_layer)
        self.tamp_layer_sparsity = None
        self.tamp_density_stats = []
        self.tamp_allocation_stats = None
        self.tamp_achieved_llm_sparsity = None

    def forward_to_cache(self, model, batch):
        return model(**batch)

    def _record_llm_sparsity(self, layers):
        linears = find_layers(layers)
        total = 0
        zeros = 0
        for layer in linears.values():
            weight = layer.weight.data
            total += weight.numel()
            zeros += int(torch.count_nonzero(weight == 0).item())

        if total == 0:
            stats = None
        else:
            stats = {
                "scope": self.module_to_process,
                "linear_tensors": len(linears),
                "total": int(total),
                "zeros": int(zeros),
                "sparsity": float(zeros / total),
            }
        if self.pruning_method == "atv":
            self.atv_achieved_llm_sparsity = stats
        elif self.pruning_method == "tamp":
            self.tamp_achieved_llm_sparsity = stats
        return stats

    def _ensure_position_embeddings(self, layer, inps, caches, n_samples):
        for j in tqdm(range(n_samples)):
            with torch.no_grad():
                cache_pos = caches[j].get("cache_position", None)
                rotary_emb = getattr(layer.self_attn, "rotary_emb", None)
                if cache_pos is not None and rotary_emb is not None:
                    caches[j]["position_embeddings"] = rotary_emb(
                        inps[j], cache_pos.unsqueeze(0).unsqueeze(0)
                    )

    def _linear_weight_name(self, layer_index, layer_name):
        return f"{self.module_to_process}.{layer_index}.{layer_name}.weight"

    def _load_frozen_atv_selection(
            self,
            layer_index,
            multimodal_count,
            image_masks,
            token_attention_masks,
    ):
        layers = self.atv_selection_cache.get("layers", [])
        if layer_index >= len(layers):
            raise ValueError(
                f"ATV selection cache has {len(layers)} layers, but layer "
                f"{layer_index} was requested."
            )
        entry = layers[layer_index]
        if entry.get("layer") != layer_index:
            raise ValueError(
                "ATV selection-cache layer order mismatch: "
                f"expected {layer_index}, got {entry.get('layer')!r}."
            )
        cached_indices = entry.get("indices")
        if not isinstance(cached_indices, list) or len(cached_indices) != multimodal_count:
            raise ValueError(
                f"ATV selection-cache layer {layer_index} contains "
                f"{len(cached_indices) if isinstance(cached_indices, list) else 'invalid'} "
                f"samples; expected {multimodal_count}."
            )

        selections = []
        visual_tokens = []
        text_tokens = []
        selected_visual_tokens = []
        cached_visual_counts = entry.get("visual_tokens")
        cached_text_counts = entry.get("text_tokens")
        if (
                isinstance(cached_visual_counts, list)
                and len(cached_visual_counts) != multimodal_count
        ):
            raise ValueError(
                f"ATV selection-cache layer {layer_index} has an invalid "
                "visual-token count list."
            )
        if (
                isinstance(cached_text_counts, list)
                and len(cached_text_counts) != multimodal_count
        ):
            raise ValueError(
                f"ATV selection-cache layer {layer_index} has an invalid "
                "text-token count list."
            )
        for sample_index in range(multimodal_count):
            _, image_mask = _atv_flatten_hidden_and_mask(
                torch.empty(
                    (image_masks[sample_index].numel(), 1),
                    device=image_masks[sample_index].device,
                ),
                image_masks[sample_index],
                f"ATV frozen-selection sample {sample_index}",
            )
            valid_mask = _atv_flatten_attention_mask(
                token_attention_masks[sample_index],
                image_mask.numel(),
                image_mask.device,
                f"ATV frozen-selection sample {sample_index}",
            )
            current_visual_count = int(image_mask.sum().item())
            current_text_count = int(((~image_mask) & valid_mask).sum().item())
            if (
                    isinstance(cached_visual_counts, list)
                    and int(cached_visual_counts[sample_index]) != current_visual_count
            ):
                raise ValueError(
                    f"ATV selection-cache layer {layer_index}, sample {sample_index} "
                    "visual-token count changed: "
                    f"{cached_visual_counts[sample_index]} != {current_visual_count}."
                )
            if (
                    isinstance(cached_text_counts, list)
                    and int(cached_text_counts[sample_index]) != current_text_count
            ):
                raise ValueError(
                    f"ATV selection-cache layer {layer_index}, sample {sample_index} "
                    "text-token count changed: "
                    f"{cached_text_counts[sample_index]} != {current_text_count}."
                )

            values = cached_indices[sample_index]
            if not isinstance(values, list) or any(
                    not isinstance(value, int) for value in values
            ):
                raise ValueError(
                    f"ATV selection-cache layer {layer_index}, sample {sample_index} "
                    "has invalid indices."
                )
            if values != sorted(set(values)):
                raise ValueError(
                    f"ATV selection-cache layer {layer_index}, sample {sample_index} "
                    "indices must be sorted and unique."
                )
            if values and (values[0] < 0 or values[-1] >= current_visual_count):
                raise ValueError(
                    f"ATV selection-cache layer {layer_index}, sample {sample_index} "
                    f"contains an out-of-range index for {current_visual_count} "
                    "visual tokens."
                )
            selections.append(
                torch.tensor(values, dtype=torch.long, device=image_mask.device)
            )
            visual_tokens.append(current_visual_count)
            text_tokens.append(current_text_count)
            selected_visual_tokens.append(len(values))

        return selections, {
            "layer": layer_index,
            "mode": "mixed_multimodal_plus_text_frozen_selection",
            "sample_count": multimodal_count,
            "alpha": float(self.alpha),
            "text_tokens": text_tokens,
            "visual_tokens": visual_tokens,
            "selected_visual_tokens": selected_visual_tokens,
            "total_text_tokens": sum(text_tokens),
            "total_visual_tokens": sum(visual_tokens),
            "total_selected_visual_tokens": sum(selected_visual_tokens),
            "visual_token_selection": "frozen_official_topk_cosine_distance",
            "alpha_effective": False,
            "selection_cache_source": os.path.abspath(self.atv_selection_cache_in),
        }

    def _write_atv_selection_cache(self, layer_count):
        if not self.atv_selection_cache_out:
            return
        if self.calibration_mode != "multimodal":
            raise ValueError(
                "ATV selection caches can only be exported by the official "
                "multimodal calibration path."
            )
        if len(self.atv_selection_cache_layers) != layer_count:
            raise RuntimeError(
                "Refusing to write an incomplete ATV selection cache: "
                f"{len(self.atv_selection_cache_layers)} != {layer_count} layers."
            )
        payload = {
            "schema_version": 1,
            "algorithm": "ATV-Pruning",
            "selection_definition": "official_multimodal_topk_cosine_distance",
            "context": self.atv_selection_cache_context,
            "layers": self.atv_selection_cache_layers,
        }
        output_path = os.path.abspath(self.atv_selection_cache_out)
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        if os.path.exists(output_path):
            with open(output_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if existing == payload:
                print(f"ATV selection cache already matches: {output_path}")
                return
            raise FileExistsError(
                "Refusing to overwrite a different ATV selection cache: "
                f"{output_path}"
            )
        temporary_path = f"{output_path}.tmp.{os.getpid()}"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_path, output_path)
        print(f"ATV selection cache written: {output_path}")

    def _compute_tamp_das_layer_sparsity(self):
        print("TAMP DAS starts: computing layer-wise density scores on dense Qwen LLM.")
        with torch.no_grad():
            inps, outs, caches, image_masks, token_attention_masks = (
                self.prepare_calibration_input_encoder_qwen2vl(
                    self.model,
                    self.data_loader,
                    self.model_prefix,
                    self.num_samples,
                    self.module_to_process,
                )
            )

        n_samples = min(self.num_samples, len(inps))
        layers = get_module_recursive(self.model, self.module_to_process)
        density_scores = {}
        group_num_parameters = {}
        density_stats = []
        for i, layer in enumerate(layers):
            subset = find_layers(layer)
            for name, submodule in subset.items():
                full_name = self._linear_weight_name(i, name)
                density_scores[full_name] = 0.0
                group_num_parameters[full_name] = submodule.weight.numel()

        for i, layer in enumerate(layers):
            subset = find_layers(layer)
            self._ensure_position_embeddings(layer, inps, caches, n_samples)

            wrapped_layers = {}
            for name in subset:
                full_name = self._linear_weight_name(i, name)
                if full_name in density_scores:
                    wrapped_layers[name] = ActivationDensity(
                        subset[name], layer_id=i, layer_name=name
                    )

            def add_batch(name):
                def tmp(_, inp, out):
                    wrapped_layers[name].add_batch(
                        inp=inp[0].data,
                        out=out.data,
                        image_mask=image_masks[j],
                        attention_mask=token_attention_masks[j],
                    )
                return tmp

            handles = []
            for name in wrapped_layers:
                handles.append(subset[name].register_forward_hook(add_batch(name)))

            try:
                for j in range(n_samples):
                    with torch.no_grad():
                        outs[j] = layer(
                            inps[j],
                            image_token_mask=image_masks[j],
                            **caches[j],
                        )[0]
            finally:
                for handle in handles:
                    handle.remove()

            for name in subset:
                full_name = self._linear_weight_name(i, name)
                if full_name not in density_scores:
                    continue
                v_density, l_density, vl_density, defined = (
                    wrapped_layers[name].get_stats()
                )
                score = das_diversity_score(
                    v_density, l_density, vl_density, defined
                )
                # Keep += here: it is the DAS fix used in the text-only LLaVA
                # port and is safe for reused Linear modules.
                density_scores[full_name] += score
                density_stats.append({
                    "name": full_name,
                    "layer": i,
                    "module": name,
                    "v_density": float(v_density),
                    "l_density": float(l_density),
                    "vl_density": float(vl_density),
                    "defined_terms": list(defined),
                    "das_score": float(score),
                    "v_count": int(wrapped_layers[name].v_count),
                    "l_count": int(wrapped_layers[name].l_count),
                    "vl_count": int(wrapped_layers[name].vl_count),
                    "sample_count": int(wrapped_layers[name].nsamples),
                })

            inps, outs = outs, inps

        layer_sparsity, allocation_stats = allocate_tamp_layer_sparsity(
            target_sparsity=float(self.sparsity_ratio),
            group_scores=density_scores,
            group_num_parameters=group_num_parameters,
            max_sparsity_per_layer=self.max_sparsity_per_layer,
        )
        self.tamp_layer_sparsity = layer_sparsity
        self.tamp_density_stats = density_stats
        self.tamp_allocation_stats = allocation_stats
        print(f"TAMP DAS layer_sparsity: {layer_sparsity}")
        return layer_sparsity

    def prepare_calibration_input_encoder_qwen2vl(
            self,
            model,
            dataloader,
            model_prefix,
            n_samples,
            module_to_process,
            calibration_mode=None,
    ):
        effective_mode = calibration_mode or self.calibration_mode
        if effective_mode not in ("multimodal", "text_only"):
            raise ValueError(
                "Calibration capture requires an explicit multimodal or "
                f"text-only stream, got {effective_mode!r}."
            )
        use_cache = getattr(model, model_prefix).config.use_cache
        getattr(model, model_prefix).config.use_cache = False
        print(model)

        layers = get_module_recursive(model, module_to_process)
        dtype = next(iter(model.parameters())).dtype

        inps = []
        caches = []
        keys_to_cache = ["attention_mask", "position_ids", "cache_position", "position_embeddings"]
        image_masks = []
        token_attention_masks = []

        class Catcher(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, hidden_states, **kwargs):
                inps.append(hidden_states)
                cache = {k: kwargs[k] for k in keys_to_cache if k in kwargs}
                caches.append(cache)
                raise _CalibrationCatcherExit  # stop forward to avoid full compute

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self.module, name)

        original_first_layer = layers[0]
        layers[0] = Catcher(original_first_layer)

        total_samples = 0
        try:
            for batch in dataloader:
                if total_samples >= n_samples:
                    break

                for required_key in ("input_ids", "attention_mask"):
                    if required_key not in batch:
                        raise ValueError(
                            f"Qwen calibration batch is missing {required_key!r}."
                        )

                batch["input_ids"] = batch["input_ids"].to(device="cuda", non_blocking=True)
                batch["attention_mask"] = batch["attention_mask"].to(device="cuda", non_blocking=True)
                source_attention_mask = batch["attention_mask"]

                has_pixel_values = "pixel_values" in batch and batch["pixel_values"] is not None
                has_image_grid = "image_grid_thw" in batch and batch["image_grid_thw"] is not None
                has_visual_inputs = has_pixel_values or has_image_grid

                if effective_mode == "text_only":
                    if has_visual_inputs:
                        raise ValueError(
                            "Qwen text-only calibration batch unexpectedly "
                            "contains visual tensors."
                        )
                else:
                    if not (has_pixel_values and has_image_grid):
                        raise ValueError(
                            "Qwen multimodal calibration batch must contain both "
                            "'pixel_values' and 'image_grid_thw'."
                        )
                    batch["pixel_values"] = batch["pixel_values"].to(
                        dtype=torch.float16, device="cuda", non_blocking=True
                    )
                    batch["image_grid_thw"] = batch["image_grid_thw"].to(
                        device="cuda", non_blocking=True
                    )

                total_samples += batch["input_ids"].size(0)

                try:
                    self.forward_to_cache(model, batch)
                except _CalibrationCatcherExit:
                    input_ids = batch["input_ids"]

                    IMAGE_TOKEN_ID = 151655
                    IMAGE_TOKEN_IDS = [IMAGE_TOKEN_ID]

                    mask = torch.zeros_like(input_ids, dtype=torch.bool)
                    for tid in IMAGE_TOKEN_IDS:
                        mask |= (input_ids == tid)

                    if effective_mode == "text_only":
                        if mask.any():
                            raise ValueError(
                                "Qwen text-only calibration input_ids contain "
                                f"{int(mask.sum().item())} image token(s)."
                            )
                    elif not mask.any():
                        raise ValueError(
                            "Qwen multimodal ATV/TAMP calibration found no image "
                            "tokens in input_ids."
                        )

                    image_masks.append(mask)
                    token_attention_masks.append(source_attention_mask.bool())
        finally:
            layers[0] = original_first_layer
            getattr(model, model_prefix).config.use_cache = use_cache

        if len(inps) < min(n_samples, total_samples):
            raise ValueError(
                f"Captured only {len(inps)} calibration samples after seeing "
                f"{total_samples}; expected at least {min(n_samples, total_samples)}."
            )
        if not inps:
            raise ValueError("No Qwen calibration samples were captured.")

        outs = [None] * len(inps)

        return inps, outs, caches, image_masks, token_attention_masks

    @print_time
    def _prune(self):

        use_cache = getattr(self.model, self.model_prefix).config.use_cache
        getattr(self.model, self.model_prefix).config.use_cache = False

        tamp_layer_sparsity = None
        if self.pruning_method == "tamp":
            if self.prune_n != 0:
                raise ValueError(
                    "Qwen TAMP DAS layer-wise allocation requires unstructured "
                    "sparsity; structured N:M is not supported here."
                )
            tamp_layer_sparsity = self._compute_tamp_das_layer_sparsity()

        with torch.no_grad():
            if self.calibration_mode == "mixed_frozen":
                multimodal_stream = self.prepare_calibration_input_encoder_qwen2vl(
                    self.model,
                    self.data_loader,
                    self.model_prefix,
                    self.num_samples,
                    self.module_to_process,
                    calibration_mode="multimodal",
                )
                text_stream = self.prepare_calibration_input_encoder_qwen2vl(
                    self.model,
                    self.text_data_loader,
                    self.model_prefix,
                    self.text_num_samples,
                    self.module_to_process,
                    calibration_mode="text_only",
                )
                multimodal_count = len(multimodal_stream[0])
                text_count = len(text_stream[0])
                if multimodal_count != self.num_samples:
                    raise ValueError(
                        "Mixed frozen-selection ATV captured "
                        f"{multimodal_count} multimodal samples; expected "
                        f"{self.num_samples}."
                    )
                if text_count != self.text_num_samples:
                    raise ValueError(
                        "Mixed frozen-selection ATV captured "
                        f"{text_count} text samples; expected "
                        f"{self.text_num_samples}."
                    )
                inps = multimodal_stream[0] + text_stream[0]
                outs = multimodal_stream[1] + text_stream[1]
                caches = multimodal_stream[2] + text_stream[2]
                image_masks = multimodal_stream[3] + text_stream[3]
                token_attention_masks = multimodal_stream[4] + text_stream[4]
                self.atv_stream_counts = {
                    "multimodal": multimodal_count,
                    "text": text_count,
                }
            else:
                inps, outs, caches, image_masks, token_attention_masks = (
                    self.prepare_calibration_input_encoder_qwen2vl(
                        self.model,
                        self.data_loader,
                        self.model_prefix,
                        self.num_samples,
                        self.module_to_process,
                        calibration_mode=self.calibration_mode,
                    )
                )
                multimodal_count = (
                    len(inps) if self.calibration_mode == "multimodal" else 0
                )
                text_count = (
                    len(inps) if self.calibration_mode == "text_only" else 0
                )

        # print(
        #     '$$$ prepare_calibration_input_encoder', '\n',
        #     'inps[0].shape:', inps[0].shape, '\n',
        #     # 'outs[0].shape:', outs[0].shape, '\n',  is None list
        #     'caches[0][attention_mask].shape:', caches[0]['attention_mask'], '\n',
        #     'caches[0][position_ids]:', caches[0]['position_ids'], '\n',
        #     'caches[1][position_ids]:', caches[1]['position_ids'], '\n',
        #     'caches[0][cache_position]', caches[0]['cache_position'], '\n',
        #     'image_masks[0] is True:', torch.nonzero(image_masks[0]), '\n',
        #     'image_masks[1] is True:', torch.nonzero(image_masks[1]), '\n',
        # )

        n_samples = (
            len(inps)
            if self.calibration_mode == "mixed_frozen"
            else min(self.num_samples, len(inps))
        )
        print('$$$ n_samples:', n_samples, len(inps))
        layers = get_module_recursive(self.model, self.module_to_process)
        if self.pruning_method == "atv":
            self.atv_layer_stats = []
            self.atv_selection_cache_layers = []
            if self.calibration_mode == "mixed_frozen":
                cached_layers = self.atv_selection_cache.get("layers", [])
                if len(cached_layers) != len(layers):
                    raise ValueError(
                        "ATV selection-cache layer count does not match the "
                        f"Qwen language model: {len(cached_layers)} != {len(layers)}."
                    )
                self.atv_mixed_statistics = {
                    "multimodal_samples": multimodal_count,
                    "text_samples": text_count,
                    "multimodal_weight": self.atv_multimodal_weight,
                    "text_weight": 1.0 - self.atv_multimodal_weight,
                    "normalization": (
                        "independent per-stream sample means, followed by an "
                        "explicit convex combination"
                    ),
                    "visual_selection": "frozen from paired official ATV cache",
                }

        for i in range(len(layers)):
            layer = layers[i]
            subset = find_layers(layer)
            # print('$$$ subset keys:', subset.keys())

            if i == 0:
                # scores for TAMP
                scores = [None] * len(inps)
                # selected top salient visual token indexes for ATV-Pruning
                selected_idxs = [None] * len(inps)

            self._ensure_position_embeddings(layer, inps, caches, n_samples)

            # Casual Attention map calculation
            if self.pruning_method == 'tamp':
                for j in range(n_samples):
                    with (torch.no_grad()):
                        hid_state = layer.input_layernorm(inps[j])
                        bsz, q_len, _ = hid_state.size()
                        if bsz != 1:
                            raise RuntimeError(
                                f"AMIA requires calibration batch_size=1, got {bsz}"
                            )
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

                        q_state = layer.self_attn.q_proj(hid_state)
                        k_state = layer.self_attn.k_proj(hid_state)
                        v_state = layer.self_attn.v_proj(hid_state)

                        q_state = q_state.view(bsz, q_len, layer.self_attn.num_heads,
                                               layer.self_attn.head_dim).transpose(1, 2)
                        k_state = k_state.view(bsz, q_len, layer.self_attn.num_key_value_heads,
                                               layer.self_attn.head_dim).transpose(1, 2)
                        v_state = v_state.view(bsz, q_len, layer.self_attn.num_key_value_heads,
                                               layer.self_attn.head_dim).transpose(1, 2)

                        if "llama" in self.model.config.model_type:
                            cos, sin = layer.self_attn.rotary_emb(v_state, caches[j]['position_ids'])
                            q_state, k_state = apply_rotary_pos_emb_llama(q_state, k_state, cos, sin)
                            k_state = repeat_kv_llama(k_state, layer.self_attn.num_key_value_groups)
                            v_state = repeat_kv_llama(v_state, layer.self_attn.num_key_value_groups)

                        elif "qwen" in self.model.config.model_type:
                            cos, sin = caches[j]["position_embeddings"]

                            rope_params = (
                                layer.self_attn.config.rope_parameters
                                if hasattr(layer.self_attn.config, "rope_parameters")
                                else layer.self_attn.config.rope_scaling
                            )

                            mrope_section = rope_params.get("mrope_section", None)

                            q_state, k_state = apply_multimodal_rotary_pos_emb_qwen(
                                q_state, k_state, cos, sin, mrope_section
                            )

                            k_state = repeat_kv_qwen(k_state, layer.self_attn.num_key_value_groups)
                            v_state = repeat_kv_qwen(v_state, layer.self_attn.num_key_value_groups)

                        else:
                            raise ValueError(f"Attention not defined for {self.model.config.model_type}")

                        # TAMP only uses the final valid query token's
                        # attention distribution.  Slice that query before the
                        # matmul to keep the official score but avoid O(seq^2)
                        # attention storage.
                        q_state = q_state[:, :, last_valid_query:last_valid_query + 1, :]
                        attn_weights = torch.matmul(q_state, k_state.transpose(2, 3)) / math.sqrt(
                            layer.self_attn.head_dim)

                        def update_causal_mask_single_query(attention_mask, input_tensor, cache_position, query_index):
                            dtype, device = input_tensor.dtype, input_tensor.device

                            target_length = attention_mask.shape[-1]

                            min_dtype = torch.finfo(dtype).min

                            query_cache_position = cache_position.reshape(-1)[query_index]
                            causal_mask = torch.zeros((1, target_length), dtype=dtype, device=device)
                            causal_mask = causal_mask.masked_fill(
                                torch.arange(target_length, device=device).reshape(1, -1) > query_cache_position,
                                min_dtype,
                            )
                            causal_mask = causal_mask[None, None, :, :].expand(input_tensor.shape[0], 1, -1, -1)

                            causal_mask = causal_mask.clone()
                            mask_length = attention_mask.shape[-1]
                            padding_mask = attention_mask[:, None, None, :mask_length] == 0
                            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                                padding_mask, min_dtype
                            )

                            return causal_mask

                        # Causal mask
                        if self.model.config._attn_implementation in ['flash_attention_2', 'sdpa']:
                            temp = self.model.config._attn_implementation
                            try:
                                self.model.config._attn_implementation = 'eager'
                                attention_mask = token_attention_masks[j].to(
                                    hid_state.device, dtype=torch.bool
                                )
                                causal_mask = update_causal_mask_single_query(
                                    attention_mask,
                                    hid_state,
                                    caches[j]['cache_position'],
                                    last_valid_query,
                                )
                            finally:
                                self.model.config._attn_implementation = temp
                        else:
                            causal_mask = caches[j]['attention_mask']

                        if causal_mask is not None:
                            if causal_mask.shape[-2] != 1:
                                causal_mask = causal_mask[
                                    :, :, last_valid_query:last_valid_query + 1, : k_state.shape[-2]
                                ]
                            else:
                                causal_mask = causal_mask[:, :, :, : k_state.shape[-2]]
                            attn_weights = attn_weights + causal_mask

                        # upcast attention to fp32 when applying softmax activation
                        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
                            q_state.dtype)
                        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
                        scores[j] = attn_weights[0, :, 0, :].mean(dim=0)
                        scores[j] = scores[j].masked_fill(~valid_token_mask, 0)
                        if scores[j].ndim != 1 or scores[j].numel() != q_len:
                            raise RuntimeError(
                                "AMIA attention score must contain one value per "
                                f"input token, got shape={tuple(scores[j].shape)} "
                                f"for q_len={q_len}"
                            )

            if self.pruning_method == 'atv':
                if self.calibration_mode == "text_only":
                    selected_for_samples, layer_statistics = compute_atv_text_only_selection(
                        inps[:n_samples],
                        image_masks[:n_samples],
                        token_attention_masks[:n_samples],
                    )
                    selected_idxs[:n_samples] = selected_for_samples
                    layer_statistics["layer"] = i
                    self.atv_layer_stats.append(layer_statistics)
                elif self.calibration_mode == "mixed_frozen":
                    frozen_selections, layer_statistics = (
                        self._load_frozen_atv_selection(
                            i,
                            multimodal_count,
                            image_masks,
                            token_attention_masks,
                        )
                    )
                    selected_idxs[:multimodal_count] = frozen_selections
                    text_selections, text_statistics = (
                        compute_atv_text_only_selection(
                            inps[multimodal_count:n_samples],
                            image_masks[multimodal_count:n_samples],
                            token_attention_masks[multimodal_count:n_samples],
                        )
                    )
                    selected_idxs[multimodal_count:n_samples] = text_selections
                    layer_statistics.update({
                        "text_stream_sample_count": text_statistics["sample_count"],
                        "text_stream_total_text_tokens": text_statistics[
                            "total_text_tokens"
                        ],
                        "multimodal_weight": self.atv_multimodal_weight,
                        "text_weight": 1.0 - self.atv_multimodal_weight,
                    })
                    self.atv_layer_stats.append(layer_statistics)
                else:
                    cos_dist_ls = []
                    visual_tokens = []
                    text_tokens = []
                    selected_visual_tokens = []
                    for j in range(n_samples):
                        with torch.no_grad():
                            outs[j] = layer(inps[j], image_token_mask=image_masks[j], **caches[j])[0]
                        x_in = inps[j][image_masks[j]]
                        x_out = outs[j][image_masks[j]]
                        if x_in.numel() == 0:
                            raise ValueError(
                                f"Qwen ATV multimodal sample {j} has no visual tokens."
                            )
                        cos_sim = F.cosine_similarity(x_in, x_out, dim=-1)
                        cos_dist = 1 - cos_sim
                        cos_dist_ls.append(cos_dist)

                    cos_dist_avg = torch.cat(cos_dist_ls).mean().item()
                    # print(cos_dist_avg)

                    for j in range(n_samples):
                        _, image_mask_1d = _atv_flatten_hidden_and_mask(
                            inps[j], image_masks[j], f"ATV multimodal sample {j}"
                        )
                        token_mask = _atv_flatten_attention_mask(
                            token_attention_masks[j],
                            image_mask_1d.numel(),
                            image_mask_1d.device,
                            f"ATV multimodal sample {j}",
                        )
                        num_text_tokens = ((~image_mask_1d) & token_mask).sum().item()
                        num_img_tokens = image_mask_1d.sum().item()
                        k = round(min(1, self.alpha * cos_dist_avg) * num_text_tokens)
                        k = min(num_img_tokens, k)
                        selected_idxs[j] = torch.topk(cos_dist_ls[j], k=k).indices.sort().values
                        text_tokens.append(int(num_text_tokens))
                        visual_tokens.append(int(num_img_tokens))
                        selected_visual_tokens.append(int(k))

                    layer_statistics = {
                        "layer": i,
                        "mode": "multimodal_visual_cosine",
                        "sample_count": n_samples,
                        "alpha": float(self.alpha),
                        "cos_dist_avg": float(cos_dist_avg),
                        "text_tokens": text_tokens,
                        "visual_tokens": visual_tokens,
                        "selected_visual_tokens": selected_visual_tokens,
                        "total_text_tokens": sum(text_tokens),
                        "total_visual_tokens": sum(visual_tokens),
                        "total_selected_visual_tokens": sum(selected_visual_tokens),
                        "visual_token_selection": "topk_cosine_distance",
                        "alpha_effective": True,
                    }
                    self.atv_layer_stats.append(layer_statistics)
                    if self.atv_selection_cache_out:
                        self.atv_selection_cache_layers.append({
                            "layer": i,
                            "indices": [
                                selection.detach().cpu().tolist()
                                for selection in selected_idxs[:n_samples]
                            ],
                            "text_tokens": text_tokens,
                            "visual_tokens": visual_tokens,
                            "selected_visual_tokens": selected_visual_tokens,
                            "cos_dist_avg": float(cos_dist_avg),
                        })

            wrapped_layers = {}
            for name in subset:
                if self.pruning_method == 'wanda':
                    wrapped_layers[name] = WrappedWanda(subset[name])
                elif self.pruning_method == 'tamp':
                    wrapped_layers[name] = AdaptiveMultimodalInputActivation(
                        subset[name], layer_id=i, layer_name=name
                    )
                elif self.pruning_method == 'atv':
                    if self.calibration_mode == "mixed_frozen":
                        wrapped_layers[name] = {
                            "multimodal": WrappedATV(
                                subset[name],
                                layer_id=i,
                                layer_name=name,
                                calibration_mode="multimodal",
                            ),
                            "text": WrappedATV(
                                subset[name],
                                layer_id=i,
                                layer_name=name,
                                calibration_mode="text_only",
                            ),
                        }
                    else:
                        wrapped_layers[name] = WrappedATV(
                            subset[name],
                            layer_id=i,
                            layer_name=name,
                            calibration_mode=self.calibration_mode,
                        )

            def add_batch(name):
                def tmp(_, inp, out):
                    wrapped_layer = wrapped_layers[name]
                    if self.calibration_mode == "mixed_frozen":
                        stream = "multimodal" if j < multimodal_count else "text"
                        wrapped_layer = wrapped_layer[stream]
                    wrapped_layer.add_batch(
                        inp=inp[0].data, out=out.data, image_mask=image_masks[j],
                        score=scores[j], selected_idxs=selected_idxs[j],
                        token_attention_mask=token_attention_masks[j],
                    )

                return tmp

            handles = []
            for name in wrapped_layers:
                handles.append(subset[name].register_forward_hook(add_batch(name)))

            for j in tqdm(range(n_samples)):
                with torch.no_grad():
                    outs[j] = layer(inps[j], image_token_mask=image_masks[j], **caches[j])[0]

            for h in handles:
                h.remove()

            for name in subset:
                if (
                        self.pruning_method == "atv"
                        and self.calibration_mode == "mixed_frozen"
                ):
                    multimodal_wrapper = wrapped_layers[name]["multimodal"]
                    text_wrapper = wrapped_layers[name]["text"]
                    if multimodal_wrapper.nsamples != multimodal_count:
                        raise RuntimeError(
                            f"ATV layer {i} {name} collected "
                            f"{multimodal_wrapper.nsamples} multimodal samples; "
                            f"expected {multimodal_count}."
                        )
                    if text_wrapper.nsamples != text_count:
                        raise RuntimeError(
                            f"ATV layer {i} {name} collected "
                            f"{text_wrapper.nsamples} text samples; expected "
                            f"{text_count}."
                        )
                    scaler_row = (
                        self.atv_multimodal_weight
                        * multimodal_wrapper.scaler_row
                        + (1.0 - self.atv_multimodal_weight)
                        * text_wrapper.scaler_row
                    )
                else:
                    scaler_row = wrapped_layers[name].scaler_row
                W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(
                    scaler_row.reshape((1, -1)))
                W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
                # structured n:m sparsity
                if self.prune_n != 0:
                    print(
                        f"pruning {self.model_prefix} layer {i} {name} at structured {self.prune_n}:{self.prune_m} sparsity")
                    for ii in range(W_metric.shape[1]):
                        if ii % self.prune_m == 0:
                            tmp = W_metric[:, ii:(ii + self.prune_m)].float()
                            W_mask.scatter_(1, ii + torch.topk(tmp, self.prune_n, dim=1, largest=False)[1], True)
                # unstructured pruning
                else:
                    # setattr(subset[name].weight, "importance_score", W_metric.cpu().abs().mean().item())
                    sort_res = torch.sort(W_metric, dim=-1, stable=True)
                    layer_sparsity_ratio = float(self.sparsity_ratio)
                    if self.pruning_method == "tamp":
                        sparsity_key = self._linear_weight_name(i, name)
                        if tamp_layer_sparsity is None or sparsity_key not in tamp_layer_sparsity:
                            raise RuntimeError(
                                f"TAMP DAS did not produce sparsity for {sparsity_key}."
                            )
                        layer_sparsity_ratio = float(tamp_layer_sparsity[sparsity_key])
                    print(
                        f"pruning {self.model_prefix} layer {i} {name} "
                        f"at unstructured {layer_sparsity_ratio} sparsity"
                    )
                    indices = sort_res[1][:, :int(W_metric.shape[1] * layer_sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)

                subset[name].weight.data[W_mask] = 0

            for j in range(n_samples):
                with torch.no_grad():
                    outs[j] = layer(inps[j], image_token_mask=image_masks[j], **caches[j])[0]
            inps, outs = outs, inps

        if self.pruning_method in ("atv", "tamp"):
            self._record_llm_sparsity(layers)
        if self.pruning_method == "atv" and self.atv_selection_cache_out:
            self._write_atv_selection_cache(len(layers))

        getattr(self.model, self.model_prefix).config.use_cache = use_cache
        # del inps, outs, caches
        torch.cuda.empty_cache()
        gc.collect()
        return self.model

    @print_time
    def prune(self, importance_scores=None, keep_indices_or_masks=None):
        print('$$$ Pruner prune method starts.')

        dtype_record, requires_grad_record, device = model_setup_and_record_attributes(self.model)

        self.model = self._prune()

        model_reset(self.model, dtype_record, requires_grad_record, device)

        print('$$$ Pruner prune method ends.')

        return self.model
