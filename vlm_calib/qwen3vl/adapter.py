"""Qwen3-VL 4.57.1 interface adapter. No installed-library monkey patches.

Capture native RoPE/masks and DeepStack, replay native decoder blocks, and keep
ATV's raw decoder output separate from the next layer's injected input.
"""
from dataclasses import dataclass
import hashlib
import re

import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TARGET_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tree_to(value, device, clone=False):
    if isinstance(value, torch.Tensor):
        out = value.detach().to(device)
        return out.clone() if clone else out
    if isinstance(value, tuple):
        return tuple(tree_to(x, device, clone) for x in value)
    if isinstance(value, list):
        return [tree_to(x, device, clone) for x in value]
    if isinstance(value, dict):
        return {k: tree_to(v, device, clone) for k, v in value.items()}
    require(value is None or isinstance(value, (str, int, float, bool)), "Unexpected capture object")
    return value


def targets(model, strict=True):
    layers = model.model.language_model.layers
    found = {}
    for i, layer in enumerate(layers):
        actual = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        require(set(actual) == set(PROJECTIONS), "Unexpected decoder Linear inventory")
        for suffix in PROJECTIONS:
            module = actual[suffix]
            require(module.bias is None, "Unexpected target bias")
            found[f"model.language_model.layers.{i}.{suffix}.weight"] = module
    if strict:
        require(len(layers) == 36 and len(found) == 252, "Not the approved 8B target scope")
        require(len(model.state_dict()) == 750, "Not the approved 750-tensor model")
        require(model.config.vision_config.deepstack_visual_indexes == [8, 16, 24], "DeepStack config changed")
        require(sum(m.weight.numel() for m in found.values()) == 6945767424, "Target element count changed")
    return found


@dataclass
class Sample:
    hidden: torch.Tensor
    kwargs: dict
    image_mask: torch.Tensor
    valid_mask: torch.Tensor
    deepstack: list
    visual_pos_masks: torch.Tensor | None
    identity: str
    input_ids: torch.Tensor
    calls: dict


class CaptureStop(Exception):
    pass


@torch.no_grad()
def capture(model, batch, identity, protocol):
    require(protocol in ("joint", "separate"), "Unknown protocol")
    require(not model.training, "Calibration requires eval mode")
    require(batch["input_ids"].shape[0] == 1, "Calibration requires batch1")
    require(not any(k in batch for k in ("pixel_values_videos", "video_grid_thw")), "Image-only experiment")
    ids, valid = batch["input_ids"], batch["attention_mask"].bool()
    image = ids == model.config.image_token_id
    require(not bool((image & ~valid).any()), "Visual token in padding")
    require(not bool((ids == model.config.video_token_id).any()), "Video token forbidden")
    visual_keys = {k for k in batch if k.startswith("pixel_values") or k.endswith("grid_thw")}
    if protocol == "separate":
        require(not visual_keys and not bool(image.any()), "Separate input contains vision")
    else:
        require(visual_keys == {"pixel_values", "image_grid_thw"} and bool(image.any()), "Joint input missing vision")
        expected = int(batch["image_grid_thw"].prod(-1).sum()) // model.config.vision_config.spatial_merge_size**2
        require(int(image.sum()) == expected, "Image-token/grid mismatch")
    lm, vision = model.model.language_model, model.model.visual
    holder, calls, handles = {}, {"vision": 0, "main_merger": 0, "deepstack_mergers": 0}, []

    def count(name):
        def callback(module, args):
            calls[name] += 1
        return callback

    def language_pre(module, args, kwargs):
        require(not args, "Unexpected positional language-model inputs")
        holder["deepstack"] = tree_to(kwargs.get("deepstack_visual_embeds") or [], "cpu", True)
        holder["visual_pos_masks"] = tree_to(kwargs.get("visual_pos_masks"), "cpu", True)

    def first_pre(module, args, kwargs):
        require(len(args) == 1, "Unexpected decoder positional arguments")
        require(kwargs.get("past_key_values") is None, "Calibration KV cache forbidden")
        require("position_embeddings" in kwargs and "cache_position" in kwargs, "Native RoPE/cache positions missing")
        holder["hidden"] = tree_to(args[0], "cpu", True)
        holder["kwargs"] = tree_to(kwargs, "cpu", True)
        raise CaptureStop()

    handles.append(lm.register_forward_pre_hook(language_pre, with_kwargs=True))
    handles.append(lm.layers[0].register_forward_pre_hook(first_pre, with_kwargs=True))
    handles.append(vision.register_forward_pre_hook(count("vision")))
    handles.append(vision.merger.register_forward_pre_hook(count("main_merger")))
    for merger in vision.deepstack_merger_list:
        handles.append(merger.register_forward_pre_hook(count("deepstack_mergers")))
    try:
        try:
            model.model(**batch, use_cache=False)
        except CaptureStop:
            pass
        else:
            raise ValueError("First-layer capture did not stop native forward")
    finally:
        for handle in handles:
            handle.remove()
    require("hidden" in holder, "Missing first-layer capture")
    if protocol == "separate":
        require(not holder["deepstack"] and not any(calls.values()), "Separate calibration called vision")
        require(holder["visual_pos_masks"] is None, "Separate input retained a visual mask")
    else:
        require(len(holder["deepstack"]) == len(vision.deepstack_merger_list), "Lost DeepStack features")
        require(calls == dict(vision=1, main_merger=1, deepstack_mergers=len(vision.deepstack_merger_list)), "Visual lifecycle mismatch")
        require(torch.equal(holder["visual_pos_masks"], image.cpu()), "DeepStack/image positions differ")
    return Sample(**holder, image_mask=image.cpu(), valid_mask=valid.cpu(), identity=str(identity),
                  input_ids=ids.cpu().clone(), calls=calls)


@torch.no_grad()
def decoder_output(layer, sample, device):
    kwargs = tree_to(sample.kwargs, device)
    out = layer(sample.hidden.to(device), **kwargs)
    require(isinstance(out, torch.Tensor) and out.shape == sample.hidden.shape,
            "Qwen3 decoder must return a full tensor, not a Qwen2 tuple")
    require(torch.isfinite(out).all(), "Non-finite decoder output")
    return out


@torch.no_grad()
def propagate(lm, layer_index, raw_output, sample):
    # Native DeepStack mutates its input. Do not mutate ATV's pre-addition output.
    out = raw_output.clone()
    if layer_index < len(sample.deepstack):
        require(sample.visual_pos_masks is not None, "DeepStack positions missing")
        out = lm._deepstack_process(out, sample.visual_pos_masks, sample.deepstack[layer_index])
    return out


@torch.no_grad()
def last_query_attention(layer, sample, device):
    """Native Qwen3 Q/K norm + interleaved mRoPE, final-valid-query reduction.

Only the final query row is materialized, with the same native attention scale,
FP32 softmax and output dtype. Not the Qwen2 multimodal rotary function.
"""
    hidden = layer.input_layernorm(sample.hidden.to(device))
    attn = layer.self_attn
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
    cos, sin = tree_to(sample.kwargs["position_embeddings"], device)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = repeat_kv(k, attn.num_key_value_groups)
    valid = sample.valid_mask.to(device).reshape(-1)
    require(bool(valid.any()), "All-padding attention sample")
    index = int(torch.where(valid)[0][-1])
    weights = torch.matmul(q[:, :, index:index + 1], k.transpose(2, 3)) * attn.scaling
    mask = tree_to(sample.kwargs.get("attention_mask"), device)
    if mask is not None:
        require(mask.ndim == 4, "Unexpected native attention mask rank")
        selected_mask = mask[:, :, index:index + 1, :k.shape[-2]]
        if mask.dtype == torch.bool:
            # PyTorch SDPA boolean masks use True=allowed, unlike a padding
            # exclusion mask. Preserve native semantics for the chosen query.
            weights = weights.masked_fill(~selected_mask, torch.finfo(q.dtype).min)
        else:
            weights = weights + selected_mask
    else:
        positions = sample.kwargs["cache_position"].to(device).reshape(-1)
        require(positions.numel() == valid.numel() and int(positions[0]) == 0, "Unsupported cached calibration")
        allowed = (torch.arange(k.shape[-2], device=device) <= positions[index]) & valid
        weights = weights.masked_fill(~allowed[None, None, None, :], torch.finfo(q.dtype).min)
    weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
    scores = weights[0, :, 0, :].mean(0).masked_fill(~valid, 0)
    require(scores.shape == valid.shape and torch.isfinite(scores).all(), "Invalid AMIA token attention")
    return scores


def tensor_sha(tensor):
    tensor = tensor.detach().contiguous().cpu()
    return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
