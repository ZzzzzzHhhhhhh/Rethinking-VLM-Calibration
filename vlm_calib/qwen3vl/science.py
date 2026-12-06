"""Load the exact approved numerical kernels, without importing Qwen2 interfaces.

AST extraction is an import boundary, not a rewritten algorithm. The complete
original source hash is checked before any definitions are executed.
"""
import ast
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE_SHA256 = "5c7f4227ba0a26499ec6c325ad0e1a43477b499c1ee3b4b344933d9c2353c64c"
NAMES = (
    "_atv_flatten_hidden_and_mask", "_atv_flatten_attention_mask",
    "compute_atv_text_only_selection", "cos_pairwise_density",
    "das_diversity_score", "allocate_tamp_layer_sparsity", "WrappedATV",
    "AdaptiveMultimodalInputActivation", "ActivationDensity",
)


def load_science(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Approved numerical source hash changed")
    tree = ast.parse(raw.decode("utf-8-sig"), filename=str(path))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in NAMES]
    if {n.name for n in selected} != set(NAMES):
        raise ValueError("Missing approved numerical definition")
    scope = dict(torch=torch, nn=nn, F=F, math=math, __name__="qwen3_locked_science")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in NAMES})


def atv_selection(distances, image_masks, valid_masks, alpha=1.0):
    """The original joint ATV selector: token-weighted mean, round, clamp, topk."""
    if len(distances) != len(image_masks) or len(distances) != len(valid_masks):
        raise ValueError("ATV sample lists differ")
    if not distances or any(d.numel() == 0 for d in distances):
        raise ValueError("Joint ATV requires visual tokens in every sample")
    average = torch.cat(distances).mean().item()
    if not math.isfinite(average) or alpha < 0:
        raise ValueError("Invalid ATV distances/alpha")
    selections, stats = [], []
    for dist, image, valid in zip(distances, image_masks, valid_masks):
        image, valid = image.reshape(-1).bool(), valid.reshape(-1).bool()
        if image.shape != valid.shape or bool((image & ~valid).any()):
            raise ValueError("Visual padding or mismatched token masks")
        text_count = int(((~image) & valid).sum())
        image_count = int(image.sum())
        if dist.numel() != image_count or text_count == 0:
            raise ValueError("Invalid ATV modality counts")
        k = round(min(1, alpha * average) * text_count)
        k = min(image_count, k)
        selections.append(torch.topk(dist, k=k).indices.sort().values)
        stats.append(dict(text_tokens=text_count, visual_tokens=image_count, selected_visual_tokens=k))
    return selections, dict(cos_dist_avg=average, alpha=alpha, samples=stats)


def row_mask(weight, scaler_row, ratio):
    """Original |W| * sqrt(activation), stable row sort, floor(width * ratio)."""
    if not 0 <= ratio <= 1 or scaler_row.numel() != weight.shape[1]:
        raise ValueError("Invalid row budget/statistics")
    if not torch.isfinite(scaler_row).all() or bool((scaler_row < 0).any()):
        raise ValueError("Non-finite or negative activation statistics")
    metric = torch.abs(weight) * torch.sqrt(scaler_row.reshape(1, -1))
    if not torch.isfinite(metric).all():
        raise ValueError("Non-finite importance")
    indices = torch.sort(metric, dim=-1, stable=True)[1][:, :int(weight.shape[1] * ratio)]
    mask = torch.zeros_like(metric, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    return mask
