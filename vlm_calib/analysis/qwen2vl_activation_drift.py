#!/usr/bin/env python3
"""Compare Qwen2-VL pruned-model activations with a dense reference.

This is the Qwen2-VL counterpart of the BLIP2/T5
``visualize_layer_activation_similarity.py`` analysis.

Qwen2-VL is decoder-only, so there is no separate T5 encoder/decoder split.
Every language-model block is captured once and its sequence positions are
partitioned into:

* ``visual``: expanded ``<|image_pad|>`` positions;
* ``prompt``: valid non-visual positions through the assistant generation
  prefix;
* ``answer``: gold assistant-answer positions.  Supplying the complete chat
  sequence makes these positions a causal teacher-forced pass.

The dense processor is used once to precompute every selected input.  The exact
same tensors and masks are then replayed through dense, joint-pruned, and
separate/text-only-pruned checkpoints.  Models are resident one at a time.

The main metric is per-token relative L2 drift:

    ||h_pruned - h_dense||_2 / max(||h_dense||_2, eps)

Cosine and centered-cosine agreement are also emitted.  Metric arithmetic and
cached dense activations use float32 even when model forwards use bfloat16.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


TOKEN_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("visual", "LLM / visual tokens"),
    ("prompt", "LLM / prompt tokens"),
    ("answer", "LLM / teacher-forced answer"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Qwen2-VL per-layer activation drift to a dense model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_json", required=True, help="ShareGPT4V-style multimodal JSON.")
    parser.add_argument("--image_root", required=True, help="Root joined with each row's image path.")
    parser.add_argument("--dense_model", required=True, help="Dense Qwen2-VL checkpoint directory.")
    parser.add_argument(
        "--ckpt",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeatable pruned checkpoint, e.g. joint=/path separate=/path.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--processor_path",
        default=None,
        help="Processor source. Defaults to --dense_model and is shared by all passes.",
    )
    parser.add_argument("--sample_index", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=32)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="Model-forward precision; all similarity arithmetic remains float32.",
    )
    parser.add_argument(
        "--metric",
        choices=("rel_l2", "cosine", "centered_cosine"),
        default="rel_l2",
    )
    parser.add_argument(
        "--attn_implementation",
        choices=("eager", "sdpa"),
        default="sdpa",
        help="Use the same implementation for all three models.",
    )
    return parser.parse_args()


def parse_labeled_paths(values: Sequence[str]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--ckpt must be LABEL=PATH, got {value!r}")
        label, path = value.split("=", 1)
        label, path = label.strip(), os.path.abspath(path.strip())
        if not label or not path:
            raise SystemExit(f"Invalid --ckpt value: {value!r}")
        if label in parsed:
            raise SystemExit(f"Duplicate checkpoint label: {label!r}")
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Checkpoint directory not found for {label}: {path}")
        parsed[label] = path
    return parsed


def load_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a non-empty JSON list.")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"Row {index} is {type(row).__name__}, expected object.")
        if "image" not in row or "conversations" not in row:
            raise ValueError(f"Row {index} must contain image and conversations.")
    return rows


def select_indices(total: int, args: argparse.Namespace) -> List[int]:
    if args.sample_index is not None:
        if not 0 <= args.sample_index < total:
            raise SystemExit(f"sample_index {args.sample_index} is outside [0, {total}).")
        return [args.sample_index]
    count = min(args.max_samples, total)
    indices = list(range(total))
    if args.shuffle:
        random.Random(args.seed).shuffle(indices)
    return indices[:count]


def sharegpt4v_messages(row: Mapping[str, Any], image_root: str) -> List[Dict[str, Any]]:
    image_path = os.path.abspath(os.path.join(image_root, str(row["image"])))
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    messages: List[Dict[str, Any]] = []
    for turn_index, turn in enumerate(row["conversations"]):
        if not isinstance(turn, dict):
            raise TypeError(f"Conversation turn {turn_index} must be an object.")
        source = turn.get("from")
        value = turn.get("value")
        if not isinstance(value, str):
            raise TypeError(f"Conversation turn {turn_index} has no string value.")
        if source == "human":
            clean = value.replace("<image>\n", "").replace("<image>", "").strip()
            content: Any = [
                {"type": "image", "image": image_path},
                {"type": "text", "text": clean},
            ]
            role = "user"
        elif source == "gpt":
            content = value
            role = "assistant"
        else:
            raise ValueError(f"Unsupported conversation role {source!r}.")
        messages.append({"role": role, "content": content})

    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Each analysis row must end with a gold assistant answer.")
    return messages


def tensor_shapes(inputs: Mapping[str, Any]) -> Dict[str, List[int]]:
    result: Dict[str, List[int]] = {}
    for key, value in inputs.items():
        if hasattr(value, "shape"):
            result[key] = list(value.shape)
    return result


def prepare_examples(
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    processor: Any,
    image_root: str,
    torch: Any,
    process_vision_info: Any,
) -> List[Dict[str, Any]]:
    image_token = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if image_token is None or image_token < 0:
        raise RuntimeError("Dense processor does not define <|image_pad|>.")

    prepared: List[Dict[str, Any]] = []
    for order, row_index in enumerate(indices):
        row = rows[row_index]
        messages = sharegpt4v_messages(row, image_root)
        full_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_text = processor.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        if video_inputs:
            raise ValueError("This image-only analysis does not accept video inputs.")

        full_inputs = processor(
            text=[full_text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )
        prompt_inputs = processor(
            text=[prompt_text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )
        full_ids = full_inputs["input_ids"]
        prompt_ids = prompt_inputs["input_ids"]
        prompt_len = int(prompt_ids.shape[1])
        if prompt_len >= int(full_ids.shape[1]):
            raise RuntimeError(
                f"Row {row_index}: prompt length {prompt_len} is not shorter than "
                f"full teacher-forced length {full_ids.shape[1]}."
            )
        if not torch.equal(full_ids[:, :prompt_len], prompt_ids):
            common = 0
            limit = min(full_ids.shape[1], prompt_ids.shape[1])
            while common < limit and bool(torch.equal(full_ids[:, common], prompt_ids[:, common])):
                common += 1
            raise RuntimeError(
                f"Row {row_index}: generation prompt is not an exact prefix of the "
                f"full conversation (common prefix {common}, expected {prompt_len})."
            )

        attention = full_inputs["attention_mask"].to(torch.bool)
        positions = torch.arange(full_ids.shape[1]).unsqueeze(0)
        visual_mask = attention & full_ids.eq(image_token)
        prompt_mask = attention & positions.lt(prompt_len) & ~visual_mask
        answer_mask = attention & positions.ge(prompt_len)
        masks = {
            "visual": visual_mask,
            "prompt": prompt_mask,
            "answer": answer_mask,
        }
        for group, mask in masks.items():
            if not bool(mask.any()):
                raise RuntimeError(f"Row {row_index}: empty {group} token group.")

        cpu_inputs = {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in full_inputs.items()
        }
        prepared.append(
            {
                "row_index": row_index,
                "row_id": row.get("id", row_index),
                "image": row["image"],
                "inputs": cpu_inputs,
                "masks": {key: value.cpu() for key, value in masks.items()},
                "prompt_len": prompt_len,
                "seq_len": int(full_ids.shape[1]),
                "input_shapes": tensor_shapes(cpu_inputs),
                "token_counts": {key: int(value.sum()) for key, value in masks.items()},
            }
        )
        print(
            f"[prepare {order + 1:02d}/{len(indices):02d}] row={row_index} "
            f"seq={full_ids.shape[1]} visual={int(visual_mask.sum())} "
            f"prompt={int(prompt_mask.sum())} answer={int(answer_mask.sum())}"
        )
    return prepared


def get_language_layers(model: Any) -> Tuple[str, Any]:
    candidates = (
        "language_model.layers",
        "model.language_model.layers",
        "model.layers",
    )
    for path in candidates:
        try:
            layers = model.get_submodule(path)
        except (AttributeError, KeyError):
            continue
        if hasattr(layers, "__len__") and len(layers) > 0:
            return path, layers
    raise RuntimeError(f"Cannot locate Qwen language layers; tried {candidates}.")


class LayerCapture:
    def __init__(self, model: Any):
        self.path, layers = get_language_layers(model)
        self.buffers: Dict[int, Any] = {}
        self.handles = [
            layer.register_forward_hook(self._make_hook(index))
            for index, layer in enumerate(layers)
        ]
        self.num_layers = len(layers)

    def _make_hook(self, index: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not hasattr(hidden, "ndim") or hidden.ndim != 3:
                raise RuntimeError(
                    f"Layer {index} hook expected [B,T,H], got {type(hidden).__name__}."
                )
            self.buffers[index] = hidden.detach()

        return hook

    def clear(self) -> None:
        self.buffers.clear()

    def validate(self) -> None:
        missing = sorted(set(range(self.num_layers)) - set(self.buffers))
        if missing:
            raise RuntimeError(f"Language-layer hooks did not fire for layers {missing}.")

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def move_inputs(inputs: Mapping[str, Any], device: str, dtype: Any, torch: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            result[key] = value
        elif key in ("pixel_values", "pixel_values_videos"):
            result[key] = value.to(device=device, dtype=dtype, non_blocking=True)
        else:
            result[key] = value.to(device=device, non_blocking=True)
    return result


def load_model(
    path: str,
    device: str,
    dtype: Any,
    attn_implementation: str,
    Qwen2VLForConditionalGeneration: Any,
) -> Any:
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": attn_implementation,
    }
    if device.startswith("cuda"):
        kwargs["device_map"] = {"": device}
    model = Qwen2VLForConditionalGeneration.from_pretrained(path, **kwargs)
    if not device.startswith("cuda"):
        model.to(device)
    model.eval()
    model.config.use_cache = False
    return model


def token_metrics(dense: Any, pruned: Any, mask: Any, torch: Any) -> Dict[str, np.ndarray]:
    dense_tokens = dense[mask]
    pruned_tokens = pruned[mask]
    diff = torch.linalg.vector_norm(pruned_tokens - dense_tokens, dim=-1)
    dense_norm = torch.linalg.vector_norm(dense_tokens, dim=-1).clamp_min(1e-8)
    rel_l2 = diff / dense_norm
    cosine = torch.nn.functional.cosine_similarity(dense_tokens, pruned_tokens, dim=-1)
    dense_centered = dense_tokens - dense_tokens.mean(dim=-1, keepdim=True)
    pruned_centered = pruned_tokens - pruned_tokens.mean(dim=-1, keepdim=True)
    centered_cosine = torch.nn.functional.cosine_similarity(
        dense_centered, pruned_centered, dim=-1
    )
    return {
        "rel_l2": rel_l2.detach().cpu().numpy(),
        "cosine": cosine.detach().cpu().numpy(),
        "centered_cosine": centered_cosine.detach().cpu().numpy(),
    }


def run_dense_pass(
    args: argparse.Namespace,
    examples: Sequence[Mapping[str, Any]],
    torch: Any,
    Qwen2VLForConditionalGeneration: Any,
    dtype: Any,
) -> Tuple[List[Dict[int, np.ndarray]], int, str]:
    print(f"\n>>> [dense] {args.dense_model}")
    model = load_model(
        args.dense_model,
        args.device,
        dtype,
        args.attn_implementation,
        Qwen2VLForConditionalGeneration,
    )
    capture = LayerCapture(model)
    dense_cache: List[Dict[int, np.ndarray]] = []
    try:
        for sample_number, example in enumerate(examples, 1):
            capture.clear()
            inputs = move_inputs(example["inputs"], args.device, dtype, torch)
            with torch.inference_mode():
                output = model(**inputs, use_cache=False, return_dict=True)
            capture.validate()
            dense_cache.append(
                {
                    layer: hidden.to(torch.float32).cpu().numpy()
                    for layer, hidden in sorted(capture.buffers.items())
                }
            )
            print(
                f"    dense sample {sample_number:02d}/{len(examples):02d} "
                f"seq={example['seq_len']} layers={capture.num_layers}"
            )
            del output, inputs
    finally:
        num_layers, layer_path = capture.num_layers, capture.path
        capture.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return dense_cache, num_layers, layer_path


def run_pruned_pass(
    label: str,
    path: str,
    args: argparse.Namespace,
    examples: Sequence[Mapping[str, Any]],
    dense_cache: Sequence[Mapping[int, np.ndarray]],
    expected_layers: int,
    torch: Any,
    Qwen2VLForConditionalGeneration: Any,
    dtype: Any,
) -> List[Dict[str, Any]]:
    print(f"\n>>> [{label}] {path}")
    model = load_model(
        path,
        args.device,
        dtype,
        args.attn_implementation,
        Qwen2VLForConditionalGeneration,
    )
    capture = LayerCapture(model)
    if capture.num_layers != expected_layers:
        raise RuntimeError(
            f"{label} has {capture.num_layers} layers, dense has {expected_layers}."
        )

    accumulated: Dict[Tuple[int, str], Dict[str, List[float]]] = defaultdict(
        lambda: {"rel_l2": [], "cosine": [], "centered_cosine": []}
    )
    try:
        for sample_index, example in enumerate(examples):
            capture.clear()
            inputs = move_inputs(example["inputs"], args.device, dtype, torch)
            with torch.inference_mode():
                output = model(**inputs, use_cache=False, return_dict=True)
            capture.validate()

            for layer, pruned_hidden_raw in sorted(capture.buffers.items()):
                pruned_hidden = pruned_hidden_raw.to(torch.float32)
                dense_hidden = torch.from_numpy(dense_cache[sample_index][layer]).to(
                    device=pruned_hidden.device, dtype=torch.float32, non_blocking=True
                )
                if tuple(dense_hidden.shape) != tuple(pruned_hidden.shape):
                    raise RuntimeError(
                        f"{label} layer {layer} shape mismatch: "
                        f"dense={tuple(dense_hidden.shape)} "
                        f"pruned={tuple(pruned_hidden.shape)}"
                    )
                for group, _title in TOKEN_GROUPS:
                    mask = example["masks"][group].to(
                        device=pruned_hidden.device, non_blocking=True
                    )
                    metrics = token_metrics(
                        dense_hidden, pruned_hidden, mask, torch
                    )
                    bucket = accumulated[(layer, group)]
                    for metric_name, values in metrics.items():
                        if not np.isfinite(values).all():
                            raise RuntimeError(
                                f"Non-finite {metric_name}: model={label} "
                                f"layer={layer} group={group} sample={sample_index}."
                            )
                        bucket[metric_name].extend(values.tolist())
                del dense_hidden, pruned_hidden

            print(
                f"    {label} sample {sample_index + 1:02d}/{len(examples):02d} "
                f"seq={example['seq_len']}"
            )
            del output, inputs
    finally:
        capture.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows: List[Dict[str, Any]] = []
    for (layer, group), metrics in sorted(accumulated.items()):
        row: Dict[str, Any] = {
            "model": label,
            "part": "llm",
            "block": layer,
            "token_group": group,
            "tokens": len(metrics["rel_l2"]),
        }
        for metric_name, values in metrics.items():
            array = np.asarray(values, dtype=np.float64)
            row[f"{metric_name}_mean"] = float(array.mean())
            row[f"{metric_name}_median"] = float(np.median(array))
        rows.append(row)
    return rows


def write_csv(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError("No metric rows were produced.")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_figure(
    plt: Any,
    rows: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    metric: str,
    sample_index: Optional[int],
    path: str,
) -> None:
    key = f"{metric}_mean"
    ylabel = {
        "rel_l2": "relative L2 drift to dense (lower = closer)",
        "cosine": "cosine to dense (higher = closer)",
        "centered_cosine": "centered cosine to dense (higher = closer)",
    }[metric]
    colors = {
        "separate": "#54A24B",
        "split": "#54A24B",
        "joint": "#E45756",
    }
    fallback = ["#4C78A8", "#F58518", "#72B7B2", "#B279A2"]
    fig, axes = plt.subplots(2, len(TOKEN_GROUPS), figsize=(17.2, 8.4), squeeze=False)

    for column, (group, title) in enumerate(TOKEN_GROUPS):
        axis = axes[0][column]
        series: Dict[str, Tuple[List[int], Dict[int, float]]] = {}
        for label_index, label in enumerate(labels):
            selected = [
                row
                for row in rows
                if row["model"] == label and row["token_group"] == group
            ]
            selected.sort(key=lambda row: int(row["block"]))
            blocks = [int(row["block"]) for row in selected]
            values = [float(row[key]) for row in selected]
            series[label] = (blocks, dict(zip(blocks, values)))
            axis.plot(
                blocks,
                values,
                marker="o",
                markersize=4,
                linewidth=1.9,
                color=colors.get(label, fallback[label_index % len(fallback)]),
                label=label,
            )
        axis.set_title(title)
        axis.set_xlabel("Qwen language block index")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.28)
        axis.legend()

        delta_axis = axes[1][column]
        if "separate" in series and "joint" in series:
            separate = series["separate"][1]
            joint = series["joint"][1]
            common = sorted(set(separate) & set(joint))
            separate_values = np.asarray([separate[layer] for layer in common])
            joint_values = np.asarray([joint[layer] for layer in common])
            delta = (
                joint_values - separate_values
                if metric == "rel_l2"
                else separate_values - joint_values
            )
            bar_colors = ["#54A24B" if value >= 0 else "#E45756" for value in delta]
            delta_axis.bar(common, delta, color=bar_colors, alpha=0.85)
            delta_axis.axhline(0.0, color="black", linewidth=1.0)
            delta_axis.set_title(f"{title}: who is closer to dense")
            delta_axis.set_xlabel("Qwen language block index")
            delta_axis.set_ylabel("green = separate closer\nred = joint closer")
            delta_axis.grid(True, axis="y", alpha=0.28)
        else:
            delta_axis.axis("off")

    mode = (
        f"single sample #{sample_index}"
        if sample_index is not None
        else "multi-sample aggregate"
    )
    fig.suptitle(f"Qwen2-VL per-layer activation similarity to dense ({mode})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def aggregate(
    rows: Sequence[Mapping[str, Any]], label: str, group: str, metric: str
) -> float:
    values = [
        float(row[f"{metric}_mean"])
        for row in rows
        if row["model"] == label and row["token_group"] == group
    ]
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    args = parse_args()
    try:
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    except ImportError as exc:
        raise SystemExit(f"Missing Qwen runtime dependency: {exc}") from exc

    args.data_json = os.path.abspath(args.data_json)
    args.image_root = os.path.abspath(args.image_root)
    args.dense_model = os.path.abspath(args.dense_model)
    args.out_dir = os.path.abspath(args.out_dir)
    args.processor_path = os.path.abspath(args.processor_path or args.dense_model)
    if not os.path.isdir(args.dense_model):
        raise FileNotFoundError(f"Dense model directory not found: {args.dense_model}")
    if not os.path.isfile(args.data_json):
        raise FileNotFoundError(f"Data JSON not found: {args.data_json}")
    if not os.path.isdir(args.image_root):
        raise FileNotFoundError(f"Image root not found: {args.image_root}")
    os.makedirs(args.out_dir, exist_ok=True)

    checkpoints = parse_labeled_paths(args.ckpt)
    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {args.device}")
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False

    rows = load_rows(args.data_json)
    indices = select_indices(len(rows), args)
    print(f"device: {args.device} | model precision: {args.precision}")
    print(f"samples: {len(indices)} | rows: {indices}")
    print("models:", ", ".join(["dense"] + list(checkpoints)))
    print(f"shared processor: {args.processor_path}")
    print(f"attention: {args.attn_implementation}")

    processor = AutoProcessor.from_pretrained(args.processor_path)
    examples = prepare_examples(
        rows,
        indices,
        processor,
        args.image_root,
        torch,
        process_vision_info,
    )
    selected_manifest = [
        {
            key: example[key]
            for key in (
                "row_index",
                "row_id",
                "image",
                "prompt_len",
                "seq_len",
                "input_shapes",
                "token_counts",
            )
        }
        for example in examples
    ]
    with open(
        os.path.join(args.out_dir, "selected_samples.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(selected_manifest, handle, ensure_ascii=False, indent=2)

    dense_cache, num_layers, layer_path = run_dense_pass(
        args, examples, torch, Qwen2VLForConditionalGeneration, dtype
    )
    metric_rows: List[Dict[str, Any]] = []
    for label, path in checkpoints.items():
        metric_rows.extend(
            run_pruned_pass(
                label,
                path,
                args,
                examples,
                dense_cache,
                num_layers,
                torch,
                Qwen2VLForConditionalGeneration,
                dtype,
            )
        )

    csv_path = os.path.join(args.out_dir, "per_layer_similarity_to_dense.csv")
    write_csv(csv_path, metric_rows)
    plt = setup_matplotlib()
    metrics_to_plot = list(dict.fromkeys((args.metric, "cosine")))
    for metric in metrics_to_plot:
        plot_figure(
            plt,
            metric_rows,
            list(checkpoints),
            metric,
            args.sample_index,
            os.path.join(args.out_dir, f"per_layer_similarity_{metric}.png"),
        )

    rel_l2_summary: Dict[str, Dict[str, float]] = {}
    print("\n=== mean over 28 Qwen LLM blocks: relative-L2 drift (lower = closer) ===")
    for label in checkpoints:
        rel_l2_summary[label] = {}
        line = f"  {label:12s}"
        for group, _title in TOKEN_GROUPS:
            value = aggregate(metric_rows, label, group, "rel_l2")
            rel_l2_summary[label][group] = value
            line += f"  {group}={value:.6f}"
        print(line)

    if "joint" in checkpoints and "separate" in checkpoints:
        print("\n=== verdict ===")
        for group, title in TOKEN_GROUPS:
            joint = rel_l2_summary["joint"][group]
            separate = rel_l2_summary["separate"][group]
            if abs(joint - separate) < 1e-5:
                verdict = "indistinguishable"
            elif separate < joint:
                verdict = "separate closer"
            else:
                verdict = "joint closer"
            print(
                f"  {title:30s} separate={separate:.6f} "
                f"joint={joint:.6f} -> {verdict}"
            )

    summary = {
        "data_json": args.data_json,
        "image_root": args.image_root,
        "dense_model": args.dense_model,
        "processor_path": args.processor_path,
        "models": checkpoints,
        "precision": args.precision,
        "metric_compute_dtype": "float32",
        "attention_implementation": args.attn_implementation,
        "mode": "single_sample" if args.sample_index is not None else "aggregate",
        "sample_index": args.sample_index,
        "num_samples": len(examples),
        "selected_row_indices": indices,
        "language_layer_path": layer_path,
        "num_language_layers": num_layers,
        "token_group_definition": {
            "visual": "expanded <|image_pad|> positions",
            "prompt": "valid non-visual positions through assistant generation prefix",
            "answer": "gold assistant-answer positions under causal teacher forcing",
        },
        "rel_l2_mean_over_blocks": rel_l2_summary,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"\n[OK] wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
