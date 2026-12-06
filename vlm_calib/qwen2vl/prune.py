import argparse
import hashlib
import json
import os
import numpy as np
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print('# of gpus: ', torch.cuda.device_count())

from importlib.metadata import version
from datetime import datetime, timezone
from transformers import AutoProcessor
from transformers import Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
try:
    from vlm_calib.qwen2vl.data_loader import create_qwen2vl_dataloader
    from vlm_calib.qwen2vl.activation_aware_pruner import ActivationAwarePruner
except ImportError:
    from qwen.data_loader import create_qwen2vl_dataloader
    from qwen.activation_aware_pruner import ActivationAwarePruner


print('torch', version('torch'))
print('transformers', version('transformers'))
print('accelerate', version('accelerate'))
print('# of gpus: ', torch.cuda.device_count())


def _sha256_json(value):
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atv_selection_context(args, dataloader, resolved_model_path):
    dataset = getattr(dataloader, "dataset", None)
    rows = getattr(dataset, "list_data_dict", None)
    if rows is None:
        raise ValueError(
            "ATV selection caching requires access to the sampled calibration rows."
        )
    model_path = os.path.abspath(resolved_model_path)
    model_files = []
    if os.path.isdir(model_path):
        for name in sorted(os.listdir(model_path)):
            if name.endswith((".safetensors", ".bin", ".json")):
                path = os.path.join(model_path, name)
                if os.path.isfile(path):
                    model_files.append([name, int(os.path.getsize(path))])
    return {
        "model": args.model,
        "model_path": model_path,
        "model_file_manifest_sha256": _sha256_json(model_files),
        "data_path": os.path.abspath(args.data_path),
        "task_split_path": (
            os.path.abspath(args.task_split_path)
            if args.task_split_path is not None
            else None
        ),
        "task_name": args.task_name,
        "image_folder": os.path.abspath(args.image_folder),
        "seed": int(args.seed),
        "nsamples": int(args.nsamples),
        "sample_select": args.sample_select,
        "alpha": float(args.alpha),
        "sparsity_ratio": float(args.sparsity_ratio),
        "sparsity_type": args.sparsity_type,
        "pruning_scope": "language_model.layers",
        "selection_trajectory": (
            "sequential official ATV; later selections are computed after "
            "earlier-layer masks"
        ),
        "transformers_version": version("transformers"),
        "sampled_rows_sha256": _sha256_json(rows),
    }


def write_atv_metadata(save_dir, args, pruner):
    if args.prune_method != "atv" or not save_dir:
        return

    is_text_only = args.calibration_modality == "text"
    is_mixed_frozen = args.calibration_modality == "mixed_frozen"
    metadata = {
        "algorithm": "ATV-Pruning",
        "calibration_modality": args.calibration_modality,
        "algorithm_variant": (
            (
                "paired same-image key-content restatement and answer-free "
                "understanding hint with frozen official selection"
            )
            if is_mixed_frozen
            else (
                "text-only zero-visual-token ablation"
                if is_text_only
                else "official multimodal visual-token selection"
            )
        ),
        "official_multimodal_atv": not (is_text_only or is_mixed_frozen),
        "official_atv_weight_metric_and_pruning_order": True,
        "visual_token_selection": (
            "frozen_official_topk_cosine_distance"
            if is_mixed_frozen
            else ("forced_zero" if is_text_only else "topk_cosine_distance")
        ),
        "alpha": None if args.alpha is None else float(args.alpha),
        "alpha_effective": not (is_text_only or is_mixed_frozen),
        "model": args.model,
        "model_path": args.model_path,
        "data_path": args.data_path,
        "task_split_path": args.task_split_path,
        "task_name": args.task_name,
        "nsamples": int(args.nsamples),
        "seed": int(args.seed),
        "sparsity_ratio": float(args.sparsity_ratio),
        "sparsity_type": args.sparsity_type,
        "sample_select": args.sample_select,
        "text_data_path": args.text_data_path if is_mixed_frozen else None,
        "text_task_split_path": (
            args.text_task_split_path if is_mixed_frozen else None
        ),
        "text_task_name": args.text_task_name if is_mixed_frozen else None,
        "text_stream_kind": args.text_stream_kind if is_mixed_frozen else None,
        "text_nsamples": int(args.text_nsamples) if is_mixed_frozen else None,
        "text_sampled_rows_sha256": getattr(
            args, "text_sampled_rows_sha256", None
        ),
        "atv_multimodal_weight": (
            float(args.atv_multimodal_weight) if is_mixed_frozen else None
        ),
        "atv_text_weight": (
            1.0 - float(args.atv_multimodal_weight)
            if is_mixed_frozen
            else None
        ),
        "atv_selection_cache_in": (
            os.path.abspath(args.atv_selection_cache_in)
            if args.atv_selection_cache_in
            else None
        ),
        "atv_selection_cache_out": (
            os.path.abspath(args.atv_selection_cache_out)
            if args.atv_selection_cache_out
            else None
        ),
        "selection_cache_context": getattr(
            pruner, "atv_selection_cache_context", None
        ),
        "mixed_stream_statistics": getattr(
            pruner, "atv_mixed_statistics", None
        ),
        "layer_statistics": getattr(pruner, "atv_layer_stats", []),
        "achieved_llm_sparsity": getattr(pruner, "atv_achieved_llm_sparsity", None),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    path = os.path.join(save_dir, "qwen_atv_metadata.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_tamp_metadata(save_dir, args, pruner):
    if args.prune_method != "tamp" or not save_dir:
        return

    is_text_only = args.calibration_modality == "text"
    metadata = {
        "algorithm": "TAMP",
        "calibration_modality": args.calibration_modality,
        "algorithm_variant": (
            "single-modality text reduction"
            if is_text_only
            else "published multimodal AMIA + DAS"
        ),
        "official_multimodal_tamp": not is_text_only,
        "model": args.model,
        "model_path": args.model_path,
        "data_path": args.data_path,
        "task_split_path": args.task_split_path,
        "task_name": args.task_name,
        "nsamples": int(args.nsamples),
        "seed": int(args.seed),
        "sparsity_ratio": float(args.sparsity_ratio),
        "sparsity_type": args.sparsity_type,
        "sample_select": args.sample_select,
        "token_selection": "amia",
        "score_method": "density_sum",
        "sparsity_ratio_granularity": "layer",
        "max_sparsity_per_layer": float(args.max_sparsity_per_layer),
        "text_das_definition": "s = s_l" if is_text_only else None,
        "text_das_importance": "3 * (1 - s_l)" if is_text_only else None,
        "text_amia_definition": (
            "AMIA over valid language tokens; absent visual terms are excluded"
            if is_text_only
            else None
        ),
        "das_budget_rounding": (
            "subtract rounded keep-budget overshoot; assert exact global keep "
            "count and per-layer cap"
        ),
        "layer_sparsity": getattr(pruner, "tamp_layer_sparsity", None),
        "density_statistics": getattr(pruner, "tamp_density_stats", []),
        "allocation_statistics": getattr(pruner, "tamp_allocation_stats", None),
        "achieved_llm_sparsity": getattr(pruner, "tamp_achieved_llm_sparsity", None),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    path = os.path.join(save_dir, "qwen_tamp_metadata.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, help='LVLM model')
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--task_split_path", type=str, default=None)
    parser.add_argument("--task_name", type=str, default=None)
    parser.add_argument("--image_folder", type=str, default="")
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration samples.') 
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4"])
    parser.add_argument("--prune_method", type=str)
    parser.add_argument('--alpha', type=float, default=None, help='alpha parameter for ATV-Pruning')
    parser.add_argument(
        "--max_sparsity_per_layer",
        type=float,
        default=None,
        help=(
            "DAS per-layer sparsity cap for TAMP. Defaults to target sparsity "
            "+ 0.1, capped at 1.0."
        ),
    )
    parser.add_argument("--sample_select", default="random", type=str )
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    parser.add_argument('--model', type=str, choices=["qwen2.5-vl-7b", "qwen2-vl-7b"])
    parser.add_argument(
        "--calibration_modality",
        type=str,
        default="multimodal",
        choices=("multimodal", "text", "mixed_frozen"),
        help=(
            "Use multimodal ShareGPT4V-style calibration, or pure-text "
            "calibration. mixed_frozen extends official multimodal ATV with "
            "an independent text stream while reusing a frozen official "
            "visual-token selection cache."
        ),
    )
    parser.add_argument(
        "--text_data_path",
        type=str,
        default=None,
        help="Independent pure-text JSON used by mixed_frozen ATV.",
    )
    parser.add_argument(
        "--text_task_split_path",
        type=str,
        default=None,
        help="Optional task split JSON for the independent text stream.",
    )
    parser.add_argument(
        "--text_task_name",
        type=str,
        default="self_generated",
        help="Task name for the independent text stream.",
    )
    parser.add_argument(
        "--text_stream_kind",
        choices=("same_image_hints", "independent_text"),
        default="same_image_hints",
        help="Provenance of the added text stream in mixed_frozen ATV.",
    )
    parser.add_argument(
        "--text_nsamples",
        type=int,
        default=128,
        help="Number of independent text samples in mixed_frozen ATV.",
    )
    parser.add_argument(
        "--atv_multimodal_weight",
        type=float,
        default=0.5,
        help=(
            "Convex-combination weight for the original multimodal ATV "
            "activation statistic. The independent text stream receives "
            "1 - this value."
        ),
    )
    parser.add_argument(
        "--atv_selection_cache_in",
        type=str,
        default=None,
        help="Frozen visual-token index cache from a paired official ATV run.",
    )
    parser.add_argument(
        "--atv_selection_cache_out",
        type=str,
        default=None,
        help="Write official multimodal ATV visual-token indices to this JSON.",
    )

    args = parser.parse_args()
    if args.calibration_modality == "text" and args.prune_method not in ("atv", "tamp"):
        parser.error("--calibration_modality text is implemented only for ATV/TAMP")
    if args.prune_method == "atv" and args.alpha is None:
        args.alpha = 1.0
    if args.calibration_modality == "mixed_frozen":
        if args.prune_method != "atv":
            parser.error("--calibration_modality mixed_frozen requires --prune_method atv")
        if not args.text_data_path:
            parser.error("mixed_frozen requires --text_data_path")
        if args.text_nsamples <= 0:
            parser.error("mixed_frozen requires --text_nsamples > 0")
        if (
                args.text_stream_kind == "same_image_hints"
                and args.text_nsamples != args.nsamples
        ):
            parser.error(
                "same_image_hints requires --text_nsamples == --nsamples "
                "for one-to-one source-image coverage"
            )
        if not np.isfinite(args.atv_multimodal_weight) or not (
                0 < args.atv_multimodal_weight < 1
        ):
            parser.error("mixed_frozen requires 0 < --atv_multimodal_weight < 1")
        if not args.atv_selection_cache_in:
            parser.error("mixed_frozen requires --atv_selection_cache_in")
        if args.atv_selection_cache_out:
            parser.error(
                "mixed_frozen loads a cache and cannot also use "
                "--atv_selection_cache_out"
            )
    elif args.atv_selection_cache_in:
        parser.error(
            "--atv_selection_cache_in is valid only with "
            "--calibration_modality mixed_frozen"
        )
    if args.atv_selection_cache_out and not (
            args.prune_method == "atv"
            and args.calibration_modality == "multimodal"
    ):
        parser.error(
            "--atv_selection_cache_out requires official multimodal ATV"
        )
    if args.prune_method == "tamp":
        if not 0 < args.sparsity_ratio < 1:
            parser.error("TAMP requires --sparsity_ratio strictly between 0 and 1")
        if args.sparsity_type != "unstructured":
            parser.error(
                "TAMP DAS assigns a distinct sparsity to each Linear, so this "
                "implementation requires --sparsity_type unstructured"
            )
        if args.max_sparsity_per_layer is None:
            args.max_sparsity_per_layer = min(1.0, args.sparsity_ratio + 0.1)
        elif (
            not np.isfinite(args.max_sparsity_per_layer)
            or args.max_sparsity_per_layer < args.sparsity_ratio
            or args.max_sparsity_per_layer > 1
        ):
            parser.error(
                "TAMP requires --max_sparsity_per_layer to be finite, at least "
                "the target sparsity, and at most 1"
            )
        mode = (
            "single-modality reduction: Text-AMIA; Text-DAS s=s_l and "
            "importance 3*(1-s_l)"
            if args.calibration_modality == "text"
            else "published multimodal AMIA + DAS"
        )
        print(
            "TAMP enabled ("
            f"{mode}; max_sparsity_per_layer={args.max_sparsity_per_layer:.6f})"
        )

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    # Model & processor loading
    print(args.model)
    if args.model == 'qwen2.5-vl-7b':
        model_path = args.model_path or 'Qwen/Qwen2.5-VL-7B-Instruct'
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto", device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(model_path)
    elif args.model == 'qwen2-vl-7b':
        model_path = args.model_path or 'Qwen/Qwen2-VL-7B-Instruct'
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto", device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(model_path)
    else:
        raise NotImplementedError

    orig_total_size = sum(
        param.numel() for param in model.parameters()
    )

    args.is_multimodal = args.calibration_modality != "text"

    # Dataloader
    # System prompt for LVLM

    if args.calibration_modality == "mixed_frozen":
        multimodal_data_args = argparse.Namespace(**vars(args))
        multimodal_data_args.calibration_modality = "multimodal"
        dataloader = create_qwen2vl_dataloader(
            processor, data_args=multimodal_data_args
        )

        text_data_args = argparse.Namespace(**vars(args))
        text_data_args.calibration_modality = "text"
        text_data_args.data_path = args.text_data_path
        text_data_args.task_split_path = args.text_task_split_path
        text_data_args.task_name = args.text_task_name
        text_data_args.nsamples = args.text_nsamples
        text_data_args.image_folder = ""
        text_dataloader = create_qwen2vl_dataloader(
            processor, data_args=text_data_args
        )
        if args.text_stream_kind == "same_image_hints":
            multimodal_indices = sorted(
                dataloader.dataset.sampled_indices
            )
            hint_indices = [
                row.get("source_record_index")
                for row in text_dataloader.dataset.list_data_dict
            ]
            if any(index is None for index in hint_indices):
                raise ValueError(
                    "same_image_hints rows must record source_record_index."
                )
            hint_indices = sorted(hint_indices)
            if hint_indices != multimodal_indices:
                raise ValueError(
                    "The same-image hint stream does not cover exactly the "
                    "multimodal rows selected by the paired official ATV run: "
                    f"hints={hint_indices}, multimodal={multimodal_indices}."
                )
            multimodal_images = {
                index: row.get("image")
                for index, row in zip(
                    dataloader.dataset.sampled_indices,
                    dataloader.dataset.list_data_dict,
                )
            }
            for row in text_dataloader.dataset.list_data_dict:
                source_index = row["source_record_index"]
                if row.get("source_image") != multimodal_images[source_index]:
                    raise ValueError(
                        "same_image_hints source-image mismatch for row "
                        f"{source_index}: {row.get('source_image')!r} != "
                        f"{multimodal_images[source_index]!r}."
                    )
        args.text_sampled_rows_sha256 = _sha256_json(
            text_dataloader.dataset.list_data_dict
        )
    else:
        dataloader = create_qwen2vl_dataloader(processor, data_args=args)
        text_dataloader = None

    selection_cache_context = None
    if args.prune_method == "atv" and (
            args.atv_selection_cache_in or args.atv_selection_cache_out
    ):
        selection_cache_context = _atv_selection_context(
            args, dataloader, model_path
        )

    assert args.sparsity_ratio != 0
    print("pruning starts")
    if args.prune_method in ['wanda', 'tamp', 'atv']:
        pruner = ActivationAwarePruner(
            model=model,
            data_loader=dataloader,
            sparsity_ratio=args.sparsity_ratio,
            pruning_method=args.prune_method,
            num_samples=args.nsamples,
            prune_n=prune_n,
            prune_m=prune_m,
            # locate llm backbone in the LVLM
            model_prefix='language_model',
            module_to_process='language_model.layers',
            alpha=args.alpha,
            calibration_mode=(
                "text_only"
                if args.calibration_modality == "text"
                else (
                    "mixed_frozen"
                    if args.calibration_modality == "mixed_frozen"
                    else "multimodal"
                )
            ),
            max_sparsity_per_layer=args.max_sparsity_per_layer,
            text_data_loader=text_dataloader,
            text_num_samples=(
                args.text_nsamples
                if args.calibration_modality == "mixed_frozen"
                else 0
            ),
            atv_multimodal_weight=args.atv_multimodal_weight,
            atv_selection_cache_in=args.atv_selection_cache_in,
            atv_selection_cache_out=args.atv_selection_cache_out,
            atv_selection_cache_context=selection_cache_context,
            )
    else:
        raise NotImplementedError

    model = pruner.prune()

    pruned_total_size = sum(
        (param != 0).float().sum() for param in model.parameters()
    )
    print(f"Remaining Proportion: {pruned_total_size / orig_total_size * 100}%")

    # Save pruned model
    if args.save_model:
        model.save_pretrained(args.save_model)
        processor.save_pretrained(args.save_model)
        write_atv_metadata(args.save_model, args, pruner)
        write_tamp_metadata(args.save_model, args, pruner)


if __name__ == '__main__':
    main()
