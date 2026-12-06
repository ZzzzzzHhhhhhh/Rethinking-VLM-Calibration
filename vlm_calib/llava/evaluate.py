import argparse
import json
import math
import os 
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from importlib.metadata import version

from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from llava.pruners.wanda_pruner import (
    LLaVALayerATVPruner,
    LLaVALayerWandaPruner,
)
from llava.pruners.sparsegpt_pruner import LLaVALayerSparseGPTPruner
from llava.pruners.magnitude_pruner import LLaVALayerMagnitudePruner
from llava.pruners.data_loader import create_data_loader
from llava import conversation as conversation_lib

print('torch', version('torch'))
print('transformers', version('transformers'))
print('accelerate', version('accelerate'))
print('# of gpus: ', torch.cuda.device_count())


def compute_linear_sparsity(model, module_prefix):
    zero_parameters = 0
    total_parameters = 0
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not name.startswith(module_prefix):
            continue
        weights = module.weight.detach()
        zero_parameters += int((weights == 0).sum().item())
        total_parameters += weights.numel()
    return (
        float(zero_parameters) / total_parameters if total_parameters else 0.0
    )


def compute_llm_linear_sparsity(model):
    return compute_linear_sparsity(model, "model.layers.")


def compute_vit_linear_sparsity(model):
    return compute_linear_sparsity(
        model,
        "model.vision_tower.vision_tower.vision_model.encoder.layers.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, help='LVLM model')
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--task_split_path", type=str, default=None)
    parser.add_argument("--task_name", type=str, default=None)
    parser.add_argument("--image_folder", type=str, default="")
    parser.add_argument("--is_multimodal", action="store_true")
    parser.add_argument(
        "--calibration_modality",
        type=str,
        choices=["multimodal", "text"],
        default="multimodal",
        help=(
            "Calibration input modality. 'text' bypasses the vision tower and "
            "creates an all-language token mask for Text-AMIA/Text-DAS or the "
            "explicit zero-visual-token ATV ablation."
        ),
    )
    parser.add_argument("--conv_mode", type=str, default="llava_v1")  # version
    
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration samples.')  # batch size
    parser.add_argument('--llm_sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument('--vit_sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, choices=["unstructured", "4:8", "2:4"])
    parser.add_argument(
        "--prune_method",
        type=str,
        choices=["wanda", "sparsegpt", "magnitude", "atv", "tamp"],
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="ATV alpha for selecting salient visual tokens.",
    )
    parser.add_argument("--sample_select", default="random", type=str )
    parser.add_argument('--use_variant', action="store_true", help="whether to use the wanda variant described in the appendix")
    parser.add_argument('--save', type=str, default=None, help='Path to save results.')
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    # parser.add_argument('--approach_for_sparsity', type=str, default=None)
    # parser.add_argument('--num_samples_for_first_stage', type=int, default=128)
    # parser.add_argument('--aggregate_method', type=str, default="avg")
    parser.add_argument('--sparsity_ratio_granularity', type=str, default=None)
    parser.add_argument(
        "--max_sparsity_per_layer",
        type=float,
        default=None,
        help=(
            "DAS per-layer sparsity cap. TAMP defaults to target sparsity + "
            "0.1 (capped at 1.0); other methods retain the legacy 0.8 default."
        ),
    )
    parser.add_argument('--score_method', type=str, default="GradOnly_sum")
    parser.add_argument('--num_noise', type=int, default=1)
    parser.add_argument('--sparsity_dict', type=str, default=None)
    parser.add_argument('--iteration', type=int, default=1)
    parser.add_argument('--dataset_type', type=str, default=None)
    parser.add_argument('--token_selection', type=str, default='naive', 
                        choices=["naive",
                                 "amia",
                                 "atv"])
    
    args = parser.parse_args()

    requested_prune_method = args.prune_method
    using_tamp_alias = requested_prune_method == "tamp"
    if using_tamp_alias:
        if not math.isfinite(args.llm_sparsity_ratio) or not (
            0 < args.llm_sparsity_ratio < 1
        ):
            parser.error(
                "TAMP requires --llm_sparsity_ratio strictly between 0 and 1"
            )
        if args.vit_sparsity_ratio != 0:
            parser.error(
                "TAMP on LLaVA-NeXT prunes model.layers only; "
                "--vit_sparsity_ratio must be 0"
            )
        if args.sparsity_type != "unstructured":
            parser.error(
                "TAMP DAS assigns a distinct sparsity to each Linear, so this "
                "implementation requires --sparsity_type unstructured"
            )
        if args.calibration_modality == "text" and args.is_multimodal:
            parser.error(
                "Text-TAMP must not combine --calibration_modality text with "
                "--is_multimodal"
            )

        if args.max_sparsity_per_layer is None:
            args.max_sparsity_per_layer = min(
                1.0, args.llm_sparsity_ratio + 0.1
            )
        elif (
            not math.isfinite(args.max_sparsity_per_layer)
            or args.max_sparsity_per_layer < args.llm_sparsity_ratio
            or args.max_sparsity_per_layer > 1
        ):
            parser.error(
                "TAMP requires --max_sparsity_per_layer to be finite, at "
                "least the target sparsity, and at most 1"
            )

        # TAMP is implemented by the Wanda pruning kernel, but its public
        # alias fixes all three algorithm-defining choices so it cannot
        # silently become naive/uniform Wanda through a missing CLI flag.
        args.token_selection = "amia"
        args.score_method = "density_sum"
        args.sparsity_ratio_granularity = "layer"
        args.prune_method = "wanda"
        mode = (
            "single-modality reduction: AMIA over valid text tokens; "
            "DAS similarity s=s_l and importance 3*(1-s_l)"
            if args.calibration_modality == "text"
            else "published multimodal AMIA + DAS"
        )
        print(
            "TAMP alias enabled ("
            f"{mode}; max_sparsity_per_layer="
            f"{args.max_sparsity_per_layer:.6f})"
        )

    if args.max_sparsity_per_layer is None:
        args.max_sparsity_per_layer = 0.8

    if args.prune_method == "atv":
        if not math.isfinite(args.alpha) or args.alpha < 0:
            parser.error("--alpha must be finite and non-negative for ATV")
        if args.llm_sparsity_ratio <= 0 or args.llm_sparsity_ratio >= 1:
            parser.error(
                "ATV requires --llm_sparsity_ratio strictly between 0 and 1"
            )
        if args.vit_sparsity_ratio != 0:
            parser.error("ATV requires --vit_sparsity_ratio 0")
        if args.sparsity_ratio_granularity not in (None, "none"):
            parser.error(
                "ATV uses uniform sparsity; omit "
                "--sparsity_ratio_granularity or set it to none"
            )
        if args.sparsity_dict is not None:
            parser.error("ATV uniform pruning does not accept --sparsity_dict")
    if args.calibration_modality == "text":
        if args.vit_sparsity_ratio != 0:
            parser.error(
                "Pure-text calibration can only prune the language backbone; "
                "--vit_sparsity_ratio must be 0."
            )
        if args.token_selection == "atv" and args.prune_method != "atv":
            parser.error(
                "Text-only ATV must use --prune_method atv; do not combine "
                "--token_selection atv with another pruning method."
            )
        if args.prune_method == "atv":
            print(
                "ATV calibration mode: text_only_zero_visual "
                "(vision tower bypassed, k=0, padding excluded)"
            )

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        assert args.llm_sparsity_ratio == 0.5 or args.vit_sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)
    orig_total_size = sum(
        param.numel() for param in model.parameters()
    )

    model._calibration_require_full_qa = True
    args.image_grid_pinpoints = model.config.image_grid_pinpoints
    args.image_aspect_ratio = model.config.image_aspect_ratio
    args.mm_use_im_start_end = model.config.mm_use_im_start_end
    args.is_multimodal = args.calibration_modality == "multimodal"

    # Dataloader
    # System prompt for LVLM
    if args.conv_mode in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_mode]
    else:
        conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    dataloader = create_data_loader(tokenizer=tokenizer, image_processor=image_processor,
                                    data_args=args)
    
    if args.llm_sparsity_ratio != 0 or args.vit_sparsity_ratio != 0:
        print("pruning starts")
        if args.prune_method == "wanda":
            pruner = LLaVALayerWandaPruner(
                model=model,
                data_loader=dataloader,
                llm_sparsity_ratio=args.llm_sparsity_ratio,
                vit_sparsity_ratio=args.vit_sparsity_ratio,
                llm_pruning_method=args.prune_method,
                vit_pruning_method=args.prune_method,
                num_samples=args.nsamples,
                num_data_first_stage=args.nsamples,
                prune_n=prune_n,
                prune_m=prune_m,
                vit_model_prefix='model.vision_tower.vision_tower.vision_model.encoder',
                llm_model_prefix='model',
                score_method=args.score_method,
                sparsity_ratio_granularity=args.sparsity_ratio_granularity,
                max_sparsity_per_layer=args.max_sparsity_per_layer,
                num_noise=args.num_noise,
                sparsity_dict=args.sparsity_dict,
                iteration=args.iteration,
                token_selection=args.token_selection,
                )
        elif args.prune_method == "atv":
            pruner = LLaVALayerATVPruner(
                model=model,
                data_loader=dataloader,
                llm_sparsity_ratio=args.llm_sparsity_ratio,
                vit_sparsity_ratio=0,
                llm_pruning_method=args.prune_method,
                vit_pruning_method=args.prune_method,
                num_samples=args.nsamples,
                prune_n=prune_n,
                prune_m=prune_m,
                vit_model_prefix='model.vision_tower.vision_tower.vision_model.encoder',
                llm_model_prefix='model',
                score_method=args.score_method,
                sparsity_ratio_granularity=None,
                max_sparsity_per_layer=args.max_sparsity_per_layer,
                num_noise=args.num_noise,
                sparsity_dict=None,
                iteration=args.iteration,
                alpha=args.alpha,
                calibration_mode=(
                    "text_only"
                    if args.calibration_modality == "text"
                    else "multimodal"
                ),
            )
        elif args.prune_method == "sparsegpt":
            pruner = LLaVALayerSparseGPTPruner(
                model=model,
                data_loader=dataloader,
                llm_sparsity_ratio=args.llm_sparsity_ratio,
                vit_sparsity_ratio=args.vit_sparsity_ratio,
                llm_pruning_method=args.prune_method,
                vit_pruning_method=args.prune_method,
                num_samples=args.nsamples,
                prune_n=prune_n,
                prune_m=prune_m,
                vit_model_prefix='model.vision_tower.vision_tower.vision_model.encoder',
                llm_model_prefix='model',
                score_method=args.score_method,
                sparsity_ratio_granularity=args.sparsity_ratio_granularity,
                max_sparsity_per_layer=args.max_sparsity_per_layer,
                num_noise=args.num_noise,
                sparsity_dict=args.sparsity_dict,
                iteration=args.iteration,
                token_selection=args.token_selection,
            )
        elif args.prune_method == "magnitude":
            print('magnitude based pruning start')
            pruner = LLaVALayerMagnitudePruner(
                model=model,
                data_loader=dataloader,
                llm_sparsity_ratio=args.llm_sparsity_ratio,
                vit_sparsity_ratio=args.vit_sparsity_ratio,
                llm_pruning_method=args.prune_method,
                vit_pruning_method=args.prune_method,
                num_samples=args.nsamples,
                prune_n=prune_n,
                prune_m=prune_m,
                vit_model_prefix='model.vision_tower.vision_tower.vision_model.encoder',
                llm_model_prefix='model',
                score_method=args.score_method,
                sparsity_ratio_granularity=args.sparsity_ratio_granularity,
                max_sparsity_per_layer=args.max_sparsity_per_layer,
                num_noise=args.num_noise,
                sparsity_dict=args.sparsity_dict,
                iteration=args.iteration,
                token_selection=args.token_selection,
            )
        
        model, sparsity_dict = pruner.prune()
        if args.prune_method == "atv":
            print(
                "ATV achieved LLM linear sparsity: "
                f"{pruner.atv_achieved_llm_sparsity:.12f}"
            )
    
    distilled_total_size = sum(
        (param != 0).float().sum() for param in model.parameters()
    )
    print(f"Remaining Proportion: {distilled_total_size / orig_total_size * 100}%")

    # Save pruned model
    if args.save_model:
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)

        if sparsity_dict is not None and isinstance(sparsity_dict, dict):
            import yaml
            with open(os.path.join(args.save_model,"sparity_dict.yaml"),"w") as f:
                yaml.dump(sparsity_dict, f)

        if using_tamp_alias:
            tamp_metadata = {
                "algorithm": "TAMP",
                "algorithm_variant": (
                    "single-modality text reduction"
                    if args.calibration_modality == "text"
                    else "published multimodal AMIA + DAS"
                ),
                "official_multimodal_tamp": (
                    args.calibration_modality == "multimodal"
                ),
                "model": model_name,
                "calibration_answer_protocol": "reference_answer_forward_v1",
                "calibration_modality": args.calibration_modality,
                "calibration_data": os.path.abspath(args.data_path),
                "calibration_task": args.task_name,
                "task_split_path": (
                    os.path.abspath(args.task_split_path)
                    if args.task_split_path
                    else None
                ),
                "num_samples": args.nsamples,
                "seed": args.seed,
                "sample_select": args.sample_select,
                "prune_method_requested": requested_prune_method,
                "prune_kernel": args.prune_method,
                "token_selection": args.token_selection,
                "score_method": args.score_method,
                "sparsity_ratio_granularity": (
                    args.sparsity_ratio_granularity
                ),
                "max_sparsity_per_layer": args.max_sparsity_per_layer,
                "target_llm_sparsity": args.llm_sparsity_ratio,
                "achieved_llm_linear_sparsity": (
                    compute_llm_linear_sparsity(model)
                ),
                "vit_sparsity_ratio": args.vit_sparsity_ratio,
                "sparsity_type": args.sparsity_type,
                "das_budget_rounding": (
                    "subtract rounded keep-budget overshoot; assert exact "
                    "global keep count and per-layer cap"
                ),
                "text_das_definition": (
                    "s = s_l"
                    if args.calibration_modality == "text"
                    else None
                ),
                "text_das_importance": (
                    "3 * (1 - s_l)"
                    if args.calibration_modality == "text"
                    else None
                ),
            }
            with open(
                os.path.join(args.save_model, "tamp_metadata.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    tamp_metadata, handle, ensure_ascii=False, indent=2
                )

        if args.prune_method == "atv":
            atv_metadata = {
                "algorithm": "ATV-Pruning",
                "algorithm_variant": (
                    "text-only zero-visual-token ablation"
                    if args.calibration_modality == "text"
                    else "official multimodal token selection"
                ),
                "official_multimodal_atv": (
                    args.calibration_modality == "multimodal"
                ),
                "model": model_name,
                "calibration_answer_protocol": "reference_answer_forward_v1",
                "calibration_modality": args.calibration_modality,
                "calibration_data": os.path.abspath(args.data_path),
                "calibration_task": args.task_name,
                "task_split_path": (
                    os.path.abspath(args.task_split_path)
                    if args.task_split_path
                    else None
                ),
                "num_samples": args.nsamples,
                "seed": args.seed,
                "alpha": args.alpha,
                "alpha_effective": (
                    args.calibration_modality == "multimodal"
                ),
                "visual_token_selection": (
                    "forced_zero"
                    if args.calibration_modality == "text"
                    else "atv_cosine_topk"
                ),
                "padding_mask_applied_to_activation_statistics": True,
                "target_llm_sparsity": args.llm_sparsity_ratio,
                "achieved_llm_linear_sparsity": (
                    pruner.atv_achieved_llm_sparsity
                ),
                "sparsity_type": args.sparsity_type,
                "uniform_sparsity": True,
                "layer_statistics": pruner.atv_layer_stats,
            }
            with open(
                os.path.join(args.save_model, "atv_metadata.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(atv_metadata, handle, ensure_ascii=False, indent=2)

        if requested_prune_method == "wanda":
            pure_wanda_contract = (
                args.token_selection == "naive"
                and args.sparsity_ratio_granularity in (None, "none")
                and args.sparsity_dict is None
                and not args.use_variant
            )
            wanda_metadata = {
                "algorithm": "Wanda",
                "implementation": "LLaVA adapter of locuslab/wanda",
                "model": model_name,
                "calibration_answer_protocol": "reference_answer_forward_v1",
                "calibration_modality": args.calibration_modality,
                "calibration_data": os.path.abspath(args.data_path),
                "calibration_task": args.task_name,
                "task_split_path": (
                    os.path.abspath(args.task_split_path)
                    if args.task_split_path
                    else None
                ),
                "num_samples": args.nsamples,
                "seed": args.seed,
                "sample_select": args.sample_select,
                "prune_method_requested": requested_prune_method,
                "prune_kernel": args.prune_method,
                "token_selection": args.token_selection,
                "sparsity_ratio_granularity": (
                    args.sparsity_ratio_granularity
                ),
                "sparsity_dict": args.sparsity_dict,
                "use_variant": args.use_variant,
                "pure_wanda_contract": pure_wanda_contract,
                "target_llm_sparsity": args.llm_sparsity_ratio,
                "achieved_llm_linear_sparsity": (
                    compute_llm_linear_sparsity(model)
                ),
                "target_vit_sparsity": args.vit_sparsity_ratio,
                "achieved_vit_linear_sparsity": (
                    compute_vit_linear_sparsity(model)
                ),
                "sparsity_type": args.sparsity_type,
                "tamp_components": {
                    "amia": False,
                    "das": False,
                    "atv": False,
                },
            }
            with open(
                os.path.join(args.save_model, "wanda_metadata.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    wanda_metadata, handle, ensure_ascii=False, indent=2
                )

        if requested_prune_method == "sparsegpt":
            pure_sparsegpt_contract = (
                args.token_selection == "naive"
                and args.sparsity_ratio_granularity in (None, "none")
                and args.sparsity_dict is None
                and not args.use_variant
            )
            sparsegpt_metadata = {
                "algorithm": "SparseGPT",
                "implementation": (
                    "TAMP LLaVA adapter of IST-DASLab/sparsegpt"
                ),
                "model": model_name,
                "calibration_answer_protocol": "reference_answer_forward_v1",
                "calibration_modality": args.calibration_modality,
                "calibration_data": os.path.abspath(args.data_path),
                "calibration_task": args.task_name,
                "task_split_path": (
                    os.path.abspath(args.task_split_path)
                    if args.task_split_path
                    else None
                ),
                "num_samples": args.nsamples,
                "seed": args.seed,
                "sample_select": args.sample_select,
                "prune_method_requested": requested_prune_method,
                "prune_kernel": args.prune_method,
                "token_selection": args.token_selection,
                "sparsity_ratio_granularity": (
                    args.sparsity_ratio_granularity
                ),
                "sparsity_dict": args.sparsity_dict,
                "use_variant": args.use_variant,
                "pure_sparsegpt_contract": pure_sparsegpt_contract,
                "target_llm_sparsity": args.llm_sparsity_ratio,
                "achieved_llm_linear_sparsity": (
                    compute_llm_linear_sparsity(model)
                ),
                "target_vit_sparsity": args.vit_sparsity_ratio,
                "achieved_vit_linear_sparsity": (
                    compute_vit_linear_sparsity(model)
                ),
                "sparsity_type": args.sparsity_type,
                "tamp_components": {
                    "amia": False,
                    "das": False,
                    "atv": False,
                },
            }
            with open(
                os.path.join(args.save_model, "sparsegpt_metadata.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    sparsegpt_metadata, handle, ensure_ascii=False, indent=2
                )

        if args.calibration_modality == "text":
            is_text_tamp = (
                using_tamp_alias
                or (
                    args.prune_method == "wanda"
                    and args.token_selection == "amia"
                    and args.score_method == "density_sum"
                    and args.sparsity_ratio_granularity == "layer"
                )
            )
            is_text_atv = args.prune_method == "atv"
            text_tamp_metadata = {
                "algorithm": (
                    "ATV-Pruning"
                    if is_text_atv
                    else (
                        "TAMP-Text"
                        if is_text_tamp
                        else "text-calibrated pruning"
                    )
                ),
                "algorithm_status": (
                    "text-only zero-visual-token ablation"
                    if is_text_atv
                    else (
                        "single-modality reduction"
                        if is_text_tamp
                        else "non-TAMP text calibration"
                    )
                ),
                "model": model_name,
                "calibration_modality": "text",
                "calibration_data": os.path.abspath(args.data_path),
                "calibration_task": args.task_name,
                "task_split_path": (
                    os.path.abspath(args.task_split_path)
                    if args.task_split_path
                    else None
                ),
                "num_samples": args.nsamples,
                "seed": args.seed,
                "sample_select": args.sample_select,
                "token_selection": args.token_selection,
                "score_method": args.score_method,
                "sparsity_ratio_granularity": args.sparsity_ratio_granularity,
                "prune_method_requested": requested_prune_method,
                "text_das_definition": "s = s_l",
                "text_das_importance": "3 * (1 - s_l)",
                "das_budget_rounding": (
                    "subtract rounded keep-budget overshoot; assert exact "
                    "global keep count and per-layer cap"
                ),
                "text_amia_definition": (
                    "AMIA over valid language tokens; absent visual terms "
                    "are excluded"
                ),
                "atv_text_only_definition": (
                    "all valid non-padding language tokens retained; visual "
                    "token count=0; selected visual token count k=0; visual "
                    "cosine distance and alpha selection are not applicable"
                    if is_text_atv
                    else None
                ),
                "target_llm_sparsity": args.llm_sparsity_ratio,
                "achieved_llm_linear_sparsity": compute_llm_linear_sparsity(
                    model
                ),
                "vit_sparsity_ratio": args.vit_sparsity_ratio,
                "sparsity_type": args.sparsity_type,
            }
            with open(
                os.path.join(args.save_model, "tamp_text_metadata.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    text_tamp_metadata, handle, ensure_ascii=False, indent=2
                )

if __name__ == '__main__':
    main()
