"""Layer-sequential ATV/TAMP orchestration over the native Qwen3 adapter."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from adapter import capture, decoder_output, last_query_attention, propagate, require, targets, tensor_sha
from science import atv_selection, load_science, row_mask


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


@torch.no_grad()
def capture_stream(model, batch_factory, protocol, expected_ids):
    device = next(model.parameters()).device
    samples = []
    for identity, batch in batch_factory():
        require(str(identity) == expected_ids[len(samples)], "Calibration identity/order changed")
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        samples.append(capture(model, batch, identity, protocol))
        print(json.dumps({"capture": len(samples), "id": str(identity), "tokens": int(batch['input_ids'].numel()),
                          "calls": samples[-1].calls}), flush=True)
    require(len(samples) == len(expected_ids), "Incomplete calibration stream")
    return samples


def layer_modules(all_targets, index):
    prefix = f"model.language_model.layers.{index}."
    return {n: m for n, m in all_targets.items() if n.startswith(prefix)}


@torch.no_grad()
def das_pass(model, samples, all_targets, science):
    device = next(model.parameters()).device
    lm = model.model.language_model
    scores, details = {}, []
    for i, layer in enumerate(lm.layers):
        modules = layer_modules(all_targets, i)
        wrappers = {n: science.ActivationDensity(m, layer_id=i, layer_name=n) for n, m in modules.items()}
        current = {}
        handles = []
        def hook(name):
            def collect(module, inp, out):
                sample = current['sample']
                wrappers[name].add_batch(inp[0].detach(), out.detach(), sample.image_mask, sample.valid_mask)
            return collect
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook(name)))
        try:
            for sample in samples:
                current['sample'] = sample
                raw = decoder_output(layer, sample, device)
                sample.hidden = propagate(lm, i, raw, sample).cpu()
        finally:
            for handle in handles:
                handle.remove()
        for name, wrapper in wrappers.items():
            require(wrapper.nsamples == len(samples), "DAS missed calibration samples")
            v, l, vl, defined = wrapper.get_stats()
            score = science.das_diversity_score(v, l, vl, defined)
            scores[name] = score
            details.append(dict(name=name, v_density=v, l_density=l, vl_density=vl,
                                defined_terms=list(defined), score=score, sample_count=wrapper.nsamples))
        print(json.dumps({"phase": "dense_DAS", "layer": i, "samples": len(samples)}), flush=True)
    return scores, details


@torch.no_grad()
def prune_model(model, batch_factory, expected_ids, *, method, protocol, science_path,
                mask_dir, strict=True, alpha=1.0, sparsity=0.5, cap=0.6):
    require(method in ("atv", "tamp"), "Only approved ATV/TAMP methods")
    require(protocol in ("joint", "separate"), "Invalid modality")
    require(sparsity == 0.5 and alpha == 1.0 and cap == 0.6, "Unapproved scientific parameters")
    require(len(expected_ids) in (1, 128), "Only smoke n1 or formal n128")
    require(len(set(expected_ids)) == len(expected_ids), "Duplicate calibration identities")
    require({p.dtype for p in model.parameters()} == {torch.bfloat16}, "Must use BF16 nonquantized model")
    model.eval()
    all_targets, science = targets(model, strict), load_science(science_path)
    device, lm = next(model.parameters()).device, model.model.language_model
    mask_dir = Path(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=False)
    # Hash every tensor before mutation. These are compared after save and reload.
    before = {n: tensor_sha(t) for n, t in model.state_dict().items()}
    ratio, allocation, densities = {n: sparsity for n in all_targets}, None, None
    captures = []
    if method == "tamp":
        samples = capture_stream(model, batch_factory, protocol, expected_ids)
        captures.append([{ "id": s.identity, "calls": s.calls, "input_ids_sha256": tensor_sha(s.input_ids)} for s in samples])
        scores, densities = das_pass(model, samples, all_targets, science)
        ratio, allocation = science.allocate_tamp_layer_sparsity(sparsity, scores,
            {n: m.weight.numel() for n, m in all_targets.items()}, cap)
        del samples
        gc.collect()
    samples = capture_stream(model, batch_factory, protocol, expected_ids)
    captures.append([{ "id": s.identity, "calls": s.calls, "input_ids_sha256": tensor_sha(s.input_ids)} for s in samples])
    if method == "tamp":
        require(captures[0] == captures[1], "TAMP passes differ in order, tokens or visual lifecycle")
    records, selection_stats = [], []
    for i, layer in enumerate(lm.layers):
        modules = layer_modules(all_targets, i)
        selections, attention_scores = [None] * len(samples), [None] * len(samples)
        if method == "atv":
            if protocol == "joint":
                distances = []
                for sample in samples:
                    raw = decoder_output(layer, sample, device)
                    mask = sample.image_mask.to(device)
                    distances.append(1 - F.cosine_similarity(sample.hidden.to(device)[mask], raw[mask], dim=-1))
                selections, stats = atv_selection(distances, [s.image_mask for s in samples],
                                                  [s.valid_mask for s in samples], alpha)
                del distances
                stats['layer'] = i
                selection_stats.append(stats)
            else:
                selections, stats = science.compute_atv_text_only_selection(
                    [s.hidden for s in samples], [s.image_mask for s in samples], [s.valid_mask for s in samples])
                stats['layer'] = i
                selection_stats.append(stats)
        else:
            # Compute attention before installing Linear-statistics hooks, so
            # Q/K projection calls are not accidentally counted twice.
            attention_scores = [last_query_attention(layer, s, device) for s in samples]
        wrappers = {n: (science.WrappedATV(m, i, n, "multimodal" if protocol == "joint" else "text_only")
                        if method == "atv" else science.AdaptiveMultimodalInputActivation(m, i, n))
                    for n, m in modules.items()}
        current, handles = {}, []
        observed = {n: 0 for n in modules}
        def hook(name):
            def collect(module, inp, out):
                j, sample = current['index'], current['sample']
                wrappers[name].add_batch(inp=inp[0].detach(), out=out.detach(), image_mask=sample.image_mask,
                    score=attention_scores[j], selected_idxs=selections[j], token_attention_mask=sample.valid_mask)
                observed[name] += 1
            return collect
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook(name)))
        try:
            for j, sample in enumerate(samples):
                current.update(index=j, sample=sample)
                decoder_output(layer, sample, device)
        finally:
            for handle in handles:
                handle.remove()
        require(all(n == len(samples) for n in observed.values()), "Activation hooks missed/doubled samples")
        for name, module in modules.items():
            mask = row_mask(module.weight.detach(), wrappers[name].scaler_row, ratio[name])
            expected_per_row = int(module.weight.shape[1] * ratio[name])
            require(bool((mask.sum(1) == expected_per_row).all()), "Incorrect per-row mask budget")
            packed = np.packbits(mask.cpu().numpy().reshape(-1), bitorder="little").tobytes()
            path = mask_dir / (name + ".maskbits")
            with path.open("xb") as f:
                f.write(packed)
            import hashlib
            record = dict(name=name, shape=list(module.weight.shape), ratio=ratio[name],
                          expected_mask_per_row=expected_per_row, mask_count=int(mask.sum()),
                          mask_file=path.name, mask_sha256=hashlib.sha256(packed).hexdigest(),
                          dense_sha256=before[name], unmasked_preexisting_zeros=int(((module.weight == 0) & ~mask).sum()))
            module.weight[mask] = 0
            record.update(saved_sha256=tensor_sha(module.weight), observed_zeros=int((module.weight == 0).sum()))
            records.append(record)
            del mask, packed
        for sample in samples:
            raw = decoder_output(layer, sample, device)
            sample.hidden = propagate(lm, i, raw, sample).cpu()
        print(json.dumps({"phase": "prune", "method": method, "protocol": protocol, "layer": i,
                          "target_linears_done": len(records)}), flush=True)
        del wrappers, selections, attention_scores
    after = {n: tensor_sha(t) for n, t in model.state_dict().items()}
    for name in before:
        if name not in all_targets:
            require(before[name] == after[name], "Non-target changed: " + name)
    total = sum(m.weight.numel() for m in all_targets.values())
    return dict(method=method, protocol=protocol, samples=len(expected_ids), ordered_ids=expected_ids,
                target_linears=len(records), total_tensors=len(before), non_target_tensors=len(before)-len(records),
                target_elements=total, observed_target_zeros=sum(r['observed_zeros'] for r in records),
                mask_count=sum(r['mask_count'] for r in records), actual_target_sparsity=sum(r['observed_zeros'] for r in records)/total,
                mask_sparsity=sum(r['mask_count'] for r in records)/total, tensor_hashes=after, dense_tensor_hashes=before,
                masks=records, captures=captures, das_allocation=allocation, das_densities=densities,
                atv_selection=selection_stats, atv_output_boundary="pre_deepstack", propagation="native_deepstack",
                all_non_target_hashes_unchanged=True, gpu_reload_validated=False)
