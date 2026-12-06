"""Independent saved-tensor audit. Actual masks, not an approximate tolerance."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from adapter import TARGET_RE, tensor_sha, targets
from artifacts import require, sha, write_new
from science import load_science


class TensorStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        paths = sorted(self.directory.glob('*.safetensors'))
        require(paths, 'No saved safetensors')
        self.mapping = {}
        for path in paths:
            with safe_open(path, framework='pt', device='cpu') as f:
                for name in f.keys():
                    require(name not in self.mapping, 'Duplicate saved tensor')
                    self.mapping[name] = path
        index = self.directory/'model.safetensors.index.json'
        if index.exists():
            recorded = json.loads(index.read_text())['weight_map']
            require(recorded == {k: v.name for k, v in self.mapping.items()}, 'Shard index differs')

    def get(self, name):
        with safe_open(self.mapping[name], framework='pt', device='cpu') as f:
            return f.get_tensor(name)


def audit(directory, dense, report, mask_dir, science_path, strict=True):
    saved, original = TensorStore(directory), TensorStore(dense)
    names = set(original.mapping)
    require(set(saved.mapping) == names == set(report['tensor_hashes']) == set(report['dense_tensor_hashes']),
            'Tensor inventory mismatch')
    target_names = {n for n in names if TARGET_RE.fullmatch(n)}
    rows = {r['name']: r for r in report['masks']}
    require(len(rows) == len(report['masks']) and set(rows) == target_names, 'Target mask inventory mismatch')
    if strict:
        require(len(names) == 750 and len(rows) == 252 and report['target_elements'] == 6945767424,
                'Not approved Qwen3 8B inventory')
    require(report['method'] in ('atv', 'tamp') and report['protocol'] in ('joint', 'separate'), 'Invalid method')
    require(report['samples'] in (1, 128) and len(report['ordered_ids']) == report['samples'], 'Invalid n')
    ratios = {n: .5 for n in rows}
    if report['method'] == 'tamp':
        science = load_science(science_path)
        densities = report['das_densities']
        require(len(densities) == len(rows) and {d['name'] for d in densities} == set(rows), 'Missing DAS')
        scores = {d['name']: science.das_diversity_score(d['v_density'], d['l_density'],
                   d['vl_density'], d['defined_terms']) for d in densities}
        require(all(scores[d['name']] == d['score'] for d in densities), 'DAS score changed')
        ratios, allocation = science.allocate_tamp_layer_sparsity(.5, scores,
            {n: int(np.prod(r['shape'])) for n, r in rows.items()}, .6)
        require(all(ratios[n] == rows[n]['ratio'] for n in rows), 'TAMP allocation changed')
    counts, zeros, elements = 0, 0, 0
    hashes = {}
    for i, name in enumerate(sorted(names)):
        a, b = original.get(name), saved.get(name)
        require(a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16, 'Shape/BF16 changed: '+name)
        require(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), 'Nonfinite tensor')
        ha, hb = tensor_sha(a), tensor_sha(b)
        require(ha == report['dense_tensor_hashes'][name] and hb == report['tensor_hashes'][name], 'Tensor hash differs')
        hashes[name] = hb
        if name not in rows:
            require(ha == hb, 'Protected tensor changed: '+name)
        else:
            r = rows[name]
            require(list(a.shape) == r['shape'] and r['ratio'] == ratios[name], 'Target shape/ratio differs')
            p = Path(mask_dir)/r['mask_file']
            require(p.resolve().parent == Path(mask_dir).resolve(), 'Invalid mask path')
            require(sha(p) == r['mask_sha256'], 'Mask hash differs')
            raw = np.frombuffer(p.read_bytes(), dtype=np.uint8)
            require(raw.size == (a.numel()+7)//8, 'Wrong mask byte count')
            bits = np.unpackbits(raw, bitorder='little')
            require(not bits[a.numel():].any(), 'Nonzero mask padding')
            mask = torch.from_numpy(bits[:a.numel()].reshape(a.shape).astype(bool))
            budget = int(a.shape[1]*ratios[name])
            require(bool((mask.sum(1) == budget).all()) and budget == r['expected_mask_per_row'], 'Per-row floor differs')
            require(torch.equal(a[~mask].view(torch.int16), b[~mask].view(torch.int16)), 'Unmasked values changed')
            require(bool((b[mask] == 0).all()), 'Selected weights not zero')
            count, zero = int(mask.sum()), int((b == 0).sum())
            require(count == r['mask_count'] and zero == r['observed_zeros'], 'Mask/zero count differs')
            require(zero == count + int(((a == 0) & ~mask).sum()), 'Preexisting zeros not accounted')
            require(ha == r['dense_sha256'] and hb == r['saved_sha256'], 'Target hash differs')
            counts += count; zeros += zero; elements += a.numel()
        if (i+1) % 50 == 0:
            print(json.dumps({'audit_tensors': i+1, 'total': len(names)}), flush=True)
    require(elements == report['target_elements'] and counts == report['mask_count'] and
            zeros == report['observed_target_zeros'], 'Global target totals differ')
    require(counts/elements == report['mask_sparsity'] and zeros/elements == report['actual_target_sparsity'],
            'Reported sparsity differs')
    return dict(passed=True, tensors=len(names), targets=len(rows), protected=len(names)-len(rows),
                target_elements=elements, mask_count=counts, zeros=zeros, mask_sparsity=counts/elements,
                actual_target_sparsity=zeros/elements, tensor_hashes=hashes,
                checkpoint_files={p.name: sha(p) for p in sorted(Path(directory).glob('*.safetensors'))})


def verify_loaded(model, proof, strict=True):
    targets(model, strict)
    state = model.state_dict()
    require(set(state) == set(proof['tensor_hashes']), 'Reload inventory differs')
    require({t.dtype for t in state.values()} == {torch.bfloat16}, 'Reload not BF16')
    for name, tensor in state.items():
        require(tensor_sha(tensor) == proof['tensor_hashes'][name], 'Reload/inference altered weight: '+name)
    return {'passed': True, 'reloaded_tensors': len(state)}
