"""Fixed, content-grouped calibration pools and held-out evaluation records.

This module operates on identity records, never model outputs or accuracy.
All reference/image identity extraction is supplied by disjoint_eval.
"""
import hashlib
import json
import math
from pathlib import Path

VERSION = 'fixed_calibration_partitions_20261202_v1'


def require(value, message):
    if not value:
        raise RuntimeError('CALIBRATION_PARTITION: ' + message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def keys(ident):
    return set(k for k in ident['keys'] if not k.startswith('question:'))


def groups(identities):
    """Transitive closure of same ID, image, full QA, and MMBench rotations."""
    parents = list(range(len(identities)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    owners = {}
    for i, ident in enumerate(identities):
        require(keys(ident), 'record lacks usable duplicate keys')
        for key in sorted(keys(ident)):
            if key in owners:
                a, b = find(i), find(owners[key])
                parents[max(a, b)] = min(a, b)
            else:
                owners[key] = i
    components = {}
    for i in range(len(identities)):
        components.setdefault(find(i), []).append(i)
    result = []
    for members in components.values():
        member_keys = sorted(set().union(*(keys(identities[i]) for i in members)))
        result.append({'group_sha256': digest(member_keys), 'indices': members})
    return sorted(result, key=lambda g: g['group_sha256'])


def split(identities, source, seed=42):
    require(source in ('mmbench', 'mathvista'), 'custom 20/80 split not authorized for ' + source)
    components = groups(identities)
    require(len(components) >= 5, 'too few independent groups')
    ordered = sorted(components, key=lambda g: digest([VERSION, source, 'partition', seed, g['group_sha256']]))
    # Group-level 20/80, not a row split that can separate duplicate images.
    count = math.floor(len(ordered) / 5)
    selected = {g['group_sha256'] for g in ordered[:count]}
    pool = sorted(i for g in components if g['group_sha256'] in selected for i in g['indices'])
    heldout = sorted(set(range(len(identities))) - set(pool))
    pool_keys = set().union(*(keys(identities[i]) for i in pool))
    eval_keys = set().union(*(keys(identities[i]) for i in heldout))
    require(not pool_keys & eval_keys, 'cross-partition overlap')
    return {'source': source, 'mode': 'grouped_20_80', 'official_parent_split':
            'dev' if source == 'mmbench' else 'testmini',
            'split_seed': seed, 'fraction': 0.2, 'rounding': 'floor(number_of_groups / 5)',
            'original_count': len(identities), 'group_count': len(components),
            'pool_group_count': count, 'eval_group_count': len(components) - count,
            'pool_indices': pool, 'eval_indices': heldout, 'groups': components,
            'identities': identities, 'original_order_sha256': digest(identities),
            'remaining_exact_overlap': 0}


def sample(partition, seed=42, count=128):
    """One representative per group; identical draw for joint and factorized."""
    pool = set(partition['pool_indices'])
    candidates = [g for g in partition['groups'] if set(g['indices']) <= pool]
    require(len(candidates) >= count,
            f"{partition['source']}: only {len(candidates)} calibration groups, need {count}; ask user, never borrow evaluation rows")
    chosen = sorted(candidates, key=lambda g: digest([VERSION, partition['source'], 'sample', seed, g['group_sha256']]))[:count]
    identities = partition['identities']
    indices = [min(g['indices'], key=lambda i: digest(identities[i])) for g in chosen]
    require(len(indices) == len(set(indices)) == count and set(indices) <= pool, 'invalid calibration draw')
    return {'seed': seed, 'count': count, 'indices': indices,
            'group_sha256': [g['group_sha256'] for g in chosen],
            'order_sha256': digest([identities[i] for i in indices])}


def seal(body):
    return dict(body, manifest_sha256=digest(body))


def load(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    body = {k: v for k, v in value.items() if k != 'manifest_sha256'}
    require(value.get('version') == VERSION and digest(body) == value.get('manifest_sha256'),
            'partition manifest hash/version mismatch')
    for source, part in value['sources'].items():
        require(part['original_order_sha256'] == digest(part['identities']), 'identity order changed')
        rebuilt = split(part['identities'], source, part['split_seed'])
        require(all(part[k] == rebuilt[k] for k in rebuilt), 'split assignment does not match fixed algorithm')
    return value


def key_union(partition, side):
    return set().union(*(keys(partition['identities'][i]) for i in partition[side + '_indices']))


def check_calibration(ident, partition):
    # At least one stable ID or exact RGB is required; QA text alone is too weak
    # to certify a claimed split. Text-only derivatives must retain original IDs.
    actual = keys(ident)
    strong = {k for k in actual if k.startswith(('id:', 'rgb:', 'image_id:', 'mmbench_rotation:'))}
    require(strong & key_union(partition, 'pool'), 'calibration row is not in the declared candidate pool')
    require(not actual & key_union(partition, 'eval'), 'calibration row overlaps the fixed evaluation partition')


def check_eval(ident, partition):
    strong = {k for k in keys(ident) if k.startswith(('id:', 'rgb:', 'image_id:', 'mmbench_rotation:'))}
    require(strong & (key_union(partition, 'pool') | key_union(partition, 'eval')),
            'evaluation row is outside the declared parent split')


def bind(plan, records, inputs):
    """Extend an exclusion union with the *entire* fixed candidate pool.

    Sampling a different 128 or seed can never put unused pool rows back in eval.
    Existing manifests without this explicit option remain a distinct protocol.
    """
    paths = plan.get('partition_manifests', [])
    require(isinstance(paths, list), 'partition_manifests must be a list')
    partitions = {}
    for path in paths:
        man = load(path)
        for source, part in man['sources'].items():
            require(source not in partitions, 'duplicate source partition')
            for record in records:
                if record['source'] == source:
                    check_calibration(record, part)
            partitions[source] = part
            for index in part['pool_indices']:
                records.append(dict(part['identities'][index], input=len(inputs), row_index=index,
                                    reason='entire_fixed_calibration_candidate_pool'))
        inputs.append({'kind':'fixed_partitions', 'path':str(Path(path).resolve()),
                       'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                       'manifest_sha256':man['manifest_sha256']})
    return partitions


class EvalPartition:
    def __init__(self, part):
        self.part = part
        self.pool = key_union(part, 'pool')
        self.allowed = key_union(part, 'eval')
        self.all = self.pool | self.allowed

    def check(self, ident):
        strong = {k for k in keys(ident) if k.startswith(('id:', 'rgb:', 'image_id:', 'mmbench_rotation:'))}
        require(strong & self.all, 'evaluation row is outside the declared parent split')

    def receipt(self):
        return {k:self.part[k] for k in ('mode','official_parent_split','split_seed','fraction',
                'original_count','group_count','pool_group_count','eval_group_count','original_order_sha256')}

    def check_complete_parent(self, identities):
        # A legacy, already-filtered 540-row MathVista file cannot masquerade
        # as the new full holdout. Require every original held-out sample ID.
        seen = set().union(*(keys(x) for x in identities))
        expected = {k for k in self.allowed if k.startswith('id:')}
        require(expected and expected <= seen,
                'evaluation input is missing fixed holdout IDs; use the new full-parent/holdout dataset, not a historical filtered file')
