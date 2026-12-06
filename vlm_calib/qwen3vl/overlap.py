"""Four-source verified identity and exact-overlap rules (no semantic claim)."""
import ast
from collections import defaultdict
from pathlib import Path
import re
import struct
import hashlib

from artifacts import digest, require

SOURCES = ('mmbench', 'mmmu', 'okvqa', 'chartqa')
VISUAL = re.compile(r'<image(?:\s+\d+)?>')
ID_FIELDS = dict(mmbench='index', mmmu='id', okvqa='question_id', chartqa='id')


def normalized(text):
    return ' '.join(VISUAL.sub(' ', str(text)).split())


def rgb_hash(image):
    rgb = image.convert('RGB')
    return hashlib.sha256(struct.pack('<QQ', *rgb.size)+rgb.tobytes()).hexdigest()


def canonical(doc, source):
    question = str(doc['question'])
    options = {}
    if source == 'mmbench':
        hint = doc.get('hint')
        if isinstance(hint, str) and hint.strip() and hint.lower() != 'nan':
            question += '\nHint: '+hint
        options = {k: str(doc[k]) for k in 'ABCD' if isinstance(doc.get(k), str)
                   and doc[k].strip() and doc[k].strip().lower() != 'nan'}
    elif source == 'mmmu' and doc.get('question_type') == 'multiple-choice':
        raw = doc['options']
        raw = ast.literal_eval(raw) if isinstance(raw, str) else raw
        require(isinstance(raw, list) and 2 <= len(raw) <= 26, 'Invalid MMMU choices')
        options = {chr(65+i): str(v) for i, v in enumerate(raw)}
    answer = str(doc['answer'])
    if options:
        require(answer in options, 'Answer outside original choices')
        answer = options[answer]
    # Preserve visual-option identities instead of collapsing all <image N>.
    visual_options = any(VISUAL.search(v) for v in options.values())
    norm = (lambda x: ' '.join(str(x).split())) if visual_options else normalized
    return digest(dict(question=norm(question), choices=sorted(norm(v) for v in options.values()), answer=norm(answer)))


def original_identity(row, source):
    stem = Path(row['image']).stem
    if source == 'mmbench':
        m = re.fullmatch(r'dev_(\d+)', stem)
        require(m is not None, 'Unrecognized MMBench original image')
        return str(int(m[1]))
    if source == 'mmmu':
        m = re.search(r'_((?:validation|dev|test)_.+)$', stem)
        require(m is not None, 'Unrecognized MMMU original image')
        return m[1]
    return str(row['id'])


def corroborate(row, source, doc):
    turns = row['conversations']
    require(len(turns) == 2 and [t['from'] for t in turns] == ['human', 'gpt'], 'Original QA roles differ')
    question, answer = turns[0]['value'], normalized(turns[1]['value'])
    if source == 'okvqa':
        require(doc is None, 'Do not substitute OKVQA evaluation answers for training answers')
        return canonical(dict(question=question, answer=answer), source)
    require(doc is not None and str(doc[ID_FIELDS[source]]) == original_identity(row, source), 'Original metadata ID differs')
    expected = doc['question']
    if source == 'mmbench':
        pieces = re.split(r'\n([A-D])\.[ \t]*', question)
        require(len(pieces) >= 5 and len(pieces) % 2 == 1, 'Original choices missing')
        choices = {pieces[i]: normalized(pieces[i+1]) for i in range(1, len(pieces), 2)}
        require(len(choices)*2+1 == len(pieces), 'Duplicate choice label')
        choices = {k:v for k,v in choices.items() if v and v.lower() != 'nan'}
        expected_choices = {k:normalized(doc[k]) for k in 'ABCD' if isinstance(doc.get(k), str)
                            and doc[k].strip() and doc[k].lower() != 'nan'}
        require(choices == expected_choices, 'Original MMBench choices changed')
        question = pieces[0]
        if isinstance(doc.get('hint'), str) and doc['hint'].strip() and doc['hint'].lower() != 'nan':
            expected += '\nHint: '+doc['hint']
    require(normalized(question) == normalized(expected), 'Original question not corroborated')
    answers = {normalized(doc['answer'])}
    if source == 'mmmu':
        opts = doc.get('options', [])
        opts = ast.literal_eval(opts) if isinstance(opts, str) else opts
        a = str(doc['answer'])
        if len(a) == 1 and 'A' <= a <= 'Z' and ord(a)-65 < len(opts):
            answers.add(normalized(opts[ord(a)-65]))
    require(answer in answers, 'Original assistant answer not corroborated')
    return canonical(doc, source)


def filter_rows(records, selected, source):
    require(source in SOURCES and records and len(selected) == 512, 'Require full four-source union')
    require([r['row_index'] for r in records] == list(range(len(records))), 'Original order differs')
    require(len({r['dataset_id'] for r in records}) == len(records), 'Duplicate evaluation IDs')
    idx = {k:defaultdict(set) for k in ('id','rgb','qa')}
    for s in selected:
        ref = s['source']+':'+str(s['original_index'])
        idx['id'][(s['source'],s['dataset_id'])].add(ref)
        idx['qa'][s['qa_key']].add(ref)
        for h in s['rgb_sha256']:
            idx['rgb'][h].add(ref)
    matches = {}
    for r in records:
        reasons = {}
        for reason, found in (
            ('same_namespaced_dataset_id', idx['id'].get((source,r['dataset_id']),set())),
            ('exact_decoded_rgb_image', set().union(*(idx['rgb'].get(h,set()) for h in r['rgb_sha256']))),
            ('exact_normalized_question_choices_and_answer', idx['qa'].get(r['qa_key'],set()))):
            if found:
                reasons[reason] = sorted(found)
        if reasons:
            matches[r['row_index']] = reasons
    if source == 'mmbench':
        groups = defaultdict(set)
        for r in records:
            if r['row_index'] in matches:
                groups[int(r['dataset_id']) % 1000000].update(sum(matches[r['row_index']].values(), []))
        for r in records:
            group = int(r['dataset_id']) % 1000000
            if group in groups:
                matches.setdefault(r['row_index'], {})['same_mmbench_option_rotation_group'] = sorted(groups[group])
    kept, excluded = [], []
    for r in records:
        value = dict(row_index=r['row_index'],dataset_id=r['dataset_id'])
        if r['row_index'] in matches:
            excluded.append(dict(**value,matched_calibration=matches[r['row_index']]))
        else:
            kept.append(value)
    require(kept, 'Empty filtered evaluation')
    return dict(source=source, original_count=len(records), retained_count=len(kept), excluded_count=len(excluded),
                retained=kept, excluded=excluded, original_index_sha256=digest(records),
                calibration_union_sha256=digest(selected), limit=None, common_for_16_checkpoints_and_dense=True,
                scored_base_groups=len({int(r['dataset_id']) % 1000000 for r in kept}) if source=='mmbench' else None,
                semantic_disjointness_proven=False)
