"""Fail-closed calibration/evaluation isolation, v2.

Reference answers are read ONLY for offline QA duplicate matching, never
added to generation inputs. Excludes stable dataset IDs (including MMBench
option rotations), complete QA duplicates, and identical decoded RGB images
across *all* declared calibration sources. Question-only matches are retained.
This is exact-record/image isolation, NOT proof of semantic near-duplicate
absence. The manifest is a comparison-group union, not a per-cell filter.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import struct
import sys
import unicodedata

VERSION = 'calibration_eval_disjoint_v2'
POLICY = 'union_id_mmbench_rotation_exact_qa_exact_rgb'
ENV = 'CALIBRATION_EXCLUSION_MANIFEST'
SOURCES = ('mmbench', 'mmmu', 'okvqa', 'mathvista', 'chartqa', 'c4', 'cc3m', 'domainnet', 'mme')
QA_SOURCES = {'mmbench', 'mmmu', 'okvqa', 'mathvista', 'chartqa', 'mme'}


def require(value, message):
    if not value:
        raise RuntimeError('DISJOINT_EVAL: ' + message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def namespace(name):
    name = re.sub('[^a-z0-9]', '', str(name).lower())
    for source in SOURCES:
        if source in name:
            return source
    raise RuntimeError('DISJOINT_EVAL: unsupported dataset identity: ' + name)


def scalar(value):
    if value is None or isinstance(value, bool):
        return ''
    if isinstance(value, float):
        if not math.isfinite(value):
            return ''
        if value.is_integer():
            return str(int(value))
    return str(value).strip()


def normalized(text):
    text = unicodedata.normalize('NFKC', str(text))
    text = re.sub(r'<image(?:\s+\d+)?>|<\|image_pad\|>|<\|vision_start\|>|<\|vision_end\|>', ' ', text)
    return ' '.join(text.casefold().split())


def question(row):
    # Never use reference answers, labels, or assistant turns for identity.
    for field in ('question', 'query', 'text_input', 'prompt', 'text', 'caption'):
        if isinstance(row.get(field), str) and row[field].strip():
            return row[field]
    turns = row.get('conversations', row.get('messages', []))
    texts = []
    for turn in turns:
        if turn.get('from', turn.get('role')) not in ('human', 'user'):
            continue
        content = turn.get('value', turn.get('content'))
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(p['text'] for p in content if p.get('type') == 'text')
    return '\n'.join(texts)


def question_stem(text):
    # Strip known exported choice/instruction suffixes, not arbitrary sentences.
    return re.split(r'\n(?:[A-Z][.)]\s|Hint:|Options:|Answer with|Please answer)', text)[0]


def qa_normalized(text):
    # Numbered image references identify visual choices; never erase them.
    text = unicodedata.normalize('NFKC', str(text))
    text = re.sub(r'<image>|<\|image_pad\|>|<\|vision_start\|>|<\|vision_end\|>', ' ', text)
    return ' '.join(text.casefold().split())


def reference_answers(row):
    """Read raw references for identity only; no mutation or model input use."""
    values = []
    def collect(value):
        if isinstance(value, dict):
            if 'answer' in value:
                collect(value['answer'])
            elif 'text' in value:
                collect(value['text'])
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)
        elif scalar(value):
            values.append(scalar(value))
    for key in ('answer', 'answers', 'reference_answer', 'reference_answers', 'gt_answer', 'target'):
        if key in row:
            collect(row[key])
    for turn in row.get('conversations', row.get('messages', [])):
        if turn.get('from', turn.get('role')) in ('gpt', 'assistant'):
            collect(turn.get('value', turn.get('content')))
    options = {chr(65+i): scalar(row.get(chr(65+i))) for i in range(26) if scalar(row.get(chr(65+i)))}
    raw_options = row.get('options', row.get('choices'))
    if isinstance(raw_options, str):
        try:
            raw_options = ast.literal_eval(raw_options)
        except (ValueError, SyntaxError):
            raw_options = None
    if isinstance(raw_options, (list, tuple)):
        options.update({chr(65+i): scalar(v) for i, v in enumerate(raw_options) if scalar(v)})
    elif isinstance(raw_options, dict):
        options.update({str(k).upper(): scalar(v) for k, v in raw_options.items() if scalar(v)})
    for letter, text in re.findall(r'(?m)^([A-Z])[.)]\s+([^\n]+)', question(row)):
        options.setdefault(letter, text)
    # Resolve option labels to text so option rotations cannot fake QA equality.
    return sorted({qa_normalized(options.get(v.strip('(). ').upper(), v)) for v in values if qa_normalized(v)})


def image_values(row):
    values = []
    for field in ('image', 'images', 'image_path', 'img') + tuple('image_' + str(i) for i in range(1, 8)):
        value = row.get(field)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        values.extend(value if isinstance(value, (tuple, list)) else [value])
    return values


def image_hash(value, roots=()):
    from PIL import Image
    if isinstance(value, Image.Image):
        rgb = value.convert('RGB')
    else:
        if isinstance(value, dict):
            value = value.get('bytes') or value.get('path')
        require(value is not None, 'empty image identity')
        if isinstance(value, (bytes, bytearray, memoryview)):
            stream = io.BytesIO(bytes(value))
        elif isinstance(value, (str, Path)):
            text = str(value)
            candidates = [Path(text)] if Path(text).is_absolute() else [Path(r) / text for r in roots]
            existing = [p for p in candidates if p.is_file()]
            if existing:
                # Multiple roots may be aliases, but must not silently resolve
                # the same relative name to different contents.
                require(len(existing) == 1 or len({file_sha(p) for p in existing}) == 1, 'ambiguous image roots: ' + text)
                stream = str(existing[0])
            else:
                try:
                    payload = text.split(',', 1)[1] if text.startswith('data:image/') else text
                    stream = io.BytesIO(base64.b64decode(payload, validate=True))
                except Exception as exc:
                    raise RuntimeError('DISJOINT_EVAL: image cannot be resolved: ' + text[:160]) from exc
        else:
            raise RuntimeError('DISJOINT_EVAL: unsupported image representation ' + type(value).__name__)
        with Image.open(stream) as image:
            rgb = image.convert('RGB')
    try:
        return hashlib.sha256(struct.pack('<QQ', *rgb.size) + rgb.tobytes()).hexdigest()
    finally:
        rgb.close()


def identity(row, source, roots=(), visuals=None):
    require(isinstance(row, dict), 'record must be an object')
    # lmms sample logs can nest the actual question_id under doc.
    if isinstance(row.get('doc'), dict):
        row = row['doc']
    source = namespace(source)
    ids = set()
    for key in ('question_id', 'index', 'pid', 'id', 'sample_id', 'dataset_id'):
        value = scalar(row.get(key))
        if value:
            # Export-local ordinal IDs are not original benchmark IDs.
            if re.fullmatch(source + r'_\d{6}', value):
                continue
            ids.add(value)
    originals = image_values(row)
    image_ids = {scalar(row.get('image_id'))} - {''}
    for value in originals:
        path = value.get('path') if isinstance(value, dict) else value
        if not isinstance(path, (str, Path)) or len(str(path)) > 512:
            continue
        stem = Path(str(path)).stem
        if source == 'mmbench':
            m = re.fullmatch(r'dev_(\d+)', stem)
            if m:
                ids.add(str(int(m[1])))
        if source == 'mmmu':
            m = re.search(r'((?:validation|dev|test)_.+)$', stem)
            if m:
                ids.add(m[1])
        if source == 'mathvista' and stem.isdigit():
            ids.add(str(int(stem)))
        if source == 'okvqa':
            m = re.search(r'COCO_(?:train|val|test)\d{4}_(\d+)$', stem, re.IGNORECASE)
            if m:
                image_ids.add(str(int(m[1])))
    keys = {'id:' + source + ':' + value for value in ids}
    keys.update('image_id:' + source + ':' + (str(int(v)) if v.isdigit() else v) for v in image_ids)
    if source == 'mmbench':
        keys.update('mmbench_rotation:' + str(int(v) % 1000000) for v in ids if v.isdigit())
    text = question(row)
    if qa_normalized(text):
        keys.add('question:' + digest(normalized(text)))
        # Conservative question-stem match across exported QA prompt formats.
        stem = question_stem(text)
        if normalized(stem):
            keys.add('question:' + digest(normalized(stem)))
        for answer in reference_answers(row):
            keys.add('qa:' + digest([qa_normalized(stem), answer]))
    images = originals if visuals is None else visuals
    if not isinstance(images, (list, tuple)):
        images = [images]
    for value in images:
        keys.add('rgb:' + image_hash(value, roots))
    require(keys and (normalized(text) or images), 'record has no usable content identity')
    return {'source': source, 'ids': sorted(ids), 'keys': sorted(keys)}


def load_rows(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix in ('.jsonl', '.ndjson'):
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    value = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(value, dict):
        for key in ('data', 'annotations', 'rows', 'samples'):
            if isinstance(value.get(key), list):
                value = value[key]
                break
    require(isinstance(value, list) and value, 'empty/unsupported calibration file ' + str(path))
    return value


def require_qa_identity(ident):
    require(ident['source'] not in QA_SOURCES or any(k.startswith('qa:') for k in ident['keys']),
            'QA references missing: cannot verify complete QA duplicates; join scoring annotations by original ID first')


def checkpoint_files(path):
    path = Path(path).resolve()
    require(path.exists(), 'checkpoint missing: ' + str(path))
    if path.is_file():
        return [path]
    files = sorted(p for p in path.iterdir() if p.is_file() and
                   (p.suffix in ('.safetensors', '.bin', '.pth', '.pt') or p.name == 'config.json'))
    require(any(p.suffix in ('.safetensors', '.bin', '.pth', '.pt') for p in files), 'checkpoint has no weight payloads')
    return files


def checkpoint_signature(path):
    path = Path(path).resolve()
    return {str(p.relative_to(path)) if path.is_dir() else p.name: file_sha(p) for p in checkpoint_files(path)}


def build_manifest(plan):
    require(plan.get('comparison_group') and plan.get('calibration'), 'comparison group and calibration sources required')
    require(plan.get('provenance') == 'actual_selected_rows_or_full_candidate_superset', 'calibration provenance must be explicit')
    records, inputs = [], []
    for item in plan['calibration']:
        source, path = namespace(item['source']), Path(item['path']).resolve()
        roots = [str(Path(p).resolve()) for p in item.get('image_roots', [])] + [str(path.parent)]
        rows = load_rows(path)
        # Never assume [:128] matches a random calibration draw. Full candidate
        # pools intentionally over-exclude; all compared models share this union.
        for index, row in enumerate(rows):
            ident = identity(row, source, roots)
            require_qa_identity(ident)
            records.append(dict(ident, input=len(inputs), row_index=index))
        inputs.append({'source': source, 'path': str(path), 'sha256': file_sha(path), 'rows': len(rows)})
    from partition_core import bind
    partition_plan = dict(plan)
    if not partition_plan.get('partition_manifests') and os.environ.get('CALIBRATION_PARTITION_MANIFEST'):
        partition_plan['partition_manifests'] = [os.environ['CALIBRATION_PARTITION_MANIFEST']]
    dataset_partitions = bind(partition_plan, records, inputs)
    require(plan.get('checkpoints'), 'explicit evaluated checkpoint binding required (dense included)')
    bindings = []
    for value in plan['checkpoints']:
        path = str(Path(value).resolve())
        bindings.append({'path': path, 'files': checkpoint_signature(path)})
    body = dict(version=VERSION, comparison_group=plan['comparison_group'], inputs=inputs,
                calibration_records=records, checkpoint_bindings=bindings,
                dataset_partitions=dataset_partitions,
                policy=POLICY,
                semantic_near_duplicates_proven_absent=False)
    return dict(body, manifest_sha256=digest(body))


class Guard:
    def __init__(self, manifest, checkpoints):
        self.path = str(Path(manifest).resolve())
        self.manifest = json.loads(Path(manifest).read_text(encoding='utf-8'))
        body = {k: v for k, v in self.manifest.items() if k != 'manifest_sha256'}
        require(self.manifest.get('version') == VERSION and digest(body) == self.manifest.get('manifest_sha256'),
                'manifest hash/version mismatch')
        require(self.manifest.get('policy') == POLICY, 'manifest exclusion policy differs from approved policy')
        self.sha = self.manifest['manifest_sha256']
        from partition_core import EvalPartition, load as load_partition
        self.partitions = {s: EvalPartition(v) for s, v in self.manifest.get('dataset_partitions', {}).items()}
        active_partition = os.environ.get('CALIBRATION_PARTITION_MANIFEST')
        if active_partition:
            expected = load_partition(active_partition)['sources']
            require(expected == self.manifest.get('dataset_partitions'),
                    'active fixed partitions differ from exclusion manifest; rebuild for this new comparison')
        require(checkpoints and all(checkpoints), 'actual checkpoint path(s) required')
        bindings = {str(Path(b['path']).resolve()): b['files'] for b in self.manifest['checkpoint_bindings']}
        for value in checkpoints:
            key = str(Path(value).resolve())
            require(key in bindings, 'checkpoint is not bound to this calibration union: ' + key)
            require(checkpoint_signature(key) == bindings[key], 'checkpoint weight/config hashes changed: ' + key)
        self.keys = {}
        for index, record in enumerate(self.manifest['calibration_records']):
            for key in record['keys']:
                if not key.startswith('question:'):
                    self.keys.setdefault(key, []).append(index)
        require(self.keys, 'empty calibration union')

    @classmethod
    def environment(cls, checkpoints):
        require(os.environ.get(ENV), ENV + ' is required; do not evaluate without calibration provenance')
        from full_eval_policy import partition_path
        partition_path()
        return cls(os.environ[ENV], checkpoints)

    def filter(self, rows, source, roots=(), visual_fn=None, report=None, mode='filter'):
        require(mode in ('filter', 'assert'), 'unknown isolation mode')
        kept, removed, identities, question_hashes = [], [], [], []
        partition = getattr(self, 'partitions', {}).get(namespace(source))
        for index, row in enumerate(rows):
            visuals = visual_fn(row) if visual_fn else None
            ident = identity(row, source, roots, visuals)
            require_qa_identity(ident)
            if partition:
                partition.check(ident)
            identities.append(ident)
            actual = row['doc'] if isinstance(row.get('doc'), dict) else row
            question_hashes.append(digest(normalized(question(actual))))
            matches = {k: self.keys[k] for k in ident['keys'] if not k.startswith('question:') and k in self.keys}
            if matches:
                removed.append({'row_index': index, 'ids': ident['ids'], 'matches': matches})
            else:
                kept.append(index)
        require(identities, 'empty evaluation input')
        if partition:
            partition.check_complete_parent(identities)
        # MMBench scores option rotations as one original question. If any
        # rotation matches by image/QA, remove the entire original-question group.
        if namespace(source) == 'mmbench':
            groups = {}
            for item in removed:
                matched = sorted({n for values in item['matches'].values() for n in values})
                for value in identities[item['row_index']]['ids']:
                    if value.isdigit():
                        groups.setdefault(str(int(value) % 1000000), set()).update(matched)
            already = {item['row_index'] for item in removed}
            for index in kept:
                matches = {'mmbench_rotation_closure:' + str(int(value) % 1000000): sorted(groups[str(int(value) % 1000000)])
                           for value in identities[index]['ids'] if value.isdigit() and str(int(value) % 1000000) in groups}
                if matches:
                    removed.append({'row_index': index, 'ids': identities[index]['ids'], 'matches': matches})
                    already.add(index)
            kept = [i for i in kept if i not in already]
            removed.sort(key=lambda item: item['row_index'])
        receipt = dict(version=VERSION, manifest_sha256=self.sha,
                       comparison_group=self.manifest['comparison_group'], source=namespace(source), policy=POLICY,
                       original_count=len(identities), retained_count=len(kept), excluded_count=len(removed),
                       retained_indices=kept, retained_ids=[identities[i]['ids'] for i in kept],
                       retained_question_sha256=[question_hashes[i] for i in kept],
                       excluded=removed, original_order_sha256=digest(identities),
                       retained_order_sha256=digest([identities[i] for i in kept]),
                       remaining_exact_overlap=0, semantic_near_duplicates_proven_absent=False)
        if namespace(source) == 'mmbench':
            receipt['retained_original_question_groups'] = len({int(v) % 1000000 for i in kept for v in identities[i]['ids'] if v.isdigit()})
        if partition:
            receipt['fixed_partition'] = partition.receipt()
        if report:
            write_new(report, receipt)
        require(kept, 'all evaluation records overlap; refusing an empty denominator')
        require(mode != 'assert' or not removed, 'existing fixed evaluation split overlaps; create a new version, do not silently change its denominator')
        if hasattr(rows, 'select'):
            return rows.select(kept), receipt
        return [rows[i] for i in kept], receipt


def filter_environment(rows, source, checkpoints, roots=(), report=None, visual_fn=None, mode='filter'):
    require(report, 'an immutable isolation report path is required')
    return Guard.environment(checkpoints).filter(rows, source, roots, visual_fn, report, mode)[0]


def cli_value(argv, key, default=None):
    for i, arg in enumerate(argv):
        if arg == key:
            require(i + 1 < len(argv), 'missing argument ' + key)
            return argv[i+1]
        if arg.startswith(key + '='):
            return arg.split('=', 1)[1]
    return default


def lmms_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    require(int(os.environ.get('WORLD_SIZE', '1')) == 1,
            'this ordered isolation adapter supports one evaluation process; distributed filtering needs a separate audited adapter')
    limit = cli_value(argv, '--limit')
    require(cli_value(argv, '--num_fewshot', '0') == '0',
            'fixed heldout evaluation is zero-shot; evaluation references cannot be used as few-shot inputs')
    require(limit is None or (str(limit).isdigit() and int(limit) >= 1),
            'only an explicit positive integer smoke limit is supported')
    model_args = cli_value(argv, '--model_args', '')
    args = dict(p.split('=', 1) for p in model_args.split(',') if '=' in p)
    checkpoint = args.get('pretrained', args.get('model_path'))
    guard = Guard.environment([checkpoint])
    output = cli_value(argv, '--output_path')
    require(output, 'unique --output_path required')
    output = Path(output)
    require(not output.exists() or not any(output.iterdir()), 'output must be new/empty; no reuse of old evaluations')
    require(not any(a.split('=')[0] in ('--use_cache', '--cache_requests', '--predict_only') for a in argv),
            'cached requests/results and prediction-only mode are not permitted by this guarded entry')
    # Configuration and score logic remain unmodified; only the ordered test
    # document collection is replaced before request construction.
    from lmms_eval.api.task import ConfigurableTask
    from full_eval_policy import install_task_loader
    install_task_loader(ConfigurableTask)
    for name in ('test_docs', 'validation_docs'):
        original = getattr(ConfigurableTask, name)
        def guarded(self, _original=original, _name=name):
            cache = self.__dict__.setdefault('_disjoint_eval_docs', {})
            if _name in cache:
                return cache[_name]
            rows = _original(self)
            if rows is None:
                return None
            task = self.config.task
            source = namespace(task)
            safe = re.sub(r'[^A-Za-z0-9_.-]', '_', task)
            report = output / ('isolation_' + safe + '_' + _name + '.json')
            selected, receipt = guard.filter(rows, source, visual_fn=self.doc_to_visual, report=report)
            split = self.config.test_split if _name == 'test_docs' else self.config.validation_split
            self.dataset[split] = selected
            if hasattr(self, 'dataset_no_image') and split in self.dataset_no_image:
                self.dataset_no_image[split] = self.dataset_no_image[split].select(receipt['retained_indices'])
            cache[_name] = selected
            return selected
        setattr(ConfigurableTask, name, guarded)
    output.mkdir(parents=True, exist_ok=True)
    write_new(output / 'isolation_run.json', dict(version=VERSION, manifest_sha256=guard.sha,
        checkpoint=str(Path(checkpoint).resolve()), requested_limit=cli_value(argv, '--limit'),
        formal_unlimited=cli_value(argv, '--limit') is None, argv=argv))
    sys.argv = ['lmms_eval'] + argv
    try:
        runpy.run_module('lmms_eval', run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    finalize_lmms(output)


def block_unadapted(entry):
    raise RuntimeError('DISJOINT_EVAL: ' + entry + ' is not yet compatible with verified dataset-level filtering. '
                       'Use the guarded lmms entry or a versioned adapter; no evaluation was started.')


def verify_output_isolation(output, task, samples, expected_original=None, allow_smoke=False):
    """Reject old/missing/truncated/reordered sample logs before writing done."""
    output = Path(output)
    run = json.loads((output/'isolation_run.json').read_text(encoding='utf-8'))
    require(run['version'] == VERSION and (run['formal_unlimited'] or allow_smoke), 'not an unlimited guarded evaluation')
    reports = list(output.glob('isolation_' + task + '_*docs.json'))
    require(len(reports) == 1, 'exactly one ordered isolation report required')
    receipt = json.loads(reports[0].read_text(encoding='utf-8'))
    require(receipt['manifest_sha256'] == run['manifest_sha256'], 'evaluation/calibration union mismatch')
    if expected_original is not None:
        require(receipt['original_count'] == expected_original, 'unexpected original benchmark size')
    expected_count = receipt['retained_count']
    if not run['formal_unlimited']:
        require(str(run.get('requested_limit', '')).isdigit() and int(run['requested_limit']) >= 1, 'invalid smoke limit')
        expected_count = min(expected_count, int(run['requested_limit']))
    require(len(samples) == expected_count, 'incomplete filtered evaluation')
    require([r.get('doc_id') for r in samples] == list(range(len(samples))), 'reordered/missing/duplicate sample doc_id')
    source = namespace(task)
    for i, sample in enumerate(samples):
        doc = sample.get('doc')
        require(isinstance(doc, dict), 'sample log lacks original document identity')
        actual_hash = digest(normalized(question(doc)))
        require(actual_hash == receipt['retained_question_sha256'][i], 'sample question/order differs from retained set')
        logged_ids = {scalar(doc.get(k)) for k in ('question_id','index','pid','id','sample_id','dataset_id')}
        expected_ids = set(receipt['retained_ids'][i])
        require(not expected_ids or bool(logged_ids & expected_ids), 'sample benchmark ID differs')
    return {'manifest_sha256':run['manifest_sha256'],'isolation_report_sha256':file_sha(reports[0]),
            'original_count':receipt['original_count'],'filtered_full_count':receipt['retained_count'],
            'retained_count':expected_count,'formal_unlimited':run['formal_unlimited']}


def finalize_lmms(output):
    output = Path(output)
    run = json.loads((output/'isolation_run.json').read_text(encoding='utf-8'))
    reports = list(output.glob('isolation_*_*docs.json'))
    require(reports, 'no guarded task was actually evaluated')
    validations = {}
    for report in reports:
        task = report.name[len('isolation_'):].rsplit('_test_docs.json', 1)[0].rsplit('_validation_docs.json', 1)[0]
        candidates = [p for p in output.rglob('*.jsonl') if 'sample' in p.name and task in p.name]
        require(len(candidates) == 1, 'exactly one sample JSONL required for ' + task)
        samples = [json.loads(line) for line in candidates[0].read_text(encoding='utf-8').splitlines() if line.strip()]
        validations[task] = dict(verify_output_isolation(output, task, samples, allow_smoke=not run['formal_unlimited']),
                                 samples_sha256=file_sha(candidates[0]))
    results = [p for p in output.rglob('*_results.json') if 'submissions' not in p.parts]
    require(results, 'missing aggregated scoring results')
    result_hashes = {str(p.relative_to(output)): file_sha(p) for p in results}
    for task, validation in validations.items():
        if namespace(task) == 'mathvista':
            from mathvista_scoring import PROTOCOL
            score_files = list(output.rglob('mathvista_testmini_full_holdout_scores.json'))
            prediction_files = list(output.rglob('mathvista_testmini_full_holdout_predictions.json'))
            require(len(score_files) == len(prediction_files) == 1, 'full MathVista scoring artifacts required')
            scores = json.loads(score_files[0].read_text())
            predictions = json.loads(prediction_files[0].read_text())
            require(scores['scoring'] == PROTOCOL and scores['total'] == validation['retained_count'] == len(predictions),
                    'MathVista score denominator/protocol mismatch')
            for path in score_files + prediction_files:
                result_hashes[str(path.relative_to(output))] = file_sha(path)
    name = 'isolation_complete.json' if run['formal_unlimited'] else 'isolation_smoke_complete.json'
    write_new(output/name, {'version':VERSION,'manifest_sha256':run['manifest_sha256'],
                           'formal_unlimited':run['formal_unlimited'],'tasks':validations,'result_files':result_hashes})


def verify_cached(output):
    output = Path(output)
    run = json.loads((output/'isolation_run.json').read_text(encoding='utf-8'))
    complete = json.loads((output/'isolation_complete.json').read_text(encoding='utf-8'))
    require(complete.get('version') == VERSION and complete.get('formal_unlimited') and complete.get('tasks'), 'cached result is not formally complete')
    require(complete.get('result_files'), 'cached result has no score hashes')
    for rel, expected in complete['result_files'].items():
        path = (output/rel).resolve()
        require(path.is_relative_to(output.resolve()) and file_sha(path) == expected, 'cached scores changed/missing')
    guard = Guard.environment([run['checkpoint']])
    require(complete['manifest_sha256'] == guard.sha == run['manifest_sha256'], 'cached result belongs to another calibration union')
    for task, saved in complete['tasks'].items():
        files = [p for p in output.rglob('*.jsonl') if 'sample' in p.name and task in p.name]
        require(len(files) == 1 and file_sha(files[0]) == saved['samples_sha256'], 'cached predictions changed/missing')
        samples = [json.loads(line) for line in files[0].read_text(encoding='utf-8').splitlines() if line.strip()]
        checked = verify_output_isolation(output, task, samples)
        require(all(saved[k] == v for k, v in checked.items()), 'cached isolation proof changed')
    return complete


def guard_lavis_loader(model, loader):
    """Filter raw LAVIS annotations before image transforms or model forward.

    Composite/streaming datasets and missing raw annotations are rejected. A
    loader created here is marked so nested BaseTask calls do not refilter it.
    """
    if getattr(loader, '_disjoint_verified', False):
        return loader
    from torch.utils.data import DataLoader, Subset
    checkpoints = getattr(model, '_disjoint_checkpoint_paths', None)
    require(checkpoints, 'LAVIS model lacks actual checkpoint provenance; use explicit checkpoint evaluation')
    guard = Guard.environment(checkpoints)
    source = os.environ.get('CALIBRATION_EVAL_SOURCE')
    require(source, 'CALIBRATION_EVAL_SOURCE required for LAVIS')
    original = loader if isinstance(loader, DataLoader) else getattr(loader, 'loader', None)
    require(isinstance(original, DataLoader), 'unsupported LAVIS loader wrapper')
    dataset = original.dataset
    rows = getattr(dataset, 'annotation', None)
    require(isinstance(rows, list) and len(rows) == len(dataset), 'raw annotation-to-dataset alignment unavailable')
    report_dir = os.environ.get('CALIBRATION_ISOLATION_REPORT_DIR')
    require(report_dir, 'CALIBRATION_ISOLATION_REPORT_DIR required for LAVIS')
    rank = int(os.environ.get('RANK', '0'))
    roots = [getattr(dataset, 'vis_root', '')]
    # Some LAVIS test annotations omit references. Join scoring annotations
    # into a separate identity-only view, never into dataset/model samples.
    identity_rows = rows
    gt_path = getattr(dataset, 'coco_fmt_anno_file', None)
    if gt_path:
        annotations = load_rows(gt_path)
        by_id = {scalar(r.get('question_id')): r for r in annotations}
        require(len(by_id) == len(annotations), 'duplicate scoring annotation question IDs')
        identity_rows = []
        for row in rows:
            reference = by_id.get(scalar(row.get('question_id')))
            require(reference is not None, 'evaluation row lacks its scoring annotation')
            identity_rows.append(dict(row, answers=reference.get('answers', reference.get('answer'))))
    _, receipt = guard.filter(identity_rows, source, roots=roots,
        report=Path(report_dir)/('isolation_' + namespace(source) + '_rank' + str(rank) + '.json'))
    subset = Subset(dataset, receipt['retained_indices'])
    require(original.batch_size is not None, 'custom batch_sampler not supported')
    sampler = None
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(subset, shuffle=False, drop_last=False)
    filtered = DataLoader(subset, batch_size=original.batch_size, shuffle=False, sampler=sampler,
                          num_workers=0, collate_fn=original.collate_fn, drop_last=False)
    filtered._disjoint_verified = True
    if all('question_id' in rows[i] for i in receipt['retained_indices']):
        filtered._disjoint_question_ids = [rows[i]['question_id'] for i in receipt['retained_indices']]
    return filtered


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'lmms':
        lmms_main(sys.argv[2:])
        return
    if any(a == '--model' or a.startswith('--model=') for a in sys.argv[1:]):
        lmms_main(sys.argv[1:])
        return
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build'); b.add_argument('--plan', required=True); b.add_argument('--out', required=True)
    v = sub.add_parser('verify'); v.add_argument('--output', required=True)
    f = sub.add_parser('filter'); f.add_argument('--eval', required=True); f.add_argument('--source', required=True)
    f.add_argument('--checkpoint', action='append', required=True); f.add_argument('--image-root', action='append', default=[])
    f.add_argument('--out', required=True); f.add_argument('--report', required=True)
    args = p.parse_args()
    if args.command == 'build':
        from full_eval_policy import partition_path
        partition_path()
        write_new(args.out, build_manifest(json.loads(Path(args.plan).read_text(encoding='utf-8'))))
    elif args.command == 'verify':
        print(json.dumps(verify_cached(args.output)))
    else:
        rows = load_rows(args.eval)
        selected = filter_environment(rows, args.source, args.checkpoint, args.image_root, args.report)
        write_new(args.out, selected)


if __name__ == '__main__':
    main()
