"""Dependency-light lmms adapter for all MathVista answer types."""
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from PIL import Image
from mathvista_scoring import PROTOCOL, prompt, record


def visual(doc):
    for key in ('decoded_image', 'image'):
        value = doc.get(key)
        if isinstance(value, Image.Image):
            return [value.convert('RGB')]
        if isinstance(value, dict) and value.get('bytes'):
            return [Image.open(BytesIO(value['bytes'])).convert('RGB')]
        if isinstance(value, str) and Path(value).is_file():
            return [Image.open(value).convert('RGB')]
    raise ValueError('MathVista row lacks its original decoded image')


def process_results(doc, results):
    result = record(doc, results[0] if results else '')
    return {'exact_match_score': result, 'submission': result}


def summary(results):
    if not results or len({x['question_id'] for x in results}) != len(results):
        raise ValueError('Empty/duplicate MathVista results')
    total = len(results)
    correct = sum(x['true_false'] for x in results)
    groups = defaultdict(list)
    for r in results:
        groups[r['question_type']].append(r)
    return dict(scoring=PROTOCOL, total=total, correct=correct, accuracy=100*correct/total,
        parse_failures=sum(x['parse_failure'] for x in results),
        question_types={k: {'total':len(v), 'correct':sum(x['true_false'] for x in v)} for k,v in groups.items()})


def save(name, data, args):
    from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
    path = Path(generate_submission_file(name, args))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def aggregate_results(results, args):
    scores = summary(results)
    save('mathvista_testmini_full_holdout_scores.json', scores, args)
    return scores['accuracy']


def aggregate_submission(results, args):
    summary(results)
    save('mathvista_testmini_full_holdout_predictions.json', results, args)
