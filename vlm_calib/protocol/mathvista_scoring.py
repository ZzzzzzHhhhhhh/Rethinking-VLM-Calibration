"""Full MathVista, offline deterministic extraction + typed exact-match v1.

Not the official GPT-assisted extraction protocol. No references are available
to extract_prediction. Unparseable answers count as incorrect, never disappear
from the denominator. Integer/float normalization follows MathVista's scorer.
"""
import math
import re
import unicodedata

PROTOCOL = 'mathvista_full_offline_typed_exact_match_v1'
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def choices(doc):
    value = doc.get('choices')
    if value is None:
        return []
    if hasattr(value, 'tolist'):
        value = value.tolist()
    return [str(x) for x in value]


def prompt(doc, lmms_eval_specific_kwargs=None):
    text = str(doc['question']).strip()
    unit = doc.get('unit')
    if unit is not None and str(unit).strip():
        text += f' (Unit: {str(unit).strip()})'
    options = choices(doc)
    if doc['question_type'] == 'multi_choice':
        if not options:
            raise ValueError('MathVista multiple-choice row lacks choices')
        return '\n'.join([text, *[f'{LETTERS[i]}. {c}' for i, c in enumerate(options)],
                          "Answer with the option's letter from the given choices directly."])
    kind = doc['answer_type']
    if kind == 'integer':
        instruction = 'Answer with a single integer directly.'
    elif kind == 'float':
        instruction = f"Answer with a single number rounded to {int(doc['precision'])} decimal places directly."
    elif kind == 'list':
        instruction = 'Answer with the list directly, using square brackets.'
    else:
        raise ValueError('Unsupported MathVista answer type: ' + str(kind))
    return text + '\n' + instruction


def clean(value):
    return unicodedata.normalize('NFKC', str(value)).strip()


def candidate(response):
    text = clean(response)
    # Explicit final-answer delimiters only, not arbitrary last-number guessing.
    matches = list(re.finditer(r'(?:\bfinal\s+answer|\bthe\s+answer|\banswer)\s*(?:is\b|:|=)\s*', text, re.I))
    if matches:
        text = text[matches[-1].end():].strip()
    boxed = re.fullmatch(r'\\boxed\{([^{}]+)\}[.!]?', text)
    if boxed:
        text = boxed.group(1)
    return text.strip().strip('"').strip('$').strip()


def extract_prediction(response, *, question_type, answer_type, options=(), precision=None, unit=None):
    """Reference-independent extraction. None is an explicit parse failure."""
    text = candidate(response)
    if not text:
        return None
    if question_type == 'multi_choice':
        # Prefer an exact option text before interpreting a single letter.
        for option in options:
            if text.casefold().rstrip(' .') == clean(option).casefold().rstrip(' .'):
                return str(option)
        match = re.fullmatch(r'[\(\[]?([A-Za-z])[\)\].,:;!]?\s*(?:(?:[.:]|\))\s*.*)?', text)
        if match and match.group(1).upper() in LETTERS[:len(options)]:
            return str(options[LETTERS.index(match.group(1).upper())])
        # '(B) option text' is an unambiguous choice identifier.
        match = re.fullmatch(r'\(([A-Za-z])\)\s+.+', text)
        if match and match.group(1).upper() in LETTERS[:len(options)]:
            return str(options[LETTERS.index(match.group(1).upper())])
        return None
    if answer_type == 'list':
        text = text.rstrip('.')
        # Match official string comparison: preserve order and formatting.
        return text if re.fullmatch(r'\[[^\n]*\]', text) else None
    if answer_type not in ('integer', 'float'):
        raise ValueError('Unsupported MathVista answer type: ' + str(answer_type))
    if unit is not None and str(unit).strip():
        text = re.sub(r'\s*'+re.escape(str(unit).strip())+r'\.?$', '', text, flags=re.I).strip()
    text = text.rstrip('.')
    # Accept grouping commas, decimals, signs, scientific notation; reject prose
    # and competing numbers. No conversion by looking at the reference answer.
    number = r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    if not re.fullmatch(number, text):
        return None
    value = float(text.replace(',', ''))
    if not math.isfinite(value):
        return None
    return str(int(value)) if answer_type == 'integer' else str(round(value, int(precision)))


def record(doc, response):
    options = choices(doc)
    prediction = extract_prediction(response, question_type=doc['question_type'],
        answer_type=doc['answer_type'], options=options, precision=doc.get('precision'), unit=doc.get('unit'))
    # References are used only here, after prediction extraction.
    reference = str(doc['answer'])
    if doc['question_type'] == 'multi_choice' and reference not in options:
        raise ValueError('MathVista reference must be original option text, not a converted MC-only row')
    return dict(question_id=str(doc['pid']), question=doc['question'], choices=options,
        answer=reference, raw_prediction=str(response), prediction=prediction,
        parse_failure=prediction is None, true_false=prediction is not None and prediction == reference,
        question_type=doc['question_type'], answer_type=doc['answer_type'], precision=doc.get('precision'),
        metadata=doc.get('metadata') or {}, scoring=PROTOCOL)
