"""Reference-answer calibration contract v1; no evaluation-data lookup."""
import copy
import re

QA_PROTOCOL = 'reference_answer_forward_v1'
QA_SOURCES = ('mmbench', 'mmmu', 'okvqa', 'ok_vqa', 'ok-vqa', 'mathvista', 'chartqa', 'vqav2', 'vqa_v2')
ANSWER_KEYS = ('reference_answer', 'text_output', 'answer', 'output')
VISUAL_KEYS = ('image', 'images', 'image_path', 'image_file', 'video', 'videos', 'video_path', 'video_file')


class CalibrationAnswerError(ValueError):
    """Fail closed; never replace this sample with a different one."""


def qa_turns(record, context='', strip_visual=False):
    """Keep full ordered QA turns. Raw C4/captions require no invented target."""
    if isinstance(record, str):
        record = {'text': record}
    if not isinstance(record, dict):
        raise CalibrationAnswerError('Calibration row must be text or a mapping')
    source = ' '.join(str(record.get(k, '')) for k in ('dataset', 'source', 'source_dataset', 'id')) + ' ' + str(context)
    required = any(name in source.lower() for name in QA_SOURCES) or 'question' in record
    explicit = []
    for key in ANSWER_KEYS:
        if key in record:
            value = record[key]
            if not isinstance(value, str) or not value.strip():
                raise CalibrationAnswerError(f'{context}: {key} must be a nonempty reference string; resolve ambiguous labels upstream')
            explicit.append(value)
    if len(set(explicit)) > 1:
        raise CalibrationAnswerError(f'{context}: conflicting reference-answer fields')
    raw = record.get('conversations', record.get('messages'))
    if raw is not None:
        if not isinstance(raw, list) or not raw:
            raise CalibrationAnswerError(f'{context}: invalid conversations')
        turns = []
        for i, turn in enumerate(raw):
            role = {'human': 'human', 'user': 'human', 'gpt': 'gpt', 'assistant': 'gpt'}.get(turn.get('from', turn.get('role')))
            value = turn.get('value', turn.get('content'))
            if role != ('human' if i % 2 == 0 else 'gpt') or not isinstance(value, str) or not value.strip():
                raise CalibrationAnswerError(f'{context}: invalid QA role/order/content at turn {i}')
            turns.append({'from': role, 'value': value})
        if turns[-1]['from'] == 'human' and explicit:
            turns.append({'from': 'gpt', 'value': explicit[0]})
        elif explicit and turns[-1]['value'] != explicit[0]:
            raise CalibrationAnswerError(f'{context}: assistant content differs from explicit reference')
        # Conversations are QA unless explicitly known to be unlabelled web/caption input.
        required = required or not any(name in source.lower() for name in ('c4', 'cc3m', 'caption'))
    else:
        text = next((record[k] for k in ('text_input', 'question', 'text', 'prompt', 'caption')
                     if isinstance(record.get(k), str) and record[k].strip()), None)
        if text is None:
            raise CalibrationAnswerError(f'{context}: no calibration text')
        turns = [{'from': 'human', 'value': text}]
        if explicit:
            turns.append({'from': 'gpt', 'value': explicit[0]})
    if required and turns[-1]['from'] != 'gpt':
        raise CalibrationAnswerError(f'{context}: QA reference answer missing; use the original calibration QA records, not evaluation labels')
    if strip_visual:
        for turn in turns:
            if turn['from'] == 'human':
                turn['value'] = turn['value'].replace('<image>\n', '').replace('<image>', '').replace('<video>\n', '').replace('<video>', '')
    return turns


def qa_normalize(record, context='', text_only=False):
    if isinstance(record, str):
        record = {'text': record}
    out = copy.deepcopy(record)
    if text_only:
        if any(k in out for k in VISUAL_KEYS):
            raise CalibrationAnswerError(f'{context}: text-only record still has visual fields; derive the paired text file first')
    turns = qa_turns(out, context)
    if text_only and any(marker in t['value'] for t in turns for marker in ('<image>', '<video>', '<|image_pad|>', '<|vision_start|>')):
        raise CalibrationAnswerError(f'{context}: visual placeholder in text-only record')
    out['conversations'] = turns
    out['calibration_answer_protocol'] = QA_PROTOCOL
    return out


def qa_text_record(record, index):
    out = qa_normalize(record, str(index), text_only=True)
    out.setdefault('id', index)
    out['text'] = '\n'.join(t['value'] for t in out['conversations'])
    return out


def qa_check_length(input_ids, max_length, context='calibration'):
    if max_length is not None and input_ids.shape[-1] > int(max_length):
        raise CalibrationAnswerError(f'{context}: {input_ids.shape[-1]} tokens exceed the existing {max_length} budget; refusing to truncate reference answers')


def qa_preprocess(preprocess, sources, tokenizer, **kwargs):
    # Run the original template untruncated, then enforce the ORIGINAL budget.
    unbounded = copy.deepcopy(tokenizer)
    unbounded.model_max_length = 10**9
    batch = preprocess(sources, unbounded, **kwargs)
    for ids in batch['input_ids']:
        qa_check_length(ids, tokenizer.model_max_length)
    return batch


def qa_t5_check(tokenizer, texts, max_length):
    if isinstance(texts, str):
        texts = [texts]
    if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
        raise CalibrationAnswerError('Empty T5 calibration input/reference')
    tokens = tokenizer(texts, padding='longest', truncation=False, return_tensors='pt')
    qa_check_length(tokens.input_ids, max_length, 'T5 calibration')
    return tokens
