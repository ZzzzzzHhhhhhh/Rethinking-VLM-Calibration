"""Original answer-bearing calibration records, Qwen3 processor, fixed order."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from adapter import require, tensor_sha
from pruning import write_json

SOURCES = ("mmbench", "mmmu", "okvqa", "chartqa")
CALIBRATION_PIXELS = (3136, 12845056)
EVALUATION_PIXELS = (3136, 602112)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def rgb_hash(image):
    image = image.convert('RGB')
    return hashlib.sha256(struct.pack('<QQ', *image.size) + image.tobytes()).hexdigest()


def source_path(root, source):
    root = Path(root)
    require(source in SOURCES, 'Unapproved calibration source')
    return (root/'mfs/chartqa/qwen2vl_n128_seed42_v1/calibration/joint.json' if source == 'chartqa'
            else root/'mfs/calibration_sharegpt4v'/f'{source}_calibration_sharegpt4v.json')


def records(root, source):
    data = json.loads(source_path(root, source).read_text())
    require(isinstance(data, list) and len(data) == 128, 'Original source must contain exactly128 rows')
    require(len({str(d['id']) for d in data}) == 128, 'Duplicate original source ID')
    for row in data:
        turns = row['conversations']
        require(len(turns) == 2 and [t['from'] for t in turns] == ['human', 'gpt'], 'Unsupported QA roles')
        require(turns[0]['value'].count('<image>\n') == 1 and turns[0]['value'].startswith('<image>\n'), 'Image placeholder changed')
        require(isinstance(turns[1]['value'], str) and turns[1]['value'].strip(), 'Original answer missing')
        image = (Path(root)/'mfs'/row['image']).resolve()
        require(image.is_relative_to((Path(root)/'mfs').resolve()) and image.is_file(), 'Calibration image path invalid')
    # Same RandomState(seed42).choice as the existing n128 loader. Use all rows;
    # do not sample from n256, duplicate rows, or resample a different set.
    order = np.random.RandomState(42).choice(np.arange(128), 128, replace=False).tolist()
    return [data[i] for i in order], order


def processor_for(model, evaluation=False):
    low, high = EVALUATION_PIXELS if evaluation else CALIBRATION_PIXELS
    processor = AutoProcessor.from_pretrained(model, local_files_only=True, min_pixels=low, max_pixels=high)
    require(processor.image_processor.patch_size == 16, 'Not Qwen3 image patch size16')
    require(processor.image_processor.merge_size == 2, 'Not Qwen3 spatial merge2')
    return processor


def messages(row, protocol):
    require(protocol in ('joint', 'separate'), 'Unknown protocol')
    question = row['conversations'][0]['value'].removeprefix('<image>\n')
    require('<image>' not in question, 'Unexpected visual marker in question')
    content = ([{'type': 'image'}, {'type': 'text', 'text': question}]
               if protocol == 'joint' else question)
    return [{'role': 'user', 'content': content},
            {'role': 'assistant', 'content': row['conversations'][1]['value']}]


def encode(processor, root, row, protocol):
    text = processor.apply_chat_template(messages(row, protocol), tokenize=False, add_generation_prompt=False)
    kwargs = dict(text=[text], padding=False, return_tensors='pt')
    if protocol == 'joint':
        # Let the actual Qwen3 processor resize once using patch16/merge2. No
        # old qwen_vl_utils patch14 pre-resize or visual-token hardcoded length.
        with Image.open(Path(root)/'mfs'/row['image']) as image:
            kwargs['images'] = [image.convert('RGB')]
            batch = processor(**kwargs)
    else:
        batch = processor(**kwargs)
    return dict(batch)


def strip_visual(ids, config):
    start, image, end = config.vision_start_token_id, config.image_token_id, config.vision_end_token_id
    out, blocks, i = [], 0, 0
    while i < len(ids):
        if ids[i] == start:
            j = i + 1
            while j < len(ids) and ids[j] == image:
                j += 1
            require(j > i+1 and j < len(ids) and ids[j] == end, 'Malformed visual token block')
            blocks += 1
            i = j + 1
        else:
            require(ids[i] not in (image, end, config.video_token_id), 'Unwrapped visual token')
            out.append(ids[i]); i += 1
    require(blocks == 1, 'Expected exactly one visual block')
    return out


def validate_all(root, output):
    from transformers import AutoConfig
    model = Path(root)/'model/Qwen3-VL-8B-Instruct'
    config, processor = AutoConfig.from_pretrained(model, local_files_only=True), processor_for(model)
    report = dict(status='passed', source_count=4, original_rows=512, samples_per_source=128, seed=42,
                  pixels=list(CALIBRATION_PIXELS), sources={}, semantic_disjointness_proven=False)
    for source in SOURCES:
        data, order = records(root, source)
        evidence = []
        for i, row in enumerate(data):
            joint, separate = encode(processor, root, row, 'joint'), encode(processor, root, row, 'separate')
            jids, sids = joint['input_ids'][0].tolist(), separate['input_ids'][0].tolist()
            require(strip_visual(jids, config) == sids, 'Joint/separate QA or original answer tokens differ')
            require(not any(k in separate for k in ('pixel_values', 'image_grid_thw')), 'Separate processor produced vision')
            visual = jids.count(config.image_token_id)
            require(visual == int(joint['image_grid_thw'].prod(-1).sum()) // 4, 'Processor visual alignment failed')
            with Image.open(Path(root)/'mfs'/row['image']) as image:
                rgb = rgb_hash(image)
            evidence.append(dict(id=str(row['id']), original_index=order[i], image=row['image'], rgb_sha256=rgb,
                file_sha256=sha(Path(root)/'mfs'/row['image']), joint_tokens=len(jids), text_tokens=len(sids),
                image_tokens=visual, grid=joint['image_grid_thw'].tolist(), complete_qa_tokens_sha256=tensor_sha(separate['input_ids']),
                joint_input_ids_sha256=tensor_sha(joint['input_ids']), original_answer=row['conversations'][1]['value']))
            if (i+1) % 16 == 0:
                print(json.dumps(dict(source=source, processed=i+1)), flush=True)
        report['sources'][source] = dict(original_path=str(source_path(root, source)), original_sha256=sha(source_path(root, source)),
                                         permutation=order, ordered_ids=[str(x['id']) for x in data], records=evidence)
    write_json(output, report)
    return report


def batch_factory(root, source, protocol, count, proof):
    require(count in (1, 128), 'Invalid sample count')
    data, order = records(root, source)
    expected = proof['sources'][source]
    require(sha(source_path(root, source)) == expected['original_sha256'], 'Original source changed')
    require(order == expected['permutation'], 'Calibration order changed')
    processor = processor_for(Path(root)/'model/Qwen3-VL-8B-Instruct')
    def factory():
        for row, locked in zip(data[:count], expected['records'][:count]):
            require(sha(Path(root)/'mfs'/row['image']) == locked['file_sha256'], 'Calibration image changed')
            batch = encode(processor, root, row, protocol)
            key = 'joint_input_ids_sha256' if protocol == 'joint' else 'complete_qa_tokens_sha256'
            require(tensor_sha(batch['input_ids']) == locked[key], 'Calibrated QA tokens changed')
            yield str(row['id']), batch
    return factory, expected['ordered_ids'][:count]
