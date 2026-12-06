"""Build a NEW immutable dataset version; no pruning, evaluation or overwrite."""
import argparse
import copy
import io
import json
from pathlib import Path

from PIL import Image
import disjoint_eval as d
import partition_core as p
from inspect_data import read_sources, identities


def image_from(row, roots):
    value = row.get('decoded_image') or row['image']
    if isinstance(value, dict):
        value = value.get('bytes') or value.get('path')
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as image: return image.convert('RGB')
    paths = [Path(value)] if Path(value).is_absolute() else [Path(r)/value for r in roots]
    path = next((q for q in paths if q.is_file()), None)
    d.require(path, 'cannot resolve original image')
    with Image.open(path) as image: return image.convert('RGB')


def prompt(row, source):
    if source == 'mathvista':
        d.require(row.get('query'), 'original MathVista query missing; do not invent a new template')
        return row['query']
    text = row['question']
    hint = d.scalar(row.get('hint'))
    if hint: text += '\nHint: ' + hint
    text += '\n' + '\n'.join(letter + '. ' + d.scalar(row.get(letter)) for letter in 'ABCD')
    return text.strip()


def export_row(row, source, idx, image_ref):
    # Preserve original reference/identity fields in BOTH paired derivatives.
    base = {k:copy.deepcopy(row[k]) for k in ('index','pid','question','answer','A','B','C','D','choices','options') if k in row}
    original_id = str(row['index'] if source == 'mmbench' else row['pid'])
    base.update(id=original_id, dataset=source, original_row_index=idx,
                calibration_answer_protocol='reference_answer_forward_v1')
    answer = str(row['answer']).strip()
    d.require(answer, 'empty reference answer')
    q = prompt(row, source)
    joint = dict(base, image=image_ref, conversations=[{'from':'human','value':'<image>\n'+q},
                                                    {'from':'gpt','value':answer}])
    text = dict(base, conversations=[{'from':'human','value':q},{'from':'gpt','value':answer}])
    text['text'] = q + '\n' + answer
    return joint, text


def build(root, output, seed=42):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    body = {'version':p.VERSION, 'scope':['mmbench','mathvista'], 'split_seed':42,
            'sample_seed':seed, 'samples_per_source':128,
            'sources':{}, 'inputs':{}, 'files':{},
            'historical_results_modified':False, 'gpu_jobs_started':0}
    summary = {}
    all_text, task_split = [], {}
    for source, files, rows, roots in read_sources(root):
        part = p.split(identities(rows,source,roots),source,42)
        draw = p.sample(part, seed, 128)
        body['sources'][source] = part
        body['inputs'][source] = [{'path':str(f),'sha256':d.file_sha(f)} for f in files]
        # Native Arrow rows preserve all scorer fields; no prompt/metric rewrite.
        import pyarrow as pa
        import pyarrow.parquet as pq
        (output/'evaluation').mkdir(exist_ok=True)
        native = pa.concat_tables([pq.read_table(f) for f in files])
        d.require(native.num_rows == len(rows), 'native table row count changed')
        # Preserve HuggingFace Image feature metadata, so existing doc_to_visual
        # receives PIL images rather than untyped byte dictionaries.
        pq.write_table(native,output/'evaluation'/(source+'_parent.parquet'))
        pq.write_table(native.take(pa.array(part['eval_indices'],type=pa.int64())),
                       output/'evaluation'/(source+'_heldout.parquet'))
        joint_rows, text_rows = [], []
        for idx in draw['indices']:
            row = rows[idx]
            rgb = next(k[4:] for k in part['identities'][idx]['keys'] if k.startswith('rgb:'))
            image_path = output/'images'/source/(rgb+'.png')
            image_path.parent.mkdir(parents=True,exist_ok=True)
            if not image_path.exists():
                with image_from(row, roots) as image: image.save(image_path, format='PNG')
            d.require(d.image_hash(image_path)==rgb, 'lossless image export changed RGB')
            # Relative to the declared new dataset root, portable between hosts.
            j,t = export_row(row,source,idx,image_path.relative_to(output).as_posix())
            p.check_calibration(d.identity(j,source,[output]),part)
            p.check_calibration(d.identity(t,source),part)
            joint_rows.append(j);text_rows.append(t)
        d.write_new(output/(source+'_calibration_sharegpt4v.json'),joint_rows)
        d.write_new(output/(source+'.json'),text_rows)
        d.write_new(output/(source+'_task_split.json'),{source:[0,128]})
        d.write_new(output/(source+'_selection.json'),draw)
        d.write_new(output/(source+'_eval_indices.json'),part['eval_indices'])
        task_split[source] = [len(all_text),len(all_text)+128]
        all_text.extend(text_rows)
        summary[source] = {k:part[k] for k in ('original_count','group_count','pool_group_count','eval_group_count')}
        summary[source].update(calibration_pool_rows=len(part['pool_indices']),
                               evaluation_rows=len(part['eval_indices']),selected=128,
                               exact_overlap=0,selected_order_sha256=draw['order_sha256'])
        print(json.dumps({source:summary[source]}),flush=True)
    d.write_new(output/'two_calibration_qa_seed42.json',all_text)
    d.write_new(output/'two_calibration_qa_seed42_task_split.json',task_split)
    d.write_new(output/'exclusion_plan.example.json', {
        'comparison_group':'REPLACE_WITH_NEW_COMPARISON_GROUP',
        'provenance':'actual_selected_rows_or_full_candidate_superset',
        'partition_manifests':[str(output/'partitions.json')],
        'calibration':[{'source':s,'path':str(output/(s+'_calibration_sharegpt4v.json')),
                        'image_roots':[str(output)]} for s in body['sources']],
        'checkpoints':['REPLACE_WITH_ACTUAL_DENSE_AND_PRUNED_CHECKPOINT_PATHS']})
    for f in sorted(output.rglob('*')):
        if f.is_file():body['files'][f.relative_to(output).as_posix()]=d.file_sha(f)
    d.write_new(output/'partitions.json',p.seal(body))
    summary.update(version=p.VERSION,split_seed=42,sample_seed=seed,
                   manifest_sha256=d.file_sha(output/'partitions.json'))
    d.write_new(output/'summary.json',summary)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();build(args.root,args.output,args.seed)
