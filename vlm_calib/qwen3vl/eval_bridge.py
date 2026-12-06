"""CPU-only original task loader/scorer; never imports a model interface.

Runs in the unchanged qwen2vl environment to avoid the lmms-eval/antlr install
conflict in qwen3vl. Qwen3 generation consumes the exported prompt/image records.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

from artifacts import digest, require, sha, write_new
from overlap import SOURCES, ID_FIELDS, canonical, corroborate, filter_rows, original_identity, rgb_hash

TASKS = dict(mmbench='mmbench_en_dev_local', mmmu='mmmu_val_local',
             okvqa='okvqa_val2014_local', chartqa='chartqa_test_full_local_v1')
COUNTS = dict(mmbench=4329, mmmu=900, okvqa=5046, chartqa=2500)
PRIMARY = dict(mmbench='exact_match_score', mmmu='exact_match_score', okvqa='exact_match', chartqa='relaxed_overall')


def task_manager(root):
    from lmms_eval.tasks import TaskManager
    from lmms_eval.api.task import ConfigurableTask
    from full_eval_policy import install_task_loader
    install_task_loader(ConfigurableTask)
    bundle = Path(root)/'Results/qwen2vl7b_chartqa_n128_ar50_20261027_v1/task_bundle'
    manager = TaskManager(include_path=str(bundle), include_defaults=False, model_name='qwen2_vl')
    require(set(manager.all_tasks) == set(TASKS.values()), 'Task bundle changed')
    return manager, bundle


def docs_for(obj):
    return obj.test_docs() if obj.has_test_docs() else obj.validation_docs()


def function_files(obj, bundle):
    files = set(bundle.glob('*.py')) | set(bundle.glob('*.yaml'))
    funcs = [obj.config.process_results, obj.config.doc_to_text, obj.config.doc_to_visual]
    funcs += list(obj.aggregation().values())
    for fn in funcs:
        while hasattr(fn, 'func'):
            fn = fn.func
        if callable(fn):
            path = inspect.getsourcefile(fn)
            if path:
                files.add(Path(path))
    return {str(p): sha(p) for p in sorted(files)}


def metadata(root, source, docs):
    result = {str(d[ID_FIELDS[source]]):d for d in docs}
    if source == 'mmmu':
        import pyarrow.parquet as pq
        for p in sorted((root/'project/Tamp/MMMU_single_image').glob('*/dev-*.parquet')):
            for d in pq.read_table(p, columns=['id','question','answer','options','question_type']).to_pylist():
                require(d['id'] not in result, 'Repeated MMMU dev ID')
                result[d['id']] = d
    elif source == 'chartqa':
        for split in ('human','augmented'):
            p = root/f'mfs/chartqa/ChartQA Dataset/train/train_{split}.json'
            for i,d in enumerate(json.loads(p.read_text())):
                identity = f'chartqa_train_{split}_{i:06d}'
                result[identity] = dict(id=identity, question=d['query'],answer=d['label'],imgname=d['imgname'])
    return result


def prepare(root, calibration, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'images').mkdir()
    proof = json.loads(Path(calibration).read_text())
    require(proof['status']=='passed' and proof['original_rows']==512, 'Calibration not verified')
    manager,bundle = task_manager(root)
    selected, all_rows, protocols = [], {}, {}
    for source in SOURCES:
        obj = manager.load_task_or_group([TASKS[source]])[TASKS[source]]
        docs = docs_for(obj)
        require(len(docs)==COUNTS[source], 'Original benchmark count differs')
        meta = metadata(root,source,docs)
        locked = proof['sources'][source]
        path = Path(locked['original_path'])
        require(sha(path)==locked['original_sha256'], 'Calibration source changed')
        original = json.loads(path.read_text())
        for r in locked['records']:
            row = original[r['original_index']]
            identity = original_identity(row,source)
            doc = None if source=='okvqa' else meta.get(identity)
            key = corroborate(row,source,doc)
            from PIL import Image
            image_path = root/'mfs'/row['image']
            require(sha(image_path)==r['file_sha256'], 'Calibration image changed')
            with Image.open(image_path) as image:
                require(rgb_hash(image)==r['rgb_sha256'], 'Calibration RGB differs')
            if source=='chartqa':
                require(Path(row['image']).name==doc['imgname'], 'ChartQA metadata image differs')
            selected.append(dict(source=source,dataset_id=identity,original_index=r['original_index'],
                                 original_id=r['id'],qa_key=key,rgb_sha256=[r['rgb_sha256']],
                                 file_sha256=r['file_sha256'],original_row_sha256=digest(row)))
        rows=[]
        for i,doc in enumerate(docs):
            visuals = obj.doc_to_visual(doc)
            require(isinstance(visuals,list) and visuals, 'Missing task visuals')
            image_records=[]
            for image in visuals:
                rgb=rgb_hash(image);p=output/'images'/(rgb+'.png')
                if not p.exists():
                    with p.open('xb') as f:
                        image.convert('RGB').save(f,format='PNG')
                image_records.append(dict(path='images/'+p.name,rgb_sha256=rgb,file_sha256=sha(p)))
            prompt=obj.doc_to_text(doc)
            require(isinstance(prompt,str) and prompt, 'Empty task prompt')
            rows.append(dict(source=source,row_index=i,dataset_id=str(doc[ID_FIELDS[source]]),
                             prompt=prompt,prompt_sha256=digest(prompt),images=image_records,
                             isolation_document={k:doc[k] for k in ('question','query','answer','answers','options','A','B','C','D','E','F') if k in doc},
                             rgb_sha256=[x['rgb_sha256'] for x in image_records],qa_key=canonical(doc,source),
                             split_type=doc.get('type'), answer_sha256=digest(str(doc['answer']))))
            if (i+1)%250==0: print(json.dumps({'export':source,'rows':i+1}),flush=True)
        all_rows[source]=rows
        gen=dict(obj.config.generation_kwargs)
        require(gen.get('temperature',0)==0 and gen.get('do_sample',False) is False and gen.get('num_beams',1)==1,
                'Generation protocol changed')
        protocols[source]=dict(task=TASKS[source],generation=gen,primary_metric=PRIMARY[source],
                               score_scale=100 if source in ('mmbench','mmmu') else 1,
                               system_prompt='You are a helpful assistant.',interleave_visuals=False,
                               source_files=function_files(obj,bundle))
    filters={s:filter_rows(all_rows[s],selected,s) for s in SOURCES}
    from full_eval_policy import filter_prepared
    filters={s:filter_prepared(all_rows[s],s,filters[s],output) for s in SOURCES}
    for source in SOURCES:
        write_new(output/(source+'.json'),all_rows[source])
    write_new(output/'filters.json',filters)
    write_new(output/'calibration_union.json',selected)
    manifest=dict(status='prepared_not_activated',protocols=protocols,
                  calibration_proof_sha256=sha(calibration),calibration_union_sha256=digest(selected),
                  files={p.name:sha(p) for p in sorted(output.glob('*.json'))},
                  counts={s:{k:filters[s][k] for k in ('original_count','retained_count','excluded_count','scored_base_groups')} for s in SOURCES},
                  overlap_disclosure='Verified identities, option-rotation groups, exact decoded RGB and exact normalized QA; not semantic/perceptual disjointness.')
    write_new(output/'manifest.json',manifest)
    print(json.dumps(manifest['counts']),flush=True)


def score(root, prepared, source, responses, output, smoke=False):
    prepared,output=Path(prepared),Path(output)
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((prepared/'manifest.json').read_text())
    for name,h in manifest['files'].items(): require(sha(prepared/name)==h,'Prepared file changed')
    protocol=manifest['protocols'][source]
    for name,h in protocol['source_files'].items(): require(sha(name)==h,'Original scorer changed')
    manager,_=task_manager(root);obj=manager.load_task_or_group([TASKS[source]])[TASKS[source]]
    docs=docs_for(obj)
    retained=json.loads((prepared/'filters.json').read_text())[source]['retained']
    if smoke: retained=retained[:1]
    rows=[json.loads(line) for line in Path(responses).read_text().splitlines()]
    require(len(rows)==len(retained), 'Incomplete response count')
    processed=[];values={};submissions=[]
    exports=json.loads((prepared/(source+'.json')).read_text())
    for response,identity in zip(rows,retained):
        require(response['dataset_id']==identity['dataset_id'] and response['row_index']==identity['row_index'], 'Response identity/order differs')
        doc=docs[identity['row_index']];export=exports[identity['row_index']]
        require(str(doc[ID_FIELDS[source]])==identity['dataset_id'], 'Original loader order changed')
        require(digest(obj.doc_to_text(doc))==export['prompt_sha256'] and canonical(doc,source)==export['qa_key'], 'Original doc changed')
        require([rgb_hash(x) for x in obj.doc_to_visual(doc)]==export['rgb_sha256'], 'Original evaluation RGB changed')
        result=obj.process_results(doc,[response['response']]);processed.append(result)
        if 'submission' in result:
            submission=result['submission'];submissions.append(submission)
            if source=='okvqa':require(submission['image']==identity['dataset_id']+'.jpg','OKVQA submission identity differs')
        for key,value in result.items():
            if key in obj.aggregation() and key!='submission':values.setdefault(key,[]).append(value)
    metrics={}
    for key,items in values.items():
        fn=obj.aggregation()[key]
        kwargs={'args':SimpleNamespace(output_path=str(output))} if 'args' in inspect.signature(fn).parameters else {}
        metrics[key]=fn(items,**kwargs)
    require(PRIMARY[source] in metrics,'Missing primary score')
    write_new(output/'processed.json',processed)
    write_new(output/'submissions.json',submissions)
    write_new(output/'result.json',dict(source=source,smoke=smoke,limit=1 if smoke else None,
        count=len(rows),metrics=metrics,metric_input_counts={k:len(v) for k,v in values.items()},
        scored_base_groups=len({int(r['dataset_id'])%1000000 for r in retained}) if source=='mmbench' else None,
        response_sha256=sha(responses),prepared_manifest_sha256=sha(prepared/'manifest.json'),
        ordered_ids=[r['dataset_id'] for r in retained],score_scale=protocol['score_scale']))


if __name__=='__main__':
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only scorer/preparation')
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','score']);p.add_argument('--root',required=True)
    p.add_argument('--calibration');p.add_argument('--prepared');p.add_argument('--source',choices=SOURCES)
    p.add_argument('--responses');p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root,a.calibration,a.output)
    else:score(a.root,a.prepared,a.source,a.responses,a.output,a.smoke)
