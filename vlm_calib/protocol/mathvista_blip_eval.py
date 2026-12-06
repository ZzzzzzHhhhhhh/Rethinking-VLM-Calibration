"""BLIP-2 full MathVista adapter; references are used for identity/scoring only."""
import argparse
import json
import os
from pathlib import Path
from disjoint_eval import Guard, require, write_new, file_sha, digest
from full_eval_policy import parent_file
from mathvista_lmms import visual, summary
from mathvista_scoring import prompt, record, PROTOCOL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_json', default=None, help='Compatibility argument; must be the new full parent parquet')
    ap.add_argument('--images_dir', default=None, help='Legacy compatibility; parquet contains original images')
    ap.add_argument('--ckpt');ap.add_argument('--vit_ckpt');ap.add_argument('--t5_ckpt')
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--device', default='cuda');ap.add_argument('--max_samples', type=int)
    args=ap.parse_args()
    require(args.batch_size>0, 'batch size must be positive')
    require(bool(args.ckpt) != bool(args.vit_ckpt or args.t5_ckpt), 'provide one full checkpoint or both split checkpoints')
    require(bool(args.vit_ckpt)==bool(args.t5_ckpt), 'both split checkpoints required')
    require(args.max_samples is None or args.max_samples>0, 'positive smoke count required')
    path=parent_file('mathvista')
    require(not args.eval_json or Path(args.eval_json).resolve()==path.resolve(),
            'old MC-only JSON is unsupported; use '+str(path))
    output=os.environ.get('CALIBRATION_ISOLATION_REPORT_DIR')
    require(output, 'CALIBRATION_ISOLATION_REPORT_DIR required')
    output=Path(output)
    require(not output.exists() or not any(output.iterdir()), 'new empty MathVista report directory required')
    output.mkdir(parents=True,exist_ok=True)
    from datasets import Dataset
    rows=Dataset.from_parquet(str(path))
    guard=Guard.environment([p for p in (args.ckpt,args.vit_ckpt,args.t5_ckpt) if p])
    rows,receipt=guard.filter(rows,'mathvista',visual_fn=visual,report=output/'mathvista.isolation.json')
    if args.max_samples is not None:
        rows=rows.select(range(min(args.max_samples,len(rows))))
    # All checks precede model construction/forward. No reference answer is
    # passed to predict_answers; reference-answer forward is calibration-only.
    import torch
    from lavis.models import load_model
    from lavis.processors import load_processor
    from load_blip2_t5_split_ckpts import load_blip2_t5_for_eval
    if args.ckpt:
        model=load_model('blip2_t5','pretrain_flant5xl',is_eval=True,device=args.device,checkpoint=args.ckpt)
    else:
        model=load_blip2_t5_for_eval(args.device,vit_ckpt=args.vit_ckpt,t5_ckpt=args.t5_ckpt)
    vis=load_processor('blip_image_eval').build(image_size=224)
    text=load_processor('blip_question').build(max_words=99999,remove_punctuation=False)
    records=[]
    for start in range(0,len(rows),args.batch_size):
        batch=[rows[i] for i in range(start,min(start+args.batch_size,len(rows)))]
        inputs={'image':torch.stack([vis(visual(r)[0]) for r in batch]).to(args.device),
                'text_input':[text(prompt(r)) for r in batch]}
        with torch.no_grad():
            predictions=model.predict_answers(inputs,num_beams=5,max_len=10,min_len=1,inference_method='generate')
        require(len(predictions)==len(batch),'missing batch predictions')
        records.extend(record(r,pred) for r,pred in zip(batch,predictions))
    require(len(records)==len(rows),'incomplete MathVista evaluation')
    result=summary(records)
    result.update(formal_unlimited=args.max_samples is None,manifest_sha256=guard.sha,
        original_count=receipt['original_count'],filtered_full_count=receipt['retained_count'],
        retained_ids=[r['question_id'] for r in records],generation={'num_beams':5,'max_len':10,'min_len':1},
        benchmark='MathVista_full_holdout',metric='offline_typed_exact_match_percent')
    write_new(output/'predictions.json',records);write_new(output/'result.json',result)
    write_new(output/('complete.json' if args.max_samples is None else 'smoke_complete.json'),
        {'scoring':PROTOCOL,'formal_unlimited':args.max_samples is None,'count':len(records),
         'files':{p.name:file_sha(p) for p in output.glob('*.json')}})
    metrics=os.environ.get('LAVIS_METRICS_JSONL')
    if metrics:
        with open(metrics,'a',encoding='utf-8') as f:
            f.write(json.dumps(dict(benchmark='MathVista_full_holdout',value=result['accuracy'],n=len(records),
                calib_tag=os.environ.get('LAVIS_EVAL_CALIB_TAG',''),
                scoring=PROTOCOL,formal_unlimited=args.max_samples is None,result_path=str(output/'result.json')))+'\n')
    print(json.dumps(result))
