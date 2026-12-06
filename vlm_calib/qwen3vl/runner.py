"""One scientific phase per process. Controller owns locks/claims and launch."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import time
import traceback

from artifacts import require,sha,write_new

VARIANTS={'atv_joint':('atv','joint'),'tamp_joint':('tamp','joint'),
          'separate_atv':('atv','separate'),'separate_tamp':('tamp','separate')}


def load_model(path):
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one assigned visible GPU required')
    model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    from adapter import targets
    targets(model,True)
    return model


def replay_smoke(model,factory,protocol):
    import torch
    from adapter import capture,decoder_output,propagate,tree_to,require
    identity,batch=next(factory())
    batch=tree_to(batch,'cuda:0')
    with torch.no_grad():
        native=model.model(**batch,use_cache=False).last_hidden_state
        sample=capture(model,batch,identity,protocol)
        for i,layer in enumerate(model.model.language_model.layers):
            raw=decoder_output(layer,sample,'cuda:0')
            sample.hidden=propagate(model.model.language_model,i,raw,sample).cpu()
        replay=model.model.language_model.norm(sample.hidden.to('cuda:0'))
        require(torch.equal(native,replay),'Real GPU full/replayed forward not bitwise equal')
    return dict(passed=True,identity=identity,layers=36,exact_equal=True,visual_calls=sample.calls)


def phase(args):
    import numpy as np
    import torch
    root,run,job,out=map(Path,(args.root,args.run,args.job,args.output))
    require(out.is_dir() and not (out/'success.json').exists(),'Controller phase output required')
    torch.set_num_threads(2);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    dense=root/'model/Qwen3-VL-8B-Instruct'
    model_dir=job/'checkpoint';report_path=job/'phases/prune/pruning.json'
    proof=json.loads(Path(args.readiness).read_text())
    require(Path(proof['code']).resolve()==Path(__file__).parent.resolve(),'Wrong runner revision')
    if args.phase=='prune':
        from data import batch_factory
        from pruning import prune_model
        method,protocol=VARIANTS[args.variant]
        cp=json.loads((run/'calibration_preparation_v1/calibration.json').read_text())
        factory,ids=batch_factory(root,args.source,protocol,1 if args.smoke else 128,cp)
        model=load_model(dense)
        if args.smoke:write_new(out/'native_replay.json',replay_smoke(model,factory,protocol))
        report=prune_model(model,factory,ids,method=method,protocol=protocol,
            science_path=Path(args.science_path),mask_dir=job/'masks')
        model_dir.mkdir(parents=True,exist_ok=False)
        model.save_pretrained(model_dir,safe_serialization=True,max_shard_size='5GB')
        from data import processor_for
        processor_for(dense).save_pretrained(model_dir)
        write_new(out/'pruning.json',report)
        write_new(out/'success.json',dict(passed=True,source=args.source,variant=args.variant,samples=report['samples'],
            checkpoint=str(model_dir),pruning_sha256=sha(out/'pruning.json'),checkpoint_files={p.name:sha(p) for p in sorted(model_dir.iterdir()) if p.is_file()}))
    elif args.phase=='accept':
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Acceptance must run on CPU')
        from acceptance import audit
        report=json.loads(report_path.read_text())
        audit_proof=audit(model_dir,dense,report,job/'masks',Path(args.science_path))
        write_new(out/'acceptance.json',audit_proof)
        write_new(out/'success.json',dict(passed=True,acceptance_sha256=sha(out/'acceptance.json')))
    elif args.phase.startswith('eval_'):
        benchmark=args.phase.removeprefix('eval_')
        from acceptance import verify_loaded
        from generation import generate
        model=load_model(dense if args.variant=='dense' else model_dir)
        if args.variant!='dense':
            accepted=json.loads((job/'phases/accept/acceptance.json').read_text())
            write_new(out/'reload.json',verify_loaded(model,accepted))
        generate(model,dense,proof['prepared'],benchmark,out/'generation',args.smoke,checkpoint_path=dense if args.variant=='dense' else model_dir)
        if args.variant!='dense':write_new(out/'post_eval_hash.json',verify_loaded(model,accepted))
        write_new(out/'success.json',dict(passed=True,generation_sha256=sha(out/'generation/generation.json')))
    else:raise ValueError('Unknown phase')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','run','job','output','readiness','phase','variant','source'):p.add_argument('--'+name,required=True)
    p.add_argument('--science-path',default=str(Path(__file__).resolve().parents[1]/'qwen2vl'/'activation_aware_pruner.py'))
    p.add_argument('--smoke',action='store_true');args=p.parse_args()
    try:phase(args)
    except BaseException:
        out=Path(args.output)
        if out.exists() and not (out/'error.json').exists():write_new(out/'error.json',dict(traceback=traceback.format_exc(),time=time.time()))
        raise
