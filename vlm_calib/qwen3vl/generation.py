"""Native Qwen3 generation with fixed, exported original benchmark protocols."""
import json
from pathlib import Path

from PIL import Image
import torch

from artifacts import require, sha, digest, write_new
from data import processor_for
from overlap import rgb_hash
from adapter import tensor_sha


def trim_answer(text, until):
    require(isinstance(until,list) and all(isinstance(t,str) for t in until), 'Invalid stop strings')
    return text[:min([len(text)]+[text.index(t) for t in until if t and t in text])].strip()


def eval_messages(row, protocol):
    require(protocol['interleave_visuals'] is False, 'Changed original image ordering')
    return [{'role':'system','content':protocol['system_prompt']},
            {'role':'user','content':[{'type':'image'} for _ in row['images']]+
             [{'type':'text','text':row['prompt'].replace('<image>','')}]}]


def encode_eval(processor, prepared, row, protocol):
    text=processor.apply_chat_template(eval_messages(row,protocol),tokenize=False,add_generation_prompt=True)
    images=[]
    try:
        for info in row['images']:
            path=(Path(prepared)/info['path']).resolve()
            require(path.is_relative_to(Path(prepared).resolve()), 'Unsafe image path')
            require(sha(path)==info['file_sha256'],'Exported image changed')
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
            require(rgb_hash(images[-1])==info['rgb_sha256'],'Exported RGB changed')
        batch=processor(text=[text],images=images,padding=False,return_tensors='pt')
    finally:
        for image in images:image.close()
    return dict(batch)


def prepared_rows(prepared,source,smoke):
    prepared=Path(prepared);manifest=json.loads((prepared/'manifest.json').read_text())
    for name,h in manifest['files'].items():require(sha(prepared/name)==h,'Prepared manifest file changed')
    filters=json.loads((prepared/'filters.json').read_text())[source]
    all_rows=json.loads((prepared/(source+'.json')).read_text())
    selected=filters['retained'][:1] if smoke else filters['retained']
    rows=[]
    for item in selected:
        row=all_rows[item['row_index']]
        require(row['dataset_id']==item['dataset_id'] and row['row_index']==item['row_index'],'Filter loader differs')
        require(digest(row['prompt'])==row['prompt_sha256'],'Prompt changed')
        rows.append(row)
    return rows,manifest['protocols'][source]


@torch.no_grad()
def generate(model,processor_path,prepared,source,output,smoke=False,checkpoint_path=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    rows,protocol=prepared_rows(prepared,source,False)
    from disjoint_eval import filter_environment
    require(all('isolation_document' in row for row in rows),
            'Old prepared data lacks the new isolation identity view; prepare a new version, do not modify frozen results')
    identity_rows = [dict(row, **row['isolation_document']) for row in rows]
    filter_environment(identity_rows, source, [checkpoint_path], [prepared],
        report=output/'isolation.json', mode='assert')
    if smoke:
        rows = rows[:1]
    processor=processor_for(processor_path,evaluation=True)
    gen=protocol['generation'];require(not gen.get('do_sample',False) and gen.get('temperature',0)==0,'Must decode greedily')
    before={n:tensor_sha(t) for n,t in model.state_dict().items()}
    visual_calls={'vision':0,'main_merger':0,'deepstack_mergers':0}
    def count(name):
        def hook(module,args):visual_calls[name]+=1
        return hook
    vision=model.model.visual
    handles=[vision.register_forward_pre_hook(count('vision')),vision.merger.register_forward_pre_hook(count('main_merger'))]
    handles += [m.register_forward_pre_hook(count('deepstack_mergers')) for m in vision.deepstack_merger_list]
    try:
        with (output/'responses.jsonl').open('x',encoding='utf-8') as f:
            for i,row in enumerate(rows):
                batch=encode_eval(processor,prepared,row,protocol)
                require(int((batch['input_ids']==model.config.image_token_id).sum())==int(batch['image_grid_thw'].prod(-1).sum())//4,
                        'Evaluation visual token alignment differs')
                inputs={k:v.to(next(model.parameters()).device) for k,v in batch.items()}
                ids=model.generate(**inputs,eos_token_id=processor.tokenizer.eos_token_id,
                    pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                    do_sample=False,num_beams=1,max_new_tokens=gen['max_new_tokens'],use_cache=True)
                generated=ids[0,inputs['input_ids'].shape[1]:]
                eos=(generated==processor.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos):generated=generated[:int(eos[0])]
                raw=processor.batch_decode([generated],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
                record=dict(row_index=row['row_index'],dataset_id=row['dataset_id'],response=trim_answer(raw,gen['until']),
                            raw_response=raw,input_ids_sha256=tensor_sha(batch['input_ids']),
                            image_grid_thw=batch['image_grid_thw'].tolist(),generated_ids=generated.tolist())
                f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
                print(json.dumps({'benchmark':source,'generated':i+1,'total':len(rows),'id':row['dataset_id']}),flush=True)
    finally:
        for h in handles:h.remove()
    require(visual_calls==dict(vision=len(rows),main_merger=len(rows),deepstack_mergers=3*len(rows)),
            'Evaluation lost/repeated vision path')
    require(before=={n:tensor_sha(t) for n,t in model.state_dict().items()}, 'Evaluation altered tensor hashes')
    write_new(output/'generation.json',dict(passed=True,source=source,smoke=smoke,limit=1 if smoke else None,
        count=len(rows),ordered_ids=[r['dataset_id'] for r in rows],visual_calls=visual_calls,
        all_tensor_hashes=before,response_sha256=sha(output/'responses.jsonl'),
        prepared_manifest_sha256=sha(Path(prepared)/'manifest.json'),protocol=protocol))
