import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'vlm_calib/qwen3vl'))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from artifacts import digest, write_new
from acceptance import audit, verify_loaded
from overlap import canonical, corroborate, filter_rows
from pruning import prune_model
from tests.test_qwen3vl_adapter import tiny_model, batch


class OverlapTests(unittest.TestCase):
    def test_option_rotation(self):
        a=dict(question='why?',A='cat',B='dog',answer='A')
        b=dict(question='why?',A='dog',B='cat',answer='B')
        self.assertEqual(canonical(a,'mmbench'),canonical(b,'mmbench'))
        b['answer']='A'
        self.assertNotEqual(canonical(a,'mmbench'),canonical(b,'mmbench'))

    def test_empty_choices_not_swallowed(self):
        row=dict(image='mmbench/images/dev_1.jpg',conversations=[dict(from_='human'),dict(from_='gpt')])
        row['conversations']=[{'from':'human','value':'<image>\nq\nA. cat\nB. dog\nC. \nD. '}, {'from':'gpt','value':'B'}]
        doc=dict(index=1,question='q',A='cat',B='dog',C='nan',D='nan',answer='B')
        self.assertEqual(corroborate(row,'mmbench',doc),canonical(doc,'mmbench'))
        doc['question']='other'
        with self.assertRaisesRegex(ValueError,'question'):corroborate(row,'mmbench',doc)

    def test_cross_source_and_rotation_closure(self):
        selected=[dict(source=('mmbench','mmmu','okvqa','chartqa')[i//128], original_index=i%128,
                       dataset_id=str(5000+i),qa_key='q'+str(i),rgb_sha256=['rgb'+str(i)]) for i in range(512)]
        rows=[dict(row_index=i,dataset_id=str(v),qa_key='unused',rgb_sha256=[rgb])
              for i,(v,rgb) in enumerate([(1,'rgb511'),(1000001,'another'),(2,'keep')])]
        out=filter_rows(rows,selected,'mmbench')
        self.assertEqual(out['retained_count'],1)
        self.assertEqual(out['scored_base_groups'],1)
        self.assertIn('chartqa:127',out['excluded'][0]['matched_calibration']['exact_decoded_rgb_image'])
        self.assertIn('same_mmbench_option_rotation_group',out['excluded'][1]['matched_calibration'])

    def test_duplicate_eval_identity_rejected(self):
        selected=[dict(source='chartqa',original_index=i,dataset_id=str(i),qa_key='q',rgb_sha256=['r']) for i in range(512)]
        rows=[dict(row_index=i,dataset_id='1',qa_key='x',rgb_sha256=['z']) for i in range(2)]
        with self.assertRaisesRegex(ValueError,'Duplicate'):filter_rows(rows,selected,'chartqa')

    def test_immutable_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.json';write_new(path,{'x':1})
            with self.assertRaises(FileExistsError):write_new(path,{'x':2})
            self.assertEqual(json.loads(path.read_text()),{'x':1})


class AcceptanceTests(unittest.TestCase):
    def test_saved_reload_and_corrupt_mask(self):
        torch.set_num_threads(1);torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);model=tiny_model();model.save_pretrained(base/'dense')
            inputs=batch(True)
            def factory():yield 'sample',inputs
            report=prune_model(model,factory,['sample'],method='atv',protocol='joint',
                science_path=os.environ.get('QWEN3_SCIENCE_SOURCE', str(Path(__file__).resolve().parents[1] / 'vlm_calib' / 'qwen2vl' / 'activation_aware_pruner.py')),mask_dir=base/'masks',strict=False)
            model.save_pretrained(base/'saved')
            proof=audit(base/'saved',base/'dense',report,base/'masks',os.environ.get('QWEN3_SCIENCE_SOURCE', str(Path(__file__).resolve().parents[1] / 'vlm_calib' / 'qwen2vl' / 'activation_aware_pruner.py')),False)
            from transformers import Qwen3VLForConditionalGeneration
            loaded=Qwen3VLForConditionalGeneration.from_pretrained(base/'saved',torch_dtype=torch.bfloat16,attn_implementation='sdpa')
            self.assertTrue(verify_loaded(loaded,proof,False)['passed'])
            with torch.no_grad():next(loaded.parameters()).reshape(-1)[0]+=1
            with self.assertRaisesRegex(ValueError,'altered'):verify_loaded(loaded,proof,False)
            p=base/'masks'/report['masks'][0]['mask_file'];raw=bytearray(p.read_bytes());raw[0]^=1;p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'Mask hash'):audit(base/'saved',base/'dense',report,base/'masks',os.environ.get('QWEN3_SCIENCE_SOURCE', str(Path(__file__).resolve().parents[1] / 'vlm_calib' / 'qwen2vl' / 'activation_aware_pruner.py')),False)


if __name__=='__main__':unittest.main()
