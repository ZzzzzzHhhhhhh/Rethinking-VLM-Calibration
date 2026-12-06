import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'vlm_calib/protocol'))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import disjoint_eval as d


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.img = self.root/'a.png'
        Image.new('RGB', (3, 2), 'red').save(self.img)
        self.other = self.root/'b.png'
        Image.new('RGB', (3, 2), 'blue').save(self.other)
        self.ckpt = self.root/'model'
        self.ckpt.mkdir()
        (self.ckpt/'config.json').write_text('{}')
        (self.ckpt/'model.safetensors').write_bytes(b'fixture-weights-not-a-model')
        self.rows = [{'id':'mmbench_000000','image':'a.png',
                      'conversations':[{'from':'human','value':'<image>\nCalibration?\nA. One\nB. Two'},
                                       {'from':'gpt','value':'A'}]}]
        self.cal = self.root/'cal.json'
        self.cal.write_text(json.dumps(self.rows))
        self.plan = {'comparison_group':'fixtures-only',
            'provenance':'actual_selected_rows_or_full_candidate_superset',
            'calibration':[{'source':'mmbench','path':str(self.cal)}],
            'checkpoints':[str(self.ckpt)]}
        self.man = self.root/'manifest.json'
        d.write_new(self.man,d.build_manifest(self.plan))

    def guard(self):
        return d.Guard(self.man,[self.ckpt])

    def test_same_image_renamed_cross_source(self):
        renamed=self.root/'renamed.bmp';Image.open(self.img).save(renamed)
        rows=[{'question_id':7,'question':'different question','answer':'yes','image':str(renamed)},
              {'question_id':8,'question':'new question','answer':'yes','image':str(self.other)}]
        kept,r=self.guard().filter(rows,'okvqa')
        self.assertEqual([x['question_id'] for x in kept],[8]);self.assertEqual(r['excluded_count'],1)

    def test_question_only_match_retained(self):
        kept,r=self.guard().filter([{'index':10,'question':'Calibration?','answer':'different'},
                                    {'index':11,'question':'new?','answer':'A'}],'mmbench')
        self.assertEqual([x['index'] for x in kept],[10,11])

    def test_complete_qa_duplicate_different_image_excluded(self):
        kept,r=self.guard().filter([{'index':10,'question':'Calibration?','answer':'One','image':str(self.other)},
                                    {'index':11,'question':'new?','answer':'A'}],'mmbench')
        self.assertEqual([x['index'] for x in kept],[11])
        self.assertTrue(any(k.startswith('qa:') for k in r['excluded'][0]['matches']))

    def test_missing_references_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError,'QA references missing'):
            self.guard().filter([{'index':999,'question':'new?','image':str(self.other)}],'mmbench')

    def test_choice_rotation_resolves_answer_text(self):
        a=d.identity({'index':1,'question':'Q','A':'cat','B':'dog','answer':'A'},'mmbench')
        b=d.identity({'index':2,'question':'Q','A':'dog','B':'cat','answer':'B'},'mmbench')
        self.assertTrue({k for k in a['keys'] if k.startswith('qa:')} & set(b['keys']))

    def test_visual_option_reference_is_not_erased(self):
        a=d.identity({'id':'dev_A_1','question':'Which figure?','options':['<image 1>','<image 2>'],'answer':'A'},'mmmu')
        b=d.identity({'id':'dev_A_2','question':'Which figure?','options':['<image 1>','<image 2>'],'answer':'B'},'mmmu')
        d.require_qa_identity(a);d.require_qa_identity(b)
        self.assertFalse({k for k in a['keys'] if k.startswith('qa:')} & set(b['keys']))

    def test_mmbench_rotation_and_original_image_id(self):
        row={'id':'mmbench_000000','image':str(self.root/'dev_241.png'),'question':'one'}
        Image.open(self.img).save(row['image'])
        ident=d.identity(row,'mmbench')
        self.assertIn('mmbench_rotation:241',ident['keys'])
        self.assertIn('mmbench_rotation:241',d.identity({'index':1000241,'question':'rotated'},'mmbench')['keys'])

    def test_mmbench_qa_hit_removes_whole_rotation_group(self):
        rows=[{'index':1,'question':'Calibration?','answer':'One'},
              {'index':1000001,'question':'rotation text','answer':'other'},
              {'index':2,'question':'unseen','answer':'other'}]
        kept,receipt=self.guard().filter(rows,'mmbench')
        self.assertEqual([r['index'] for r in kept],[2])
        self.assertEqual(receipt['retained_original_question_groups'],1)
        self.assertIn('mmbench_rotation_closure:1',receipt['excluded'][1]['matches'])

    def test_doc_question_id(self):
        self.assertIn('id:okvqa:123',d.identity({'doc':{'question_id':123,'question':'Q'}},'okvqa')['keys'])

    def test_coco_original_image_id_survives_reencoding(self):
        p=self.root/'COCO_val2014_000000000123.jpg';Image.open(self.img).save(p)
        a=d.identity({'question':'first','image':str(p)},'okvqa')
        b=d.identity({'question':'different','image_id':123},'okvqa')
        self.assertIn('image_id:okvqa:123',set(a['keys']) & set(b['keys']))

    def test_missing_image_fails(self):
        with self.assertRaises(RuntimeError): d.identity({'id':3,'question':'q','image':'missing.jpg'},'mmmu',[self.root])

    def test_corrupt_bytes_fail(self):
        with self.assertRaises(Exception): d.identity({'question':'q','image':{'bytes':b'not image'}},'mmmu')

    def test_no_identity_fails(self):
        with self.assertRaises(RuntimeError): d.identity({'answer':'A'},'mmbench')

    def test_namespace_required(self):
        with self.assertRaises(RuntimeError): d.identity({'question':'Q'},'unknown_dataset')

    def test_namespaced_id_not_colliding(self):
        a=d.identity({'id':12,'question':'one'},'mmmu')
        b=d.identity({'question_id':12,'question':'two'},'okvqa')
        self.assertFalse(set(a['keys'])&set(b['keys']))

    def test_full_pool_not_first_128(self):
        self.cal.write_text(json.dumps([{'question':str(i),'answer':'yes'} for i in range(256)]))
        self.assertEqual(len(d.build_manifest(self.plan)['calibration_records']),256)

    def test_changed_checkpoint_fails(self):
        (self.ckpt/'model.safetensors').write_bytes(b'different')
        with self.assertRaises(RuntimeError): self.guard()

    def test_added_weight_fails(self):
        (self.ckpt/'extra.safetensors').write_bytes(b'extra')
        with self.assertRaises(RuntimeError): self.guard()

    def test_unknown_checkpoint_fails(self):
        with self.assertRaises(RuntimeError): d.Guard(self.man,[self.root/'another'])

    def test_manifest_tamper_fails(self):
        m=json.loads(self.man.read_text());m['calibration_records']=[];self.man.write_text(json.dumps(m))
        with self.assertRaises(RuntimeError): self.guard()

    def test_missing_manifest_fails(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(RuntimeError): d.Guard.environment([self.ckpt])

    def test_empty_denominator_fails(self):
        with self.assertRaises(RuntimeError): self.guard().filter([{'question':'Calibration?','answer':'One'}],'mmbench')

    def test_assert_mode_no_silent_resplit(self):
        with self.assertRaises(RuntimeError):
            self.guard().filter([{'question':'Calibration?','answer':'One'},{'question':'new','answer':'yes'}],'mmbench',mode='assert')

    def test_order_and_report(self):
        report=self.root/'report.json'
        rows=[{'id':5,'question':'fifth','answer':'One'},{'id':3,'question':'Calibration?','answer':'One'},{'id':1,'question':'first','answer':'One'}]
        selected,r=self.guard().filter(rows,'mmmu',report=report)
        self.assertEqual([x['id'] for x in selected],[5,1])
        self.assertEqual(r['retained_indices'],[0,2]);self.assertEqual(r['remaining_exact_overlap'],0)
        self.assertTrue(report.is_file())
        with self.assertRaises(FileExistsError): self.guard().filter(rows,'mmmu',report=report)

    def test_no_original_mutation(self):
        rows=[{'question':'new','answer':'must stay scorer-only'}];original=copy.deepcopy(rows)
        self.guard().filter(rows,'mmmu')
        self.assertEqual(rows,original)

    def test_union_across_sources(self):
        second=self.root/'second.json';second.write_text(json.dumps([{'question':'second calibration','answer':'yes'}]))
        self.plan['calibration'].append({'source':'okvqa','path':str(second)})
        m=self.root/'union.json';d.write_new(m,d.build_manifest(self.plan))
        _,r=d.Guard(m,[self.ckpt]).filter([{'question':'second calibration','answer':'yes'},{'question':'new','answer':'yes'}],'mmmu')
        self.assertEqual(r['excluded_count'],1)

    def output_fixture(self):
        folder=self.root/'output';folder.mkdir()
        rows=[{'index':9,'question':'unseen 9','answer':'A'},{'index':2,'question':'unseen 2','answer':'B'}]
        self.guard().filter(rows,'mmbench',report=folder/'isolation_mmbench_en_dev_local_test_docs.json')
        d.write_new(folder/'isolation_run.json',{'version':d.VERSION,'formal_unlimited':True,'manifest_sha256':self.guard().sha})
        return folder,[{'doc_id':i,'doc':row,'filtered_resps':['A']} for i,row in enumerate(rows)]

    def test_complete_output_verified(self):
        folder,samples=self.output_fixture()
        report=d.verify_output_isolation(folder,'mmbench_en_dev_local',samples,2)
        self.assertEqual(report['retained_count'],2)

    def test_wrong_sample_order_rejected(self):
        folder,samples=self.output_fixture()
        with self.assertRaises(RuntimeError):d.verify_output_isolation(folder,'mmbench_en_dev_local',samples[::-1],2)

    def test_wrong_denominator_rejected(self):
        folder,samples=self.output_fixture()
        with self.assertRaises(RuntimeError):d.verify_output_isolation(folder,'mmbench_en_dev_local',samples,3)

    def test_missing_sample_rejected(self):
        folder,samples=self.output_fixture()
        with self.assertRaises(RuntimeError):d.verify_output_isolation(folder,'mmbench_en_dev_local',samples[:1],2)

    def test_old_output_without_receipt_rejected(self):
        with self.assertRaises(FileNotFoundError):d.verify_output_isolation(self.root,'mmbench_en_dev_local',[],2)

    def test_smoke_is_never_formal_completion(self):
        folder,samples=self.output_fixture()
        run=json.loads((folder/'isolation_run.json').read_text())
        run.update(formal_unlimited=False,requested_limit='1')
        (folder/'isolation_run.json').write_text(json.dumps(run))
        with self.assertRaises(RuntimeError):d.verify_output_isolation(folder,'mmbench_en_dev_local',samples[:1],2)
        proof=d.verify_output_isolation(folder,'mmbench_en_dev_local',samples[:1],2,allow_smoke=True)
        self.assertFalse(proof['formal_unlimited']);self.assertEqual(proof['retained_count'],1)

    def test_only_smoke_receipt_emitted_for_limit(self):
        folder,samples=self.output_fixture()
        run=json.loads((folder/'isolation_run.json').read_text());run.update(formal_unlimited=False,requested_limit='1')
        (folder/'isolation_run.json').write_text(json.dumps(run))
        (folder/'run_samples_mmbench_en_dev_local.jsonl').write_text(json.dumps(samples[0])+'\n')
        (folder/'run_results.json').write_text('{}')
        d.finalize_lmms(folder)
        self.assertTrue((folder/'isolation_smoke_complete.json').exists())
        self.assertFalse((folder/'isolation_complete.json').exists())

    def test_lmms_adapter_filters_before_request_construction(self):
        import types,sys
        class Dataset(list):
            def select(self,indices):return Dataset(self[i] for i in indices)
        class Task:
            def test_docs(self):return self.dataset['test']
            def validation_docs(self):return None
            def doc_to_visual(self,row):return []
        module=types.ModuleType('lmms_eval.api.task');module.ConfigurableTask=Task
        def fake_run(*args,**kwargs):
            task=Task();task.config=types.SimpleNamespace(task='mmbench_test',test_split='test')
            task.dataset={'test':Dataset([{'index':1,'question':'Calibration?','answer':'One'},{'index':2,'question':'new','answer':'yes'}])}
            self.assertEqual([r['index'] for r in task.test_docs()],[2])
            self.assertEqual([r['index'] for r in task.dataset['test']],[2])
            self.assertEqual(len(task.test_docs()),1)
        with patch.dict(os.environ,{d.ENV:str(self.man)}),patch.dict(sys.modules,{'lmms_eval.api.task':module}),patch.object(d.runpy,'run_module',side_effect=fake_run),patch.object(d,'finalize_lmms'):
            d.lmms_main(['--model','fixture','--model_args','pretrained='+str(self.ckpt),'--output_path',str(self.root/'lmms')])


if __name__=='__main__': unittest.main(verbosity=2)
