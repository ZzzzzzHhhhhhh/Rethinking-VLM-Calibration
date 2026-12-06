import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'vlm_calib/protocol'))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import copy, inspect, unittest
from types import SimpleNamespace
from unittest.mock import patch
import mathvista_scoring as s
import mathvista_lmms as lm
import full_eval_policy as policy


def doc(kind='integer', answer='12', **kwargs):
    return dict(pid='1',question='What is the value?',answer=answer,answer_type=kind,
                question_type='free_form',precision=2,choices=None,unit=None,**kwargs)


class FullTests(unittest.TestCase):
    def test_integer(self):
        for value in ('12','12.0','The answer is 12.','Final answer: 12','\\boxed{12}'):
            self.assertTrue(s.record(doc(),value)['true_false'],value)
    def test_negative_scientific_grouping(self):
        for answer,pred in (('-12','-12'),('1200','1,200'),('1200','1.2e3')):
            self.assertTrue(s.record(doc(answer=answer),pred)['true_false'])
    def test_float_precision(self):
        self.assertTrue(s.record(doc('float','1.23'),'1.234')['true_false'])
        self.assertFalse(s.record(doc('float','1.23'),'1.24')['true_false'])
    def test_list(self):
        self.assertTrue(s.record(doc('list','[1, 2]'),'[1, 2]')['true_false'])
        self.assertFalse(s.record(doc('list','[1, 2]'),'[2, 1]')['true_false'])
    def test_ambiguous_and_missing(self):
        for value in ('','I do not know','12 or 13','There were 12 then 14','nan','inf'):
            self.assertIsNone(s.record(doc(),value)['prediction'])
    def test_reference_independent(self):
        self.assertEqual(s.record(doc(answer='12'),'13')['prediction'],s.record(doc(answer='13'),'13')['prediction'])
        self.assertNotIn('answer',inspect.signature(s.extract_prediction).parameters)
    def test_no_reference_prompt(self):
        a=doc();b=copy.deepcopy(a);b['answer']='HIDDEN_REFERENCE_TOKEN'
        self.assertEqual(s.prompt(a),s.prompt(b))
        self.assertNotIn('HIDDEN_REFERENCE_TOKEN',s.prompt(b))
    def test_choices(self):
        d=doc();d.update(question_type='multi_choice',choices=['blue','red'],answer='red')
        for value in ('B','(B)','(B) red','red','Answer: B'):
            self.assertTrue(s.record(d,value)['true_false'],value)
        for value in ('C','','blue','because it looks nice'):
            self.assertFalse(s.record(d,value)['true_false'],value)
    def test_converted_reference_rejected(self):
        d=doc();d.update(question_type='multi_choice',choices=['blue','red'],answer='B')
        with self.assertRaises(ValueError):s.record(d,'B')
    def test_no_denominator_drop(self):
        a=s.record(doc(),'');b=s.record(doc(),'12');b['question_id']='2'
        result=lm.summary([a,b]);self.assertEqual(result['total'],2)
        self.assertEqual(result['correct'],1);self.assertEqual(result['parse_failures'],1)
    def test_duplicate_denominator_rejected(self):
        a=s.record(doc(),'12')
        with self.assertRaises(ValueError):lm.summary([a,a])
    def test_all_prompt_types(self):
        for kind in ('integer','float','list'):
            self.assertTrue(s.prompt(doc(kind)))
    def test_loader_redirects_old_task(self):
        class Task:
            def _prepare_metric_and_aggregation(self):self.refreshed=True
            def download(self,dataset_kwargs=None):self.seen=dataset_kwargs
        policy.install_task_loader(Task)
        t=Task();t.config=SimpleNamespace(task='mathvista_testmini_540_local',test_split='testmini',validation_split=None)
        with patch.object(policy,'parent_file',return_value='/verified/full.parquet'):
            t.download({'data_files':{'testmini':'old540.parquet'}})
        self.assertEqual(t.DATASET_PATH,'parquet');self.assertTrue(t.refreshed)
        self.assertEqual(t.seen['data_files']['testmini'],'/verified/full.parquet')
        self.assertIs(t.config.doc_to_text,s.prompt)
    def test_other_tasks_not_rewritten(self):
        class Task:
            def download(self,dataset_kwargs=None):self.seen=dataset_kwargs
        policy.install_task_loader(Task)
        t=Task();t.config=SimpleNamespace(task='okvqa')
        t.download({'original':True});self.assertEqual(t.seen,{'original':True})


if __name__=='__main__':unittest.main()
