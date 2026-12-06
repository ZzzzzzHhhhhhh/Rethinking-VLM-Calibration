import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'vlm_calib/protocol'))
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import copy
import json
from pathlib import Path
import tempfile
import unittest
import partition_core as p


def records(n=700,source='mmbench'):
    return [{'source':source,'ids':[str(i)],'keys':[f'id:{source}:{i}',f'rgb:{i}',f'qa:{i}',f'question:{i}']} for i in range(n)]


class PartitionTests(unittest.TestCase):
    def test_twenty_eighty_groups(self):
        q=p.split(records(),'mmbench')
        self.assertEqual((q['pool_group_count'],q['eval_group_count']),(140,560))
        self.assertFalse(set(q['pool_indices']) & set(q['eval_indices']))
        self.assertEqual(set(q['pool_indices'])|set(q['eval_indices']),set(range(700)))

    def test_same_seed_reproducible(self):
        q=p.split(records(),'mmbench')
        self.assertEqual(q,p.split(records(),'mmbench'))
        self.assertEqual(p.sample(q),p.sample(q))

    def test_sample_seed_does_not_change_split(self):
        q=p.split(records(1000),'mmbench');before=copy.deepcopy(q)
        self.assertNotEqual(p.sample(q,42)['indices'],p.sample(q,43)['indices'])
        self.assertEqual(q,before)

    def test_one_per_duplicate_component(self):
        rows=records();rows.append(copy.deepcopy(rows[0]))
        q=p.split(rows,'mmbench');draw=p.sample(q)
        self.assertEqual(len(draw['group_sha256']),len(set(draw['group_sha256'])))

    def test_transitive_duplicates_grouped(self):
        rows=records(5)
        rows[1]['keys'].append('rgb:0');rows[2]['keys'].append('qa:1')
        g=p.groups(rows)
        self.assertIn([0,1,2],[x['indices'] for x in g])

    def test_question_only_is_not_duplicate(self):
        rows=records(5);rows[1]['keys'].append('question:0')
        self.assertEqual(len(p.groups(rows)),5)

    def test_rotation_grouped(self):
        rows=records(5)
        for row in rows[:2]:row['keys'].append('mmbench_rotation:123')
        self.assertEqual(len(p.groups(rows)),4)

    def test_insufficient_never_borrows(self):
        q=p.split(records(600),'mmbench')
        with self.assertRaisesRegex(RuntimeError,'ask user'):p.sample(q)

    def test_other_source_not_implicitly_split(self):
        with self.assertRaisesRegex(RuntimeError,'not authorized'):p.split(records(),'mmmu')

    def test_permuting_input_keeps_group_membership(self):
        rows=records();a=p.split(rows,'mmbench');b=p.split(list(reversed(rows)),'mmbench')
        self.assertEqual(p.key_union(a,'pool'),p.key_union(b,'pool'))

    def test_holdout_cannot_be_calibration(self):
        q=p.split(records(),'mmbench')
        with self.assertRaises(RuntimeError):p.check_calibration(q['identities'][q['eval_indices'][0]],q)
        p.check_calibration(q['identities'][q['pool_indices'][0]],q)

    def test_question_or_qa_alone_insufficient(self):
        q=p.split(records(),'mmbench');idx=q['pool_indices'][0]
        with self.assertRaises(RuntimeError):p.check_calibration({'keys':[f'qa:{idx}']},q)

    def test_foreign_eval_rejected(self):
        q=p.split(records(),'mmbench')
        with self.assertRaises(RuntimeError):p.EvalPartition(q).check({'keys':['id:mmbench:foreign']})

    def test_manifest_hash_and_assignment(self):
        q=p.split(records(),'mmbench')
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'partitions.json';body={'version':p.VERSION,'sources':{'mmbench':q}}
            f.write_text(json.dumps(p.seal(body)));p.load(f)
            body['sources']['mmbench']['pool_indices'].pop()
            f.write_text(json.dumps(p.seal(body)))
            with self.assertRaises(RuntimeError):p.load(f)

    def test_bind_excludes_unused_pool(self):
        q=p.split(records(),'mmbench');draw=p.sample(q)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'p.json';f.write_text(json.dumps(p.seal({'version':p.VERSION,'sources':{'mmbench':q}})))
            actual=[q['identities'][i] for i in draw['indices']];inputs=[]
            parts=p.bind({'partition_manifests':[str(f)]},actual,inputs)
            self.assertEqual(len(actual),128+140)
            self.assertIn('mmbench',parts)
            self.assertEqual(len(inputs),1)


if __name__=='__main__':unittest.main()
