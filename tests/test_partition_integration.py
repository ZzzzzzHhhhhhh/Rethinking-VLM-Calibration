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
import disjoint_eval as d
import partition_core as p


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.rows=[{'index':i,'question':f'unique question {i}','answer':str(i)} for i in range(700)]
        self.part=p.split([d.identity(r,'mmbench') for r in self.rows],'mmbench')
        self.pfile=self.root/'partitions.json'
        d.write_new(self.pfile,p.seal({'version':p.VERSION,'sources':{'mmbench':self.part}}))
        self.ckpt=self.root/'checkpoint';self.ckpt.mkdir()
        (self.ckpt/'config.json').write_text('{}')
        (self.ckpt/'weights.safetensors').write_bytes(b'synthetic CPU fixture')

    def make(self,seed=42,indices=None):
        draw=p.sample(self.part,seed)
        cal=self.root/f'calibration_{seed}.json'
        d.write_new(cal,[self.rows[i] for i in (draw['indices'] if indices is None else indices)])
        man=d.build_manifest({'comparison_group':'synthetic','provenance':'actual_selected_rows_or_full_candidate_superset',
            'calibration':[{'source':'mmbench','path':str(cal)}],
            'partition_manifests':[str(self.pfile)],'checkpoints':[str(self.ckpt)]})
        f=self.root/f'exclusion_{seed}.json';d.write_new(f,man)
        return d.Guard(f,[self.ckpt])

    def test_entire_pool_excluded_not_only_selected_128(self):
        kept,report=self.make().filter(self.rows,'mmbench')
        self.assertEqual(len(kept),560)
        self.assertEqual(report['fixed_partition']['pool_group_count'],140)
        self.assertEqual([r['index'] for r in kept],self.part['eval_indices'])

    def test_same_evaluation_for_multiple_sampling_seeds(self):
        a,_=self.make(42).filter(self.rows,'mmbench')
        b,_=self.make(43).filter(self.rows,'mmbench')
        self.assertEqual(a,b)

    def test_old_partial_evaluation_refused(self):
        with self.assertRaisesRegex(RuntimeError,'missing fixed holdout'):
            self.make().filter(self.rows[:540],'mmbench')

    def test_already_heldout_input_is_supported(self):
        rows=[self.rows[i] for i in self.part['eval_indices']]
        kept,_=self.make().filter(rows,'mmbench')
        self.assertEqual(kept,rows)

    def test_foreign_parent_refused(self):
        rows=self.rows+[{'index':99999,'question':'not in parent','answer':'no'}]
        with self.assertRaisesRegex(RuntimeError,'outside the declared parent'):
            self.make().filter(rows,'mmbench')

    def test_old_calibration_not_in_pool_refused(self):
        with self.assertRaisesRegex(RuntimeError,'not in the declared candidate pool'):
            self.make(indices=self.part['eval_indices'][:128])

    def test_env_requires_matching_manifest(self):
        guard=self.make()
        with patch.dict(os.environ,{'CALIBRATION_PARTITION_MANIFEST':str(self.pfile)}):
            d.Guard(guard.path,[self.ckpt])
        value=json.loads(Path(guard.path).read_text());value['dataset_partitions']={}
        value['manifest_sha256']=d.digest({k:v for k,v in value.items() if k!='manifest_sha256'})
        other=self.root/'legacy.json';d.write_new(other,value)
        with patch.dict(os.environ,{'CALIBRATION_PARTITION_MANIFEST':str(self.pfile)}):
            with self.assertRaisesRegex(RuntimeError,'differ from exclusion manifest'):
                d.Guard(other,[self.ckpt])


if __name__=='__main__':unittest.main()
