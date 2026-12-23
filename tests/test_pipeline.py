import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from miniblackpearl.core import (CLASSES, Config, assert_isolated, file_digest, fingerprint,
                                metrics, write_json)
from miniblackpearl.pipeline import Pipeline, latest_checkpoint


class FakePipeline(Pipeline):
    """No model downloads: exercise real split/cache/phase/averaging plumbing."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.training=[];self.predictions=[]

    def fit(self,name,rows,dest,teacher=False,targets=None,initial=None):
        dest=Path(dest);identity=fingerprint(dict(rows=rows,model=name,teacher=teacher))
        previous=latest_checkpoint(dest,identity)
        if previous:return previous
        if targets is not None:
            assert targets.shape==(len(rows),len(self.cfg.active_teachers),3)
        assert_isolated(rows,self.holdout)
        self.training.append((teacher,rows,dest))
        p=dest/'step-00000001';p.mkdir(parents=True)
        save_file({'score.weight':torch.ones(3,2),'lora_A.weight':torch.ones(2,2)},str(p/'adapter_model.safetensors'))
        write_json(p/'adapter_config.json',{'base_model_name_or_path':name,'r':4,'modules_to_save':['score']})
        write_json(p/'rows.json',rows)
        write_json(p/'complete.json',dict(identity=identity,files={f.name:file_digest(f) for f in p.iterdir()}))
        write_json(dest/'latest.json',{'path':p.name});write_json(dest/'DONE.json',{'identity':identity})
        return p

    def infer(self,name,adapter,rows,teacher=False,quant=None):
        if teacher:
            assert_isolated(json.loads((adapter/'rows.json').read_text()),rows)
        self.predictions.append(rows)
        return torch.tensor([[1.,2.,3.]]*len(rows))

    def evaluate(self,name,adapter,rows,path,teacher=False,quant=None):
        result={'single':metrics([r['label'] for r in rows],np.ones((len(rows),3))/3)}
        write_json(path,result);return result


class PipelineTests(unittest.TestCase):
    def test_end_to_end_oof_resume_and_stale_cache(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d);(work/'data').mkdir()
            data=[]
            for i in range(120):
                data.append(dict(id=str(i),prompt=json.dumps([f'prompt {i//2}']),response_a='A',response_b='B',
                                 **{c:int(j==(i//2)%3) for j,c in enumerate(CLASSES)}))
            pd.DataFrame(data).to_csv(work/'data/train.csv',index=False)
            cfg=replace(Config(),run_id='integration',rows=120)
            p=FakePipeline(cfg,work)
            with patch('huggingface_hub.model_info',return_value=SimpleNamespace(sha='immutable-revision')):
                p.prepare()
            split=p.manifest['split_fingerprint']
            p.run('all')
            # 2 teachers * (2 inner + 1 full) * 2 folds, then 2 students.
            self.assertEqual(len(p.training),14)
            self.assertEqual(len(p.predictions),8)
            self.assertTrue((p.out/'results_averaged_student.json').exists())
            # Reopening the notebook for evaluation should require no training or Hub calls.
            reopened = FakePipeline(cfg, work)
            with patch('huggingface_hub.model_info', side_effect=AssertionError('unexpected lookup')):
                report = reopened.final_phase()
            self.assertEqual(len(report['fold_validation']), cfg.folds)
            self.assertEqual(reopened.training, [])
            p.run('all')
            self.assertEqual(len(p.training),14)
            self.assertEqual(len(p.predictions),8)
            # Every ablation uses identical row selection and grouped assignments.
            q=FakePipeline(replace(cfg,run_id='supervised',mode='supervised'),work)
            with patch('huggingface_hub.model_info',return_value=SimpleNamespace(sha='immutable-revision')):
                q.prepare()
            self.assertEqual(q.manifest['split_fingerprint'],split)
            q.run('student');self.assertEqual(len(q.training),2)
            cache=p.out/'fold0/teacher1/oof0.npz'
            with np.load(cache,allow_pickle=False) as z:
                payload={k:z[k] for k in z.files}
            meta=json.loads(str(payload['metadata']));meta['model_revision']='stale'
            payload['metadata']=np.array(json.dumps(meta));np.savez_compressed(cache,**payload)
            with self.assertRaises(ValueError):p.run('student')
            # Dataset changes invalidate the run before any GPU work.
            with (work/'data/train.csv').open('a') as f:f.write('\n')
            with self.assertRaises(ValueError):p.prepare()
