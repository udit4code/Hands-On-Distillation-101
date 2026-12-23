import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from miniblackpearl.core import (Config, assert_isolated, average_states, distillation_loss,
    grouped_folds, join_teacher_cache, load_cache, make_config, metrics, orient,
    pack_tokens, save_cache, swap_row, tta_probs, unswap_scores)


def rows(n=120):
    return [dict(id=str(i), prompt=f'prompt {i//2}', a='answer A', b='answer B',
                 label=(i//2)%3, group=str(i//2)) for i in range(n)]


class CoreTests(unittest.TestCase):
    def test_five_term_loss_and_gradients(self):
        s = torch.tensor([[1., 2., 3.], [2., -1., 0.]], requires_grad=True)
        t = torch.randn(2, 2, 3, requires_grad=True); y = torch.tensor([0, 2]); T = 2.
        loss, parts = distillation_loss(s, y, t)
        ref = [F.cross_entropy(s, y)]
        for i in range(2):
            q = (t[:, i].detach()/T).softmax(-1)
            ref += [F.kl_div((s/T).log_softmax(-1), q, reduction='batchmean'),
                    (1-F.cosine_similarity((s/T).softmax(-1), q, dim=-1)).mean()]
        torch.testing.assert_close(loss, torch.stack(ref).mean())
        loss.backward()
        self.assertIsNotNone(s.grad); self.assertIsNone(t.grad)
        self.assertTrue(all(not x.requires_grad for x in parts.values()))

    def test_modes_weights_and_invalid_inputs(self):
        s = torch.randn(4, 3); t = torch.randn(4, 2, 3); y = torch.tensor([0, 1, 2, 0])
        ce = F.cross_entropy(s, y)
        torch.testing.assert_close(distillation_loss(s, y, mode='supervised')[0], ce)
        for mode, count in [('single', 1), ('multi', 2), ('no-cosine', 2)]:
            z, parts = distillation_loss(s, y, t[:, :count], mode=mode)
            torch.testing.assert_close(z, torch.stack(list(parts.values())).mean())
            if mode == 'no-cosine': self.assertNotIn('cos1', parts)
        torch.testing.assert_close(distillation_loss(s,y,t,weights=(2,0,0,0,0))[0],ce)
        for kwargs in [dict(temperature=0), dict(weights=(0,)*5), dict(weights=(-1,)*5)]:
            with self.assertRaises(ValueError): distillation_loss(s,y,t,**kwargs)
        with self.assertRaises(ValueError): distillation_loss(s,y,t[:,0])

    def test_swap_and_tta(self):
        for r in rows(3):
            self.assertEqual(swap_row(swap_row(r)), r)
        x = torch.randn(2, 4, 3)
        torch.testing.assert_close(unswap_scores(unswap_scores(x)),x)
        p = torch.tensor([[.8,.1,.1]]); q = torch.tensor([[.2,.6,.2]])
        torch.testing.assert_close(tta_probs(p.log(),q.log()),torch.tensor([[.7,.15,.15]]))

    def test_nested_group_isolation(self):
        all_rows = rows()
        tr, te = grouped_folds(all_rows,5)[0]
        pool = [all_rows[i] for i in tr]; holdout = [all_rows[i] for i in te]
        for tr,va in grouped_folds(pool,2):
            train = [pool[i] for i in tr]; val = [pool[i] for i in va]
            assert_isolated(train,holdout); assert_isolated(train,val)
            coverage=[]
            for a,b in grouped_folds(train,2):
                inner_train=[train[i] for i in a]; pred=[train[i] for i in b]
                assert_isolated(inner_train,pred); assert_isolated(pred,val)
                coverage.extend(r['id'] for r in pred)
            self.assertEqual(sorted(coverage),sorted(r['id'] for r in train))
        with self.assertRaises(ValueError): assert_isolated(pool,pool)

    def test_cache_alignment_staleness_and_orientation(self):
        r = orient(rows(4),True); z=np.arange(len(r)*3).reshape(-1,3).astype(np.float32)
        meta=dict(fold_id=0,model_revision='immutable',train_fingerprint='abc')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cache.npz'; save_cache(p,r,z,meta)
            cache=load_cache(p,list(reversed(r)),meta)
            aligned=join_teacher_cache([v['key'] for v in reversed(r)],cache)
            np.testing.assert_array_equal(aligned[:,0],z[::-1])
            with self.assertRaises(ValueError): load_cache(p,r,dict(meta,fold_id=1))
            changed=[dict(v) for v in r]; changed[0]['orientation']='swap'
            with self.assertRaises(ValueError): load_cache(p,changed,meta)
            with self.assertRaises(ValueError): join_teacher_cache([r[0]['key']],cache)
            z[0,0]=np.nan
            with self.assertRaises(ValueError): save_cache(p,r,z,meta)

    def test_adapter_average_and_metrics(self):
        a={'score':torch.tensor([1.,3.])}; b={'score':torch.tensor([3.,5.])}
        torch.testing.assert_close(average_states([a,b])['score'],torch.tensor([2.,4.]))
        with self.assertRaises(ValueError): average_states([a,{'score':torch.ones(3)}])
        m=metrics([0,1],[[.8,.1,.1],[.1,.8,.1]])
        self.assertAlmostEqual(m['ece'],.2)
        self.assertEqual(len(m['confusion_matrix']),3)
        self.assertEqual(len(m['per_class_f1']),3)

    def test_profiles_and_token_budget(self):
        configs=[make_config(experiment=f'E{i}') for i in range(1,7)]
        self.assertEqual(len({(c.rows,c.folds,c.max_len,c.seed) for c in configs}),1)
        self.assertEqual(len(configs[2].active_teachers),1)
        self.assertEqual(Config().batch*Config().accum,16)
        self.assertEqual(make_config('dev').student,'Qwen/Qwen2.5-0.5B')
        class Tok:
            bos_token_id=1; eos_token_id=2
            def encode(self,text,add_special_tokens=False): return [ord(c)+10 for c in text]
        packed=pack_tokens(dict(prompt='p'*200,a='x'*300,b='y'*300),Tok(),100)
        self.assertLessEqual(len(packed),100)
        self.assertEqual((packed[0],packed[-1]),(1,2))
        for c in 'pxy': self.assertIn(ord(c)+10,packed)
        with self.assertRaises(ValueError): pack_tokens(rows(1)[0],Tok(),5)
