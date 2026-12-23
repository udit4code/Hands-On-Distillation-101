import copy
import tempfile
import unittest
from pathlib import Path

import torch
from peft import PeftModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (AutoModelForSequenceClassification, LlamaConfig, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen3Config, get_constant_schedule)

from miniblackpearl.pipeline import (attach_adapter, checkpoint_info, configure_tokenizer,
                                   latest_checkpoint, restore_training, save_checkpoint, seed_all)


def tiny_config(cls=Qwen3Config):
    return cls(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
               num_attention_heads=2, num_key_value_heads=1, head_dim=8,
               num_labels=3, pad_token_id=0, eos_token_id=2, use_cache=False)


def tokenizer():
    t=Tokenizer(WordLevel({'[PAD]':0,'[UNK]':1,'[EOS]':2,'hello':3},unk_token='[UNK]'))
    return PreTrainedTokenizerFast(tokenizer_object=t,pad_token='[PAD]',unk_token='[UNK]',eos_token='[EOS]')


class ModelTests(unittest.TestCase):
    def test_architectures_pooling_and_head_gradients(self):
        for cls in (Qwen3Config,Qwen2Config,LlamaConfig):
            with self.subTest(architecture=cls.__name__):
                seed_all(42)
                model=attach_adapter(AutoModelForSequenceClassification.from_config(tiny_config(cls)),4)
                model.eval()
                single=model(input_ids=torch.tensor([[3,4,2]]),attention_mask=torch.ones(1,3,dtype=torch.long)).logits
                padded=model(input_ids=torch.tensor([[3,4,2,0,0]]),attention_mask=torch.tensor([[1,1,1,0,0]])).logits
                torch.testing.assert_close(single,padded,atol=1e-6,rtol=1e-5)
                self.assertEqual(single.shape,(1,3))
                model.train(); single.sum().backward()
                self.assertTrue(any('score' in n and p.grad is not None for n,p in model.named_parameters()))

    def test_padding_token_is_distinct(self):
        t=tokenizer();t.pad_token=t.eos_token
        configure_tokenizer(t)
        self.assertNotEqual(t.pad_token_id,t.eos_token_id)
        self.assertEqual(t.padding_side,'right')

    def test_checkpoint_head_and_optimizer_restore(self):
        import random
        import numpy as np
        seed_all(42)
        base=AutoModelForSequenceClassification.from_config(tiny_config())
        base_state=copy.deepcopy(base.state_dict())
        model=attach_adapter(base,4,False)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        scheduler=get_constant_schedule(opt)
        batch=dict(input_ids=torch.tensor([[3,4,2]]),attention_mask=torch.ones(1,3,dtype=torch.long))
        model(**batch).logits.sum().backward();opt.step();scheduler.step();opt.zero_grad()
        model.eval();expected=model(**batch).logits.detach()
        state=dict(step=1,epoch=0,batch=1,examples=1,seconds=1.,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=None)
        with tempfile.TemporaryDirectory() as d:
            p=save_checkpoint(d,model,tokenizer(),state,'test-identity')
            self.assertEqual(latest_checkpoint(d,'test-identity'),p)
            with self.assertRaises(ValueError):latest_checkpoint(d,'wrong')
            restored_base=AutoModelForSequenceClassification.from_config(tiny_config())
            restored_base.load_state_dict(base_state)
            restored=PeftModel.from_pretrained(restored_base,p,is_trainable=True)
            restored.eval();torch.testing.assert_close(restored(**batch).logits,expected)
            new_opt=torch.optim.AdamW([p for p in restored.parameters() if p.requires_grad],lr=.01)
            new_scheduler=get_constant_schedule(new_opt)
            recovered=restore_training(p,new_opt,new_scheduler)
            self.assertEqual(recovered['step'],1);self.assertTrue(new_opt.state)
            for a,b in zip(opt.state.values(),new_opt.state.values()):
                torch.testing.assert_close(a['exp_avg'],b['exp_avg'])
            # Identical next update establishes optimizer/scheduler/RNG recovery.
            model.eval();restored.eval()
            for m,o,s in [(model,opt,scheduler),(restored,new_opt,new_scheduler)]:
                m(**batch).logits.sum().backward();o.step();s.step();o.zero_grad()
            torch.testing.assert_close(model(**batch).logits,restored(**batch).logits)
            (p/'adapter_model.safetensors').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):checkpoint_info(p)
