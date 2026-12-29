import tempfile
import unittest
from pathlib import Path
import torch
import torch.nn as nn
import core
import inference

class SnapshotTest(unittest.TestCase):
    def test_roundtrip_exact_logits_and_reproducibility(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        trunk=core.Trunk().eval();slots=[0,2];experts=[core.expert(s).eval() for s in slots];router=nn.Linear(core.D,2).eval()
        for e in experts: nn.init.normal_(e[-1].weight,std=.01)
        x=torch.tensor([[12,15,20,7]])
        expected=core.logits(trunk,x,experts,router)
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);path=run/'merged.safetensors';meta=inference.export_merged(path,trunk,slots,experts,router)
            self.assertEqual(meta['expert_slots'],slots);self.assertGreater(meta['parameters'],3_000_000)
            t,e,r,s=inference.load_merged(path);self.assertEqual(s,slots)
            torch.testing.assert_close(core.logits(t,x,e,r),expected,rtol=0,atol=0)
            a=inference.generate(run,'merged','Hallo',8,.8,40,42);b=inference.generate(run,'merged','Hallo',8,.8,40,42)
            self.assertEqual(a['continuation'],b['continuation']);self.assertEqual(a['generated_bytes'],8)
            self.assertEqual(inference.generate(run,'merged','Hallo',4,0,0,0)['generated_bytes'],4)
            with self.assertRaises(ValueError):inference.generate(run,'merged','Hallo',257)
            with self.assertRaises(ValueError):inference.generate(run,'trunk','Hallo',4)


def test_sampling_filters_and_penalties_have_real_effect():
    def choose(values, history=(), out=(), **kw):
        opts = dict(temperature=0, top_k=0, top_p=1.0, min_p=0.0,
                    repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0,
                    rng=torch.Generator().manual_seed(7))
        opts.update(kw)
        return inference._sample_token(torch.tensor(values,dtype=torch.float32), history, out, **opts)
    assert choose([2,1.9,0], history=[0]) == 0
    assert choose([2,1.9,0], history=[0], repetition_penalty=1.2) == 1
    assert choose([2,1.9,0], out=[0,0], frequency_penalty=.2) == 1
    assert choose([2,1.9,0], out=[0], presence_penalty=.2) == 1
    assert choose([2,1.9,0], temperature=1, top_p=.01) == 0
    assert choose([2,1.9,0], temperature=1, min_p=1) == 0
    assert choose([2,1.9,0], temperature=1, top_k=1) == 0
