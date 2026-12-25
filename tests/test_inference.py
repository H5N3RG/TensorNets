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
