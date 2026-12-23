import unittest
import torch
from fragmentation import split,join,balanced
from reconstruction import encode,decode,counts
from reconciliation import align
from baselines import create,reconcile,integrated

class Controls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(2)

    def test_balance(self):
        for n in range(1,65):
            for x in range(1,n+1):
                p = balanced(n,x)
                self.assertEqual(sum(p),n)
                self.assertLessEqual(max(p)-min(p),1)
                self.assertTrue(min(p)>0)
        with self.assertRaises(ValueError):
            balanced(12,16)

    def test_structures(self):
        w = {'h.0.attn.c_attn.weight':torch.randn(64,2304),
             'h.0.attn.c_attn.bias':torch.randn(2304),
             'h.0.attn.c_proj.weight':torch.randn(768,64),
             'h.0.mlp.c_fc.weight':torch.randn(64,3072),
             'h.0.mlp.c_proj.weight':torch.randn(3072,64),
             'wte.weight':torch.randn(64,64)}
        for mode,x in [('depth',8),('width',8),('tensor',32),('hybrid',32)]:
            groups,shared = split(w,mode,x)
            z = join(groups,shared,mode)
            self.assertTrue(all(torch.equal(z[k],a) for k,a in w.items()))

    def test_payload(self):
        w = torch.randn(128,64)
        for mode in ('recursive','add','hybrid'):
            payload,errors = encode(w,4,mode,3,2)
            z = decode(payload)
            self.assertAlmostEqual((w-z).square().sum().item(),errors[-1].item(),places=5)
            self.assertLessEqual(errors[1].item(),errors[0].item()+1e-5)
            n,b = counts(payload)
            self.assertEqual(b,w.numel()+4*(n-w.numel()))
            if mode=='recursive':
                self.assertTrue((z[payload[0].flatten(0,1)==0]==0).all())

    def test_calibration(self):
        w = torch.randn(32,64)
        f = torch.randn(24,32)
        z,_ = align(w*(torch.rand(64)+0.4),f,f@w)
        torch.testing.assert_close(w,z)

    def test_skip_and_merge(self):
        gs,_ = create(32,8,2,'rehira','cpu')
        opts = [torch.optim.SGD(g.parameters(),lr=0.01) for g in gs]
        x = torch.randint(0,256,(2,8))
        calls = []
        hooks = [b.register_forward_hook(lambda *args:calls.append(1)) for g in gs for b in g.body]
        gs[0](x).sum().backward()
        self.assertEqual(len(calls),2)
        self.assertTrue(all(p.grad is None for p in gs[1].parameters()))
        for hook in hooks:
            hook.remove()
        with torch.no_grad():
            for g in gs:
                g.body[0].out.left.normal_()
        a = integrated(gs,x)
        reconcile(gs,'rehira',opts)
        torch.testing.assert_close(integrated(gs,x),a)

if __name__=='__main__':
    unittest.main()
