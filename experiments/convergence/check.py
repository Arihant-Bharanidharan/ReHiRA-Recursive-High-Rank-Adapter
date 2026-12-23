import unittest
from common import *
from serial import Model,regions
from recovery import quant,correction
from safetensors.torch import load_file

class Checks(unittest.TestCase):
    def test_partition_and_reference(self):
        ids=torch.randint(0,256,(2,16),device=D)
        torch.manual_seed(117)
        ref=Model(144,1,'dense')
        z=ref(ids)
        for x in C['X']:
            torch.manual_seed(117)
            m=Model(144,x,'direct')
            self.assertEqual(sum(sum(p.numel() for p in g.parameters()) for g in m.parts),
                             4*(8*144*144+4*144))
            self.assertTrue(torch.equal(z,m(ids)))
            m(ids,0).sum().backward()
            for p in m.parts[0][1:]: self.assertTrue(all(a.grad is None for a in p))
        x=ids.clone()
        x[:,-1]=42
        self.assertTrue(torch.equal(z[:,:-1],ref(x)[:,:-1]))

    def test_checkpoint(self):
        if not (R/'pilot.jsonl').exists(): self.skipTest('Run pilot first')
        for r in map(json.loads,(R/'pilot.jsonl').read_text().splitlines()):
            if 'checkpoint' not in r: continue
            path=R/'checkpoints'/(r['checkpoint']+'.safetensors')
            self.assertEqual(r['sha256'],digest(path))
            m=Model(r['d'],r['x'],r['mode'])
            m.load_state_dict(load_file(str(path)))
            _,v=batches(corpus(),r['seed'],32)
            with torch.no_grad(): self.assertAlmostEqual(ce(m(v[:,:-1]),v).item(),r['loss'],places=5)

    def test_quant(self):
        v=torch.randn(256,64,device=D)
        q,_=quant(v,4)
        self.assertLessEqual((v-q).abs().max(),v.abs().max()/14+1e-6)
        for mode in ('ridge','adaptive','add','res4','res8'):
            z,n,h,_=correction(v,mode)
            self.assertTrue((h[1:]<=h[:-1]+1e-7).all())
            self.assertTrue(n>v.numel())

    def test_compact(self):
        for x in (1,2):
            m=Model(144,x,'compact')
            self.assertEqual(sum(len(p[0]) for p in m.parts[0]),288)
            self.assertTrue(torch.isfinite(m(torch.arange(64,device=D)[None])).all())

if __name__=='__main__': unittest.main(verbosity=2)
