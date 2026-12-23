"""Independent execution and optimizer-state integrity tests."""
from train import *
import unittest
class Check(unittest.TestCase):
    def test_branches(self):
        b=torch.randint(0,256,(B,T+1),device='cuda')
        bank=init(4,64,'attn')
        z=net(bank,b[:,:-1],64)
        for i in range(4):torch.testing.assert_close(z[i],net(bank[i],b[:,:-1],64),atol=2e-5,rtol=1e-4)
        for fan in (2,4):
            torch.testing.assert_close(reduce_logits(z,fan),z.mean(0),atol=1e-5,rtol=1e-5)
        c=b.clone();c[:,-2]=55
        torch.testing.assert_close(net(bank[0],b[:,:-1],64)[:,:-2],net(bank[0],c[:,:-1],64)[:,:-2],atol=1e-5,rtol=1e-5)
    def test_graph_and_state(self):
        b=torch.randint(0,256,(B,T+1),device='cuda')
        initial=init(2,64,'attn')
        bank=initial.clone()
        states=[torch.zeros_like(bank),torch.zeros_like(bank),torch.zeros(2,device='cuda')]
        worker=Worker(bank[0].clone(),64,'attn')
        worker.prepare(b)
        with torch.no_grad():
            worker.swap(0,bank,states,True)
            worker.train(b)
            worker.swap(0,bank,states,False)
        self.assertTrue(torch.equal(bank[1],initial[1]))
        self.assertFalse(torch.equal(bank[0],initial[0]))
        self.assertEqual(states[2].tolist(),[1.,0.])
        with torch.no_grad():
            worker.swap(0,bank,states,True)
            self.assertEqual(worker.state['step'].item(),1.)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):unittest.main(verbosity=2)
