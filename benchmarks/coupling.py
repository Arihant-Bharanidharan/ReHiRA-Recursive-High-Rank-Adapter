"""CPU diagnostic, independent from timed GPU trials. No pretrained weights."""
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from baselines import create,integrated
from rehira import DATA,save

def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    data = torch.tensor(list((DATA/'input.txt').read_bytes()[:2048]))
    def batch(i):
        return data[i:i+257].unfold(0,65,64)
    def loss(z,y):
        return F.cross_entropy(z.flatten(0,1),y[:,1:].reshape(-1))
    def cos(a,b):
        return F.cosine_similarity(a.reshape(-1),b.reshape(-1),dim=0).item()
    groups,_ = create(144,64,2,'direct','cpu')
    a,b = groups[0].body[0].out.weight,groups[1].body[0].out.weight
    sample = batch(0)
    x = sample[:,:-1]
    joint = loss(integrated(groups,x),sample)
    ga,gb = torch.autograd.grad(joint,[a,b],create_graph=True)
    direction = gb.detach()/gb.detach().norm()
    cross,self_h = torch.autograd.grad((gb*direction).sum(),[a,b])
    local = torch.autograd.grad(loss(groups[0](x),sample),a)[0]
    # Synthetic boundary derivative from a ridge predictor fitted on a disjoint batch.
    # CPU math SDPA allows higher derivatives. Cached inputs come from the initial IO.
    def boundary(sample):
        x = sample[:,:-1]
        h = groups[0].embed(x).detach()
        pieces = [torch.stack([m(h) for m in g.body]).mean(0) for g in groups]
        u = pieces[0]
        z = groups[0].read((u+pieces[1])/2)
        grad = torch.autograd.grad(loss(z,sample),u)[0]
        features = torch.cat([u.detach(),h,F.one_hot(sample[:,1:],256).float()],-1)
        return features.flatten(0,1),grad.flatten(0,1)
    f,y = boundary(batch(512))
    q,target = boundary(sample)
    pred = q@f.T@torch.linalg.solve(f@f.T+torch.eye(len(f)),y)
    results = dict(cross_hvp=cross.norm().item(),self_hvp=self_h.norm().item(),
        ratio=(cross.norm()/self_h.norm()).item(),local_cos=cos(local,ga),
        relative_local=((local-ga).norm()/ga.norm()).item(),
        relative_local_scaled=((local/2-ga).norm()/ga.norm()).item(),
        synthetic_cos=cos(pred,target),synthetic_error=((pred-target).norm()/target.norm()).item())
    save('coupling.json',results)
    print(results,flush=True)
    counts = []
    for d in (144,320,448,720):
        for method,n in [('dense',1),('rehira',2)]+([('rehira',4),('direct',2),('direct',4),
                ('lora',1),('hira',1),('recursive',1),('relora',1)]):
            g,_ = create(d,64,n,method,'cpu')
            with FlopCounterMode(display=False) as mode:
                loss(g[0](x),sample).backward()
            train = mode.get_total_flops()
            with torch.no_grad(),FlopCounterMode(display=False) as mode:
                integrated(g,x.repeat(4,1))
            counts.append(dict(width=d,method=method,x=n,step=train,validation=mode.get_total_flops()))
            del g
    save('operator_counts.json',counts)
if __name__=='__main__':
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        main()
