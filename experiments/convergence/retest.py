"""Correct the first-step scale and test recursive global support allocation."""
import screen, serial
from common import *

class TreeModel(serial.Model):
    @torch.no_grad()
    def sparsify(self,j,step,opt):
        if step%8 or j!=self.x-1: return 0
        # Combine adjacent fragments, prune each combined group to half its
        # matrix budget. At X=2 this has one level; X=4 also prunes parents.
        flips=0
        for layer in self.parts:
            for k in (0,2):
                leaves=[p[k].detach() for p in layer]
                def visit(vs):
                    if len(vs)==1:return vs[0]
                    mid=len(vs)//2
                    v=torch.cat([visit(vs[:mid]),visit(vs[mid:])])
                    return v*self.keep(v,v.numel()//2)
                dense=visit(leaves)
                for p,part in zip(layer,dense.chunk(self.x)):
                    mask=getattr(p,'mask'+str(k))
                    new=part!=0
                    flips=flips+(new&~mask).sum()
                    mask.copy_(new)
                    p[k].copy_(part)
                    for name in ('exp_avg','exp_avg_sq'): opt.state[p[k]][name].mul_(new)
        return flips

def main():
    verse=corpus('verse')
    code=corpus()
    original=screen.attach
    @torch.no_grad()
    def corrected(gs,mode):
        layers=original(gs,mode)
        for m in layers:
            # Kaiming uniform has RMS 1/sqrt(3*fan_in). Scale the frozen
            # modulation's right factor at initialization, preserving its direction.
            m.right.mul_(math.sqrt(3*m.in_features/m.r)/.1)
        return layers
    def run(s,m):
        screen.attach=corrected if m=='normalized' else original
        row=screen.run(verse,s,'pure' if m=='normalized' else m)
        row['mode']=m
        return row
    screen.run(verse,7,'dense',8)
    session('normalize',[(s,m) for s in C['explore'] for m in ('pure','direct','normalized','dense')],run)
    baseline=serial.Model
    def sparse(s,x,m):
        serial.Model=TreeModel if m=='tree_R' else baseline
        row=serial.run(code,s,320,x,'react' if m=='tree_R' else m,32)
        row['mode']=m
        return row
    session('tree_sparse',[(s,x,m) for s in C['explore'] for x,m in
        [(1,'dense'),(2,'react'),(2,'tree_R'),(4,'react'),(4,'tree_R')]],sparse)
    # Separate coverage audit, outside trial clocks. Same execution graphs as
    # the experiments, counting only the operators registered by PyTorch.
    from torch.utils.flop_counter import FlopCounterMode
    ops=[]
    for d,x,m in [(320,1,'dense'),(320,2,'direct'),(320,2,'static'),(320,2,'compact'),
                  (320,2,'rigl'),(320,2,'react'),(720,1,'dense'),(720,8,'direct')]:
        torch.manual_seed(17)
        model=baseline(d,x,m)
        batch,v=batches(code,17,1)
        b=batch[0]
        with FlopCounterMode(display=False) as meter:
            ce(model(b[:,:-1],0),b).backward()
        training=meter.get_total_flops()
        with torch.no_grad(),FlopCounterMode(display=False) as meter:
            model(v[:,:-1])
        ops.append(dict(width=d,x=x,mode=m,step=training,validation=meter.get_total_flops()))
        del model
    (R/'operator_counts.json').write_text(json.dumps(ops,indent=2))
if __name__=='__main__':main()
