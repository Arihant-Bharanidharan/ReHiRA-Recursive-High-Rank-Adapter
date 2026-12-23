"""Actual causal byte-Transformer execution on Shakespeare corpus."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT.parents[1]/'work'/'input.txt'; OUT=ROOT/'results'/'colosseum'; OUT.mkdir(parents=True,exist_ok=True)
class LM(nn.Module):
 def __init__(self,d=128,layers=4,heads=4,ctx=64):
  super().__init__(); self.ctx=ctx; self.emb=nn.Embedding(256,d); self.pos=nn.Embedding(ctx,d); self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,heads,4*d,batch_first=True,norm_first=True,activation='gelu') for _ in range(layers)]); self.norm=nn.LayerNorm(d); self.head=nn.Linear(d,256)
 def forward(self,x):
  t=x.shape[1]; h=self.emb(x)+self.pos(torch.arange(t,device=x.device))[None]; mask=torch.triu(torch.ones(t,t,dtype=torch.bool,device=x.device),diagonal=1)
  for b in self.blocks: h=b(h,src_mask=mask,is_causal=True)
  return self.head(self.norm(h))
def main():
 parser=argparse.ArgumentParser(description='Run the causal byte-Transformer gate on CPU or CUDA.')
 parser.add_argument('--device',choices=('cpu','cuda','auto'),default='cpu',help='auto selects CUDA when available')
 args=parser.parse_args()
 if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but torch.cuda.is_available() is false')
 device=torch.device('cuda:0' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu')
 raw=DATA.read_bytes(); cut=int(.9*len(raw)); train=torch.tensor(list(raw[:cut]),dtype=torch.long); val=torch.tensor(list(raw[cut:]),dtype=torch.long); ctx=64; rows=[]
 for seed in (17,37,73):
  for mode in ('dense','phase2_blockwise_mask'):
   torch.manual_seed(seed); model=LM().to(device); opt=torch.optim.AdamW(model.parameters(),lr=8e-4); start=time.perf_counter(); hist=[]
   for step in range(12):
    g=torch.Generator().manual_seed(seed*100+step); idx=torch.randint(0,len(train)-ctx-1,(4,),generator=g); x=torch.stack([train[i:i+ctx] for i in idx]).to(device); y=torch.stack([train[i+1:i+ctx+1] for i in idx]).to(device); opt.zero_grad(set_to_none=True); z=model(x); loss=F.cross_entropy(z.reshape(-1,256),y.reshape(-1)); loss.backward()
    if mode!='dense':
     part=step%4
     for b in model.blocks:
      for name,p in b.named_parameters():
       if p.grad is not None and ('linear1' in name or 'linear2' in name):
        if 'linear1.weight' in name: p.grad[part*128:(part+1)*128].mul_(4)
        elif 'linear1.bias' in name: p.grad[part*128:(part+1)*128].mul_(4)
        elif 'linear2.weight' in name: p.grad[:,part*128:(part+1)*128].mul_(4)
        else: p.grad.mul_(0)
    opt.step()
    if (step+1)%4==0:
     with torch.no_grad():
      vi=torch.arange(0,len(val)-ctx-1,max(1,(len(val)-ctx-1)//8)); vx=torch.stack([val[i:i+ctx] for i in vi]).to(device); vy=torch.stack([val[i+1:i+ctx+1] for i in vi]).to(device); vl=float(F.cross_entropy(model(vx).reshape(-1,256),vy.reshape(-1)))
     hist.append({'step':step+1,'val_loss':vl})
   rows.append({'seed':seed,'mode':mode,'params':sum(p.numel() for p in model.parameters()),'seconds':time.perf_counter()-start,'tokens':12*4*ctx,'history':hist,'final_loss':hist[-1]['val_loss'],'cuda':device.type=='cuda','device':str(device)})
   suffix='_cuda' if device.type=='cuda' else ''
   p=OUT/f"transformer_{mode}_{seed}{suffix}.pt"; torch.save(model.state_dict(),p); rows[-1]['checkpoint_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
   ledger=OUT/f"transformer_gate{suffix}.json"; ledger.write_text(json.dumps(rows,indent=2),encoding='utf8'); print(mode,seed,round(rows[-1]['final_loss'],4),round(rows[-1]['seconds'],2),str(device),flush=True)
if __name__=='__main__':main()
