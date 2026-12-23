"""GPT-2 small inference from the original Conv1D layout (input, output)."""
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from . import DATA

def load():
    state = load_file(str(DATA/'model.safetensors'))
    for i in range(12):
        mask = state.pop(f'h.{i}.attn.bias')
        assert torch.equal(mask.squeeze(), torch.ones(1024,1024).tril())
    assert sum(x.numel() for x in state.values()) == 124439808
    tok = Tokenizer.from_file(str(DATA/'tokenizer.json'))
    if hasattr(tok,'compile'):
        tok = tok.compile()
    assert tok.encode('The meaning of life is').ids == [464,3616,286,1204,318]
    return state,tok

def forward(w, ids):
    n,t = ids.shape
    def norm(x,k):
        return F.layer_norm(x,(768,),w[k+'.weight'],w[k+'.bias'])
    def linear(x,k):
        return torch.addmm(w[k+'.bias'],x.reshape(-1,x.shape[-1]),w[k+'.weight']).view(n,t,-1)
    emb = w['wte.weight']
    x = emb[ids]+w['wpe.weight'][:t]
    hidden = [x]
    for i in range(12):
        p = f'h.{i}.'
        qkv = linear(norm(x,p+'ln_1'),p+'attn.c_attn')
        q,k,v = [a.view(n,t,12,64).transpose(1,2) for a in qkv.chunk(3,-1)]
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + linear(a.transpose(1,2).reshape(n,t,768),p+'attn.c_proj')
        a = F.gelu(linear(norm(x,p+'ln_2'),p+'mlp.c_fc'),approximate='tanh')
        x = x + linear(a,p+'mlp.c_proj')
        hidden.append(x)
    x = norm(x,'ln_f')
    hidden.append(x)
    return F.linear(x,emb), torch.stack(hidden)

def greedy(w,tok,prompt,steps,device):
    ids = tok.encode(prompt).ids
    for _ in range(steps):
        z,_ = forward(w, torch.tensor([ids],device=device))
        ids.append(z[0,-1].argmax().item())
    return dict(prompt=prompt,ids=ids,text=tok.decode(ids))
