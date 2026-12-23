"""Held-out relational benchmark queue for dense, smaller, Phase II and CHIMERA."""
from __future__ import annotations
import gc,hashlib,json,os,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,serial,screen_overlap,torch
from torch.nn import functional as F
OUT=ROOT/'results'/'chimera';CK=OUT/'synapse_checkpoints';CK.mkdir(exist_ok=True)
TASKS=('associative_recall','multi_hop','transitive_inference','compositional_reasoning',
       'long_range_dependency','variable_binding','graph_relationship')
MODES=('dense_867k','smaller_dense_673k','phase_ii_direct_x2','H01_overlap16_cycle32')
STEPS=48;BATCH=4;CTX=64

def example(task,rng):
    keys=list('ABCDEFGH');vals=list('abcdefgh');rng.shuffle(keys);rng.shuffle(vals)
    if task=='associative_recall':
        pairs=list(zip(keys[:4],vals[:4]));q=keys[1];ans=dict(pairs)[q]
        prompt=';'.join(k+'='+v for k,v in pairs)+';?'+q+'='
    elif task=='multi_hop':
        nodes=keys[:5];rng.shuffle(nodes);edges=list(zip(nodes[:-1],nodes[1:]));
        prompt=';'.join(a+'>'+b for a,b in edges)+';?'+nodes[0]+'-3='
        ans=nodes[3]
    elif task=='transitive_inference':
        nodes=keys[:5];rng.shuffle(nodes);edges=list(zip(nodes[:-1],nodes[1:]));
        i,j=0,3
        if rng.random()<0.5:i,j=3,0
        prompt=';'.join(a+'>'+b for a,b in edges)+';?'+nodes[i]+'>'+nodes[j]+'='
        ans='Y' if i<j else 'N'
    elif task=='compositional_reasoning':
        objs=keys[:4];colors=list('abcdefgh');shapes=list('12345678');rng.shuffle(colors);rng.shuffle(shapes)
        colors=colors[:4];shapes=shapes[:4]
        objcolor=dict(zip(objs,colors));color_shape=dict(zip(colors,shapes));q=objs[rng.randrange(3)]
        prompt=';'.join(o+':'+objcolor[o] for o in objs)+';'+ ';'.join(c+':'+color_shape[c] for c in colors)+';?'+q+'#='
        ans=color_shape[objcolor[q]]
    elif task=='long_range_dependency':
        pairs=list(zip(keys[:8],vals[:8]));rng.shuffle(pairs);q=keys[0];
        # Put the queried binding first, followed by distractors and a distant query.
        first=(q,dict(pairs)[q]);rest=[p for p in pairs if p[0]!=q]
        prompt=first[0]+'='+first[1]+';'+';'.join(a+'='+b for a,b in rest)+';?'+q+'='
        ans=first[1]
    elif task=='variable_binding':
        names=list('xyzuvw');values=list('ABCDEFGH');rng.shuffle(values)
        x,y,z=names[:3];a,b,c=values[:3]
        # x:=a, y:=b, z:=c, then x:=y and y:=z.
        prompt=f'{x}={a};{y}={b};{z}={c};{x}={y};{y}={z};?{x}='
        ans=b
    elif task=='graph_relationship':
        nodes=keys[:6];rng.shuffle(nodes)
        edges=[(nodes[0],nodes[1]),(nodes[1],nodes[2]),(nodes[2],nodes[3]),(nodes[4],nodes[5])]
        rng.shuffle(edges);reachable=(nodes[0],nodes[3]) if rng.random()<0.5 else (nodes[0],nodes[5])
        prompt=';'.join(a+'>'+b for a,b in edges)+';?'+reachable[0]+'>'+reachable[1]+'='
        ans='Y' if reachable==(nodes[0],nodes[3]) else 'N'
    else:raise ValueError(task)
    assert len(prompt)+len(ans)<CTX,(task,prompt,len(prompt))
    return prompt,ans

def dataset(task,seed,ntrain=128,nval=64):
    trng=random.Random(seed*1009+sum(map(ord,task)))
    vrng=random.Random(seed*2017+sum(map(ord,task))+88)
    train=[example(task,trng) for _ in range(ntrain)]
    train_prompts={p for p,_ in train};val=[];val_prompts=set()
    attempts=0
    while len(val)<nval:
        pair=example(task,vrng);attempts+=1
        if pair[0] in train_prompts or pair[0] in val_prompts:
            if attempts>100000: raise RuntimeError('insufficient unique held-out relation structures for '+task)
            continue
        val.append(pair);val_prompts.add(pair[0])
    hs=lambda pairs:[hashlib.sha256(p.encode()).hexdigest() for p,_ in pairs]
    assert not set(hs(train)) & set(hs(val))
    def tensor(items):
        rows=[];pos=[];targets=[]
        for prompt,answer in items:
            text=prompt+answer
            ids=[ord(c) for c in text]+[0]*(CTX-len(text))
            rows.append(ids);pos.append(len(prompt));targets.append(ord(answer[0]))
        return (torch.tensor(rows,device=common.D,dtype=torch.long),
                torch.tensor(pos,device=common.D,dtype=torch.long),
                torch.tensor(targets,device=common.D,dtype=torch.long))
    return tensor(train),tensor(val),{'train_structures':ntrain,'heldout_structures':nval,
        'train_prompt_hashes':hs(train),'validation_prompt_hashes':hs(val)}

def model_for(mode,seed):
    torch.manual_seed(seed)
    if mode=='dense_867k':return serial.Model(128,1,'dense')
    if mode=='smaller_dense_673k':return serial.Model(112,1,'dense')
    if mode=='phase_ii_direct_x2':return serial.Model(128,2,'direct')
    if mode=='H01_overlap16_cycle32':return screen_overlap.make_model(128,16)
    raise ValueError(mode)

def loss_and_accuracy(model,mode,xb,pos,yb,train_j=None):
    if mode=='phase_ii_direct_x2':logits=model(xb[:,:-1],train_j)
    elif mode=='H01_overlap16_cycle32':logits=model(xb[:,:-1],train_j)
    else:logits=model(xb[:,:-1])
    target=xb[:,1:];raw=F.cross_entropy(logits.reshape(-1,256),target.reshape(-1),reduction='none').reshape_as(target)
    mask=(target!=0);loss=(raw*mask).sum()/mask.sum().clamp_min(1)
    rows=torch.arange(len(xb),device=xb.device)
    ans_logits=logits[rows,(pos-1).clamp_min(0)]
    acc=(ans_logits.argmax(-1)==yb).float().mean()
    return loss,acc

def one(task,mode,seed,steps=STEPS):
    start=common.begin(seed);train,val,manifest=dataset(task,seed)
    model=model_for(mode,seed).to(common.D);opt=common.optim(model.parameters())
    d=128 if mode!='smaller_dense_673k' else 112
    generator=torch.Generator().manual_seed(seed+3100+sum(map(ord,task)))
    indices=torch.randint(train[0].shape[0],(steps,BATCH),generator=generator)
    ckp=CK/f'{task}_{mode}_{seed}.pt';begin_step=0;history=[]
    if ckp.exists():
        state=torch.load(ckp,map_location=common.D,weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);begin_step=state['step'];history=state['history']
    for i in range(begin_step,steps):
        j=i%2 if mode in ('phase_ii_direct_x2','H01_overlap16_cycle32') else None
        ids=indices[i].to(common.D);xb=train[0][ids];pos=train[1][ids];yb=train[2][ids]
        opt.zero_grad(set_to_none=True);loss,_=loss_and_accuracy(model,mode,xb,pos,yb,j)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if mode=='H01_overlap16_cycle32' and ((i+1)%32==0 or i+1==steps):
            screen_overlap.reconcile_overlap(model,opt)
        if (i+1)%8==0 or i+1==steps:
            with torch.no_grad():
                vals=[]
                for k in range(0,val[0].shape[0],BATCH):
                    vxb=val[0][k:k+BATCH];vp=val[1][k:k+BATCH];vy=val[2][k:k+BATCH]
                    vl,va=loss_and_accuracy(model,mode,vxb,vp,vy,None)
                    vals.append((float(vl.item()),float(va.item()),len(vxb)))
                eval_loss=sum(x[0]*x[2] for x in vals)/sum(x[2] for x in vals)
                answer_acc=sum(x[1]*x[2] for x in vals)/sum(x[2] for x in vals)
            history.append({'step':i+1,'validation_lm_loss':eval_loss,'answer_accuracy':answer_acc,'elapsed':common.clock()-start})
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':i+1,'history':history,
                'task':task,'mode':mode,'seed':seed},ckp)
    torch.cuda.synchronize();end=common.clock()
    return {'task':task,'mode':mode,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),
      'steps':steps,'examples_seen':steps*BATCH,'padded_token_positions':steps*BATCH*CTX,
      'heldout_examples':val[0].shape[0],'validation_lm_loss':history[-1]['validation_lm_loss'],
      'validation_perplexity':float(torch.exp(torch.tensor(history[-1]['validation_lm_loss'])).item()),
      'relational_answer_accuracy':history[-1]['answer_accuracy'],'seconds':end-start,
      'checkpoint':str(ckp.relative_to(ROOT)),'dataset_manifest':{k:v for k,v in manifest.items() if 'hashes' not in k},
      'heldout_hash_overlap':False,**common.memory()}

def main():
    path=OUT/'SYNAPSE_867K.jsonl'
    done={(r['task'],r['mode'],r['seed']) for r in (json.loads(s) for s in path.read_text().splitlines())} if path.exists() else set()
    for task in TASKS:
      for seed in (17,37,73):
       for mode in MODES:
        if (task,mode,seed) in done:continue
        row=one(task,mode,seed)
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='dataset_manifest'}),flush=True)
if __name__=='__main__':main()
