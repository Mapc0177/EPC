"""Train and evaluate a residual pairwise head on per-line EPC window features."""
import math

import numpy as np

MODES = ('native', 'prefix1', 'learned', 'prefix1_learned')


def ordered(keys, scores):
    return sorted(keys, key=lambda k: (-scores[k], k))


def extract(code, model, native, guard):
    plan = native.source_plan(code)
    scores = {}
    context = {}
    for wi in range(len(plan['windows'])):
        guard()
        batch = native.gpu_window_batch(plan, wi)
        if batch is None:
            continue
        prediction = model(*batch)
        raw = prediction['raw_line_logits'][0].detach().cpu().numpy()
        valid = prediction['line_valid'][0].detach().cpu().numpy()
        values = {int(i)+1:float(raw[i]) for i in np.flatnonzero(valid)}
        scores[wi] = values
        if values:
            seq = ordered(values, values)
            mid = float(np.median(list(values.values())))
            for rank, line in enumerate(seq, 1):
                context.setdefault(line, []).append((wi, values[line], rank, values[line]-mid))
    plan['choices'] = {n:i for n,i in plan['choices'].items() if n in scores.get(i,{})}
    if not plan['choices']:
        return dict(lines=[], x=[], prefix=[], windows=len(plan['windows']))
    lines = native.collapse_windows(plan, scores)['native_line_ranking']
    if len(set(lines)) != len(lines) or set(lines) != set(plan['choices']):
        raise ValueError('Source-line ownership and ranking differ')
    feats = []
    prefix = ordered(scores.get(0, {}), scores.get(0, {}))
    for rank,line in enumerate(lines,1):
        records = context[line]
        owner = next(r for r in records if r[0] == plan['choices'][line])
        pre = next((r for r in records if r[0] == 0), None)
        best = max(r[1] for r in records)
        feats.append([1/math.sqrt(rank), np.clip(owner[1]/8,-3,3), 1/math.sqrt(owner[2]),
                      np.clip(owner[3]/8,-3,3), np.clip((best-owner[1])/8,0,3),
                      float(pre is not None), 1/math.sqrt(pre[2]) if pre else 0.,
                      np.clip(pre[3]/8,-3,3) if pre else 0., 1/math.sqrt(min(r[2] for r in records)),
                      math.log1p(len(records)), math.log1p(len(plan['windows'])), float(owner[0]==0)])
    # Physical line IDs in 'lines' are ordered by the original Round 2 head.
    return dict(lines=lines, x=np.asarray(feats,dtype=np.float32).tolist(),
                prefix=[n for n in prefix if n in plan['choices']][:5],windows=len(plan['windows']))


def make_pairs(features, targets):
    rng = np.random.default_rng(20261202)
    positive, negative, base, weights = [], [], [], []
    contributing = 0
    for data in features:
        if data['windows']<=1:
            continue
        lines=data['lines']; positives=set(targets[data['sample_id']])
        pi=[j for j,n in enumerate(lines) if n in positives]
        ni=[j for j,n in enumerate(lines) if n not in positives]
        if not pi or not ni:
            continue
        x=np.asarray(data['x'],dtype=np.float32)
        candidates=list(dict.fromkeys(ni[:12]+sorted(ni,key=lambda j:-x[j,6])[:5]
                                      +rng.choice(ni,size=min(len(ni),5),replace=False).tolist()))
        pi=rng.choice(pi,size=min(len(pi),4),replace=False).tolist()
        contributing+=1
        for i in pi:
            for j in candidates:
                positive.append(x[i]);negative.append(x[j]);base.append(math.log((j+1)/(i+1)))
                weights.append(1/(len(pi)*len(candidates)))
    return [np.asarray(v,dtype=np.float32) for v in (positive,negative,base,weights)], contributing


def heads(torch):
    import torch.nn as nn
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        def forward(self,x):
            return 3 * self.net(x).squeeze(-1).tanh()
    return Head()


def orders(data, head, torch, device):
    lines=data['lines']
    original=lines[:5]
    if data['windows']<=1 or not lines:
        return {name:original for name in MODES}
    x=torch.tensor(data['x'],dtype=torch.float32,device=device)
    with torch.no_grad():
        correction=head(x).detach().cpu().numpy().astype(float)
    s=-np.log(np.arange(1,len(lines)+1))+correction
    ix=np.argsort(-s,kind='stable')[:5]
    learned=[lines[i] for i in ix]
    prefix=data['prefix'][:1]
    def protect(seq):
        return list(dict.fromkeys(prefix + seq))[:5]
    return dict(native=original,prefix1=protect(original),learned=learned,prefix1_learned=protect(learned))


def score(rows, truth, head, torch, device):
    stats={mode:dict(n=len(truth),hit1=0,hit5=0) for mode in MODES}
    for r in rows:
        ref=truth.get(r['sample_id'])
        if not ref:continue
        for mode,top in orders(r,head,torch,device).items():
            stats[mode]['hit1']+=int(bool(set(top[:1]).intersection(ref)))
            stats[mode]['hit5']+=int(bool(set(top).intersection(ref)))
    return stats


def train(data, truth, dev, dev_truth, torch, device, guard):
    torch.manual_seed(20261202)
    head=heads(torch).to(device)
    pair_data, functions=make_pairs(data,truth)
    if not functions:raise ValueError('No labelled multiwindow training pairs')
    a,b,delta,weight=[torch.tensor(v,device=device) for v in pair_data]
    weight=weight/weight.mean()
    optimiser=torch.optim.AdamW(head.parameters(),lr=0.002,weight_decay=0.01)
    history=[]
    chosen=None
    rng=np.random.default_rng(20261202)
    for epoch in range(1,13):
        head.train()
        order=rng.permutation(len(weight))
        total=0.
        for start in range(0,len(order),512):
            guard()
            batch=order[start:start+512].tolist()
            margin=delta[batch]+head(a[batch])-head(b[batch])
            loss=(weight[batch]*torch.nn.functional.softplus(-margin)).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite pairwise loss')
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total+=loss.item()*len(batch)
        head.eval()
        stats=score(dev,dev_truth,head,torch,device)
        history.append(dict(epoch=epoch,loss=total/len(order),metrics=stats))
        for mode in MODES:
            result=stats[mode];baseline=stats['native']
            if mode!='native' and (result['hit5']<=baseline['hit5'] or result['hit1']<baseline['hit1']):
                continue
            key=(result['hit5'],result['hit1'],-MODES.index(mode),-epoch)
            if chosen is None or key>chosen[0]:
                chosen=(key,mode,epoch,{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        print('epoch',epoch,'loss',round(total/len(order),5),'selection',stats,flush=True)
    head.load_state_dict(chosen[3])
    return head,dict(mode=chosen[1],epoch=chosen[2],pairs=len(order),contributing_multifunctions=functions,
                     updates=12*math.ceil(len(order)/512),history=history)
