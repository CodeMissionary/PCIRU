# -*- coding: utf-8 -*-
"""只读梯度/漂移测量，插入遗忘源码副本。"""
import json
from pathlib import Path
import os
import torch

samples = []

@torch.no_grad()
def record(grads_f, grads_r, params, combined=None):
    f = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for g,p in zip(grads_f,params)])
    r = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1) for g,p in zip(grads_r,params)])
    # 实际投影后的 forget 分量；无 PCGrad 时保持原分量。
    post = f if combined is None else torch.cat([g.detach().reshape(-1) for g in combined])-r
    fn, rn, pn = f.norm(),r.norm(),post.norm()
    dot, pdot = torch.dot(f,r),torch.dot(post,r)
    vals = torch.stack([fn,rn,pn,dot,pdot]).cpu().tolist()
    fn,rn,pn,dot,pdot = vals
    if fn <= 1e-15 or rn <= 1e-15:return
    # 数值容差仅用于 post 冲突统计；保留原始 dot 判定。
    cos = dot/(fn*rn)
    pc = pdot/(pn*rn) if pn > 1e-12 else 0.0
    samples.append((cos,pc,int(dot<0),int(pc < -1e-6)))

@torch.no_grad()
def reference(model, init, fisher, use_fisher):
    path=Path(os.environ['E04_FISHER_REF'])
    if os.environ['E04_VARIANT']=='Full':
        if fisher is None:raise RuntimeError('Full Fisher estimation failed')
        torch.save({'fisher':{k:v.detach().cpu() for k,v in fisher.items()},'init':{k:v.detach().cpu() for k,v in init.items()}},path)
    saved=torch.load(path,map_location='cpu')
    if set(saved['init'])!=set(init):raise RuntimeError('initial parameter keys mismatch')
    for k,v in init.items():
        if not torch.equal(v.detach().cpu(),saved['init'][k]):raise RuntimeError('initial parameter mismatch: '+k)
    if use_fisher and fisher is None:raise RuntimeError('Fisher estimation failed; refusing silent fallback')
    return {k:v.to(init[k].device) for k,v in saved['fisher'].items()}

@torch.no_grad()
def epoch_record(epoch,step,model,init,fref):
    numer=0.; denom=0.; l2=0.; nelem=0; anchor=0.
    for k,p in model.named_parameters():
        if k not in init or 'proj_head' in k:continue
        delta=(p.detach()-init[k]).square(); f=fref[k]
        numer+=float((f*delta).sum()); denom+=float(f.sum()); l2+=float(delta.sum()); nelem+=p.numel(); anchor+=float((f*delta).mean())
    row=dict(epoch=epoch,global_step=step,n_grad_samples=len(samples),cos_pre_sum=sum(x[0] for x in samples),cos_post_sum=sum(x[1] for x in samples),conflicts_pre=sum(x[2] for x in samples),conflicts_post=sum(x[3] for x in samples),fisher_weighted_mse=numer/denom if denom>0 else None,fisher_anchor_stat=anchor,l2_mse=l2/nelem if nelem else None,fisher_weight_sum=denom)
    samples.clear(); write('mechanism.jsonl',row)

def write(name,row):
    with open(Path(os.environ['REBUTTAL_SAVE_DIR'])/name,'a',encoding='utf8') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
