#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PCIRU fixed-checkpoint supplementary audit. No target-model training."""
import os, sys, re, csv, json, argparse, hashlib, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

METHODS=['Original','FineTune-LoRA','SCRUB+R-Full','Retrain-Full','PCIRU']
SCORES=['loss','confidence']

def norm(s):
    s=str(s); assert re.fullmatch(r'\d+',s), 'invalid patient identifier'; return int(s)

def auc(a,b):
    return float(roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]))

def compare(a,b):
    p=np.clip(a['p'].astype(float),1e-12,1); q=np.clip(b['p'].astype(float),1e-12,1); m=(p+q)/2
    assert np.array_equal(a['y'],b['y'])
    return {'js':float(np.mean(.5*np.sum(p*np.log(p/m)+q*np.log(q/m),axis=1))), 'tv':float(np.mean(.5*np.abs(p-q).sum(1))), 'agreement':float(np.mean(p.argmax(1)==q.argmax(1)))}

def cka(a,b):
    a=a.astype(float)-a.mean(0); b=b.astype(float)-b.mean(0)
    den=np.linalg.norm(a.T@a,'fro')*np.linalg.norm(b.T@b,'fro')
    return float(np.linalg.norm(a.T@b,'fro')**2/den) if den>0 else float('nan')

def feat_stats(f,y,anchor,ay):
    # 中间层，不使用 logits/置信度/损失。以验证集同类中心校准尺度。
    out=[]
    for c in (0,1):
        x=f[y==c].astype(float); z=anchor[ay==c].astype(float)
        if len(x)<2 or len(z)<2: raise ValueError('feature diagnostic requires both classes')
        xn=np.linalg.norm(x,axis=1); zn=np.linalg.norm(z,axis=1)
        xu=x/np.maximum(xn[:,None],1e-12); zu=z/np.maximum(zn[:,None],1e-12)
        center=zu.mean(0); center/=max(np.linalg.norm(center),1e-12)
        cohesion=(np.sum(xu.sum(0)**2)-len(xu))/(len(xu)*(len(xu)-1))
        cos=xu@center
        out += [np.log(max(xn.mean(),1e-12)/max(zn.mean(),1e-12)),xn.std()/max(xn.mean(),1e-12),float(cos.mean()),float(cos.std()),float(cohesion)]
    return out

def matching_plan(y,z,seed,repeats=20):
    rng=np.random.default_rng(seed); plans=[]
    for _ in range(repeats):
        a=[];b=[]
        for c in (0,1):
            x=np.flatnonzero(y==c); t=np.flatnonzero(z==c); k=min(len(x),len(t))
            if k: a.extend(rng.choice(x,k,replace=False));b.extend(rng.choice(t,k,replace=False))
        if a:plans.append((np.array(a),np.array(b)))
    return plans

def patient_plan(y,z,groups,seed,repeats=20):
    """每个目标-非成员患者对严格匹配类别和录音数；不把录音作为患者。"""
    rng=np.random.default_rng(seed); out={}
    for n in (1,5,10,20,50,'max_matched'):
        reps=[]
        for _ in range(repeats):
            pairs=[]
            for g in np.unique(groups):
                a=[np.flatnonzero(y==c) for c in (0,1)];b=[np.flatnonzero((z==c)&(groups==g)) for c in (0,1)]
                if n=='max_matched': ks=[min(len(a[c]),len(b[c])) for c in (0,1)]
                else:
                    # n=1采用目标类别比例随机抽取，其他n同样遵循目标组成；同一轮各方法共用。
                    k1=int(rng.binomial(n,float(np.mean(y==1))));ks=[n-k1,k1]
                    if any(ks[c]>min(len(a[c]),len(b[c])) for c in (0,1)):continue
                if not sum(ks):continue
                ai=np.concatenate([rng.choice(a[c],ks[c],replace=False) for c in (0,1)]).astype(int)
                bi=np.concatenate([rng.choice(b[c],ks[c],replace=False) for c in (0,1)]).astype(int)
                pairs.append((ai,bi))
            reps.append(pairs)
        out[str(n)]=reps
    return out

def patient_metric(a,b,plans,agg):
    vals=[]; counts=[]; sizes=[]
    for pairs in plans:
        wins=[]
        for i,j in pairs:
            x=a[i];y=b[j]
            if agg=='mean':u,v=x.mean(),y.mean()
            elif agg=='max':u,v=x.max(),y.max()
            else:u,v=np.median(x),np.median(y)
            wins.append(float(u>v)+.5*float(u==v));sizes.append(len(i))
        if wins:vals.append(np.mean(wins));counts.append(len(wins))
    if not vals:return dict(concordance=np.nan,gap=np.nan,valid_repeats=0,mean_controls=0,mean_recordings=np.nan)
    v=np.array(vals)
    return dict(concordance=v.mean(),gap=np.abs(v-.5).mean(),valid_repeats=len(v),mean_controls=np.mean(counts),mean_recordings=np.mean(sizes))

def summary(df,group,cols):
    rows=[]
    for key,d in df.groupby(group,sort=False):
        if not isinstance(key,tuple):key=(key,)
        for c in cols:
            v=d[c].dropna().to_numpy(float);n=len(v)
            if not n:continue
            rng=np.random.default_rng(20261203); bs=rng.choice(v,(4000,n),replace=True).mean(1) if n>1 else [np.nan]
            rows.append(dict(zip(group,key),metric=c,n_requests=n,mean=v.mean(),std=v.std(ddof=1) if n>1 else np.nan,ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
    return pd.DataFrame(rows)

def crossfit(feature_rows):
    # 同一目标患者在 Original(IN) 与 Retrain(OUT) 上成对校准，按患者留一。
    # 仅是探索性参考分类器，不是独立 shadow-model MIA；不同训练配方可能混杂。
    ids=sorted(set(r['forget_index'] for r in feature_rows)); rows=[]
    if len(ids)<3:return pd.DataFrame(columns=['forget_index','method','reference_in_score','calibration'])
    for i in ids:
        train=[r for r in feature_rows if r['forget_index']!=i and r['method'] in ('Original','Retrain-Full')]
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=1000,random_state=42))
        clf.fit(np.array([r['features'] for r in train]),[r['method']=='Original' for r in train])
        for r in feature_rows:
            if r['forget_index']==i:
                score=clf.predict_proba(np.array([r['features']]))[0,1]
                rows.append(dict(forget_index=i,method=r['method'],reference_in_score=score,calibration='leave_one_target_patient_out_exploratory'))
    return pd.DataFrame(rows)


ROOT=Path(os.environ.get('PCIRU_ROOT', str(Path(__file__).resolve().parents[2]))).resolve()
DATA=Path(os.environ.get('DATA_ROOT', str(ROOT/'data/all_data_cache_s4'))).resolve()
BASE=Path(os.environ.get('BASE_MODEL_PATH', str(ROOT/'log1/base_c2_cache_s4_pre10_meta15_b16_0531_paper_best.pth'))).resolve()
HERE=Path(__file__).resolve().parent
TARGETS=[33,44,53,104,105,125]
ALL_TARGETS=[2,6,8]+TARGETS

def init():
    global torch, DataLoader, Subset, mod, CachedNPZDataset, CachedTrainDataset, device
    os.chdir(str(ROOT));sys.path.insert(0,str(ROOT))
    os.environ.update(DATA_ROOT=str(DATA),BASE_MODEL_PATH=str(BASE),TEMPORAL_STRIDE='1',MAX_FRAMES='0')
    import torch
    from torch.utils.data import DataLoader,Subset
    import unlearning2_ablation_nonv2 as mod
    from data.process_data.cached_feature_dataset import CachedNPZDataset,CachedTrainDataset
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    device=torch.device('cuda:0')

def names():
    a=sorted(x.name for x in (DATA/'train_split_by_patient').iterdir() if x.is_dir())
    assert len(a)==162 and all((DATA/'train_split_by_patient'/n/'X.npy').is_file() for n in a)
    return a

def manifest():
    m=pd.read_csv(HERE/'manifest_candidates.csv',dtype={'expected_patient':str})
    ns=names()
    for i in TARGETS:
        sub=m[m.forget_index==i];assert len(sub)==4 and set(sub.method)==set(METHODS)-{'Original'}
        for r in sub.itertuples():
            assert norm(ns[i])==norm(r.expected_patient)
            x=ROOT/r.checkpoint_path;assert x.is_file() and re.search(r'idx(\d+)_',x.name) and int(re.search(r'idx(\d+)_',x.name).group(1))==i and x.name.endswith('_last.pth')
    return m

def target_paths(m,i):
    return [(k,BASE if k=='Original' else ROOT/m[(m.forget_index==i)&(m.method==k)].iloc[0].checkpoint_path) for k in METHODS]

def release():
    gc.collect();torch.cuda.empty_cache()

def load(path):
    try: state=torch.load(path,map_location='cpu',weights_only=True)
    except TypeError: state=torch.load(path,map_location='cpu')
    for k in ('state_dict','model_state_dict','model'):
        if isinstance(state,dict) and isinstance(state.get(k),dict):state=state[k];break
    state={(k[7:] if k.startswith('module.') else k):v for k,v in state.items()}
    has_adapter=any('.adapter.' in k or k.startswith('adapter.') for k in state)
    cls=mod.EBranchformerwithAdapter if has_adapter else mod.EBranchformer
    model=cls(input_dim=240,output_dim=2,encoder_dim=128,num_blocks=6,cgmlp_linear_units=256,linear_units=256)
    if any(k.startswith('proj_head.') for k in state): model.proj_head=mod.ProjectionHead(128,256,128,True)
    for k,v in state.items():
        if not k.endswith('.lora_A.weight'):continue
        name=k[:-len('.lora_A.weight')]; r=int(v.shape[0]);assert r==8,f'unexpected rank {r}'
        parent,child=mod._get_parent_module(model,name); linear=getattr(parent,child);assert isinstance(linear,torch.nn.Linear)
        setattr(parent,child,mod.LoRALinear(linear,r=r,alpha=16,dropout=.05))
    model.load_state_dict(state,strict=True)
    counts={'total_params':sum(p.numel() for p in model.parameters()),'proj_params':sum(p.numel() for n,p in model.named_parameters() if n.startswith('proj_head.')),'lora_params':sum(p.numel() for n,p in model.named_parameters() if '.lora_A.' in n or '.lora_B.' in n)}
    counts['deployed_params']=counts['total_params']-counts['proj_params'];counts['lora_ratio_pct']=100*counts['lora_params']/counts['deployed_params']
    return model.to(device).eval(),counts
def loader(ds):return DataLoader(ds,batch_size=16,shuffle=False,num_workers=0,collate_fn=mod.collate_fn)
def cap(ds,n,seed):return Subset(ds,np.sort(np.random.default_rng(seed).choice(len(ds),min(n,len(ds)),replace=False)).tolist())
def collect(model,ds,feature=False):
    chunks=[];ys=[];ls=[];fs=[];hook=None
    if feature:
        hook=model.fc.register_forward_pre_hook(lambda m,x:fs.append(x[0].detach().cpu().numpy().astype(np.float32)))
    try:
        with torch.inference_mode():
            for batch in loader(ds):
                w,y,*_=tuple(batch);y=np.asarray(mod.convert_labels(y,2),dtype=int);x,l=mod._to_padded_batch(w,device);logits=model(x,l)
                assert logits.ndim==2 and logits.shape[1]==2 and torch.isfinite(logits).all()
                chunks.append(logits.softmax(1).cpu().numpy());ys.append(y);ls.append((-torch.nn.functional.cross_entropy(logits,torch.as_tensor(y,device=device),reduction='none')).cpu().numpy())
    finally:
        if hook:hook.remove()
    p=np.concatenate(chunks);y=np.concatenate(ys);z=dict(p=p,y=y,loss=np.concatenate(ls),confidence=p.max(1))
    if feature:
        z['feature']=np.concatenate(fs); assert z['feature'].shape==(len(y),128)
    return z
