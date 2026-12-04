#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成对独立参考模型；训练/校准患者与目标评价患者分离。Python 3.8."""
import argparse, subprocess, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import common as c
import os, sys, json

PAIRS=3
SEED=20261203
WORK=c.HERE/'reference_work'

def plan():
    ns=c.names();rng=np.random.default_rng(SEED)
    controls=sorted(rng.choice([i for i in range(len(ns)) if i not in c.ALL_TARGETS],24,replace=False).tolist())
    pool=c.TARGETS+controls; pairs=[]
    for j in range(PAIRS):
        # Each side includes 3 target + 12 calibration patients; shared background =132.
        a=sorted(rng.choice(c.TARGETS,3,replace=False).tolist()+rng.choice(controls,12,replace=False).tolist())
        b=sorted(set(pool)-set(a));pairs.append(dict(pair=j,seed=SEED+j, A=a,B=b))
    return dict(targets=c.TARGETS,controls=controls,pairs=pairs,background=sorted(set(range(len(ns)))-set(pool)),patient_order_hash=hashlib.sha256('\n'.join(ns).encode()).hexdigest(),recipe='matched reference recipe, 10 pretrain + 15 meta, no augment/label smoothing, meta_last; not a claim of exact original recipe')

def train(j,side):
    p=plan();ns=c.names(); pair=p['pairs'][j];inc=sorted(p['background']+pair[side]); assert len(inc)==147
    work=WORK/('pair%d_%s'%(j,side)); work.mkdir(parents=True,exist_ok=True)
    if (work/'complete.json').exists():
        record=json.loads((work/'complete.json').read_text()); assert record['plan']==p and (work/'shadow_meta_last.pth').is_file(); print('Already completed',work,flush=True);return
    # Refuse to overwrite incomplete historical attempts; fresh run subdir on retry.
    run=work/('attempt_%d_%d'%(time.time_ns(),os.getpid()));run.mkdir();view=run/'view';(view/'train_split_by_patient').mkdir(parents=True)
    for i in inc:(view/'train_split_by_patient'/ns[i]).symlink_to(c.DATA/'train_split_by_patient'/ns[i],target_is_directory=True)
    for k in ('validation','test'):(view/k).symlink_to(c.DATA/k,target_is_directory=True)
    cmd=[sys.executable,'-u',str(c.ROOT/'train2_fixed.py'),'--class-num','2','--epochs','15','--pretrain-epochs','10','--pretrain-only','0','--skip-pretrain','0','--run-name','shadow','--log-dir',str(run),'--train-batch-size','16','--eval-batch-size','16','--num-workers','4','--pin-memory','1','--cache-root',str(view),'--lr-adapter','1e-5','--seed',str(pair['seed']),'--num-lays','6','--use-cmvn','1','--use-augment','0','--use-label-smoothing','0','--run-threshold-search','0','--meta-body-train','1','--eval-retain-forget','1','--split-eval-sample-cap','16','--split-eval-batch-size','16']
    (run/'config.json').write_text(json.dumps(dict(plan=p,included=inc,command=cmd),indent=2)); print('Training reference',j,side,'patients',len(inc),flush=True)
    with (run/'train.log').open('w') as f:subprocess.run(cmd,cwd=str(c.ROOT),stdout=f,stderr=subprocess.STDOUT,check=True)
    ck=run/'shadow_meta_last.pth';assert ck.is_file(); (work/'shadow_meta_last.pth').symlink_to(ck);(work/'complete.json').write_text(json.dumps(dict(plan=p,attempt=str(run)),indent=2));print('Reference done',j,side,flush=True)

def descriptors(o,anchor):
    # class-balanced patient scores; feature-only branch excludes logits entirely.
    y=o['y']; a=anchor['y']; out=[]
    for k in ('loss','confidence'):
        for label in (0,1):
            v=o[k][y==label];z=anchor[k][a==label];assert len(v)>1 and len(z)>1
            out.extend([float((v.mean()-z.mean())/max(z.std(),1e-6)),float(v.std()/max(z.std(),1e-6))])
    return np.array(out+c.feat_stats(o['feature'],y,anchor['feature'],a),float)

def extract(model,ids,ns,anchor_ds):
    anchor=c.collect(model,anchor_ds,True);result={}
    for i in ids:
        ds=c.CachedNPZDataset(str(c.DATA/'train_split_by_patient'/ns[i]));o=c.collect(model,ds,True);ds.close()
        if min(np.bincount(o['y'],minlength=2))<2:
            print('Skip insufficient classes',i,flush=True);continue
        result[i]=descriptors(o,anchor)
    return result

def score(out):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    c.init();p=plan();ns=c.names();m=c.manifest();ids=p['targets']+p['controls'];val=c.CachedNPZDataset(str(c.DATA/'validation'));anchor=c.cap(val,1000,42)
    ref={}; membership={}
    for pair in p['pairs']:
        j=pair['pair']
        for side in ('A','B'):
            w=WORK/('pair%d_%s'%(j,side));rec=json.loads((w/'complete.json').read_text());assert rec['plan']==p
            model,_=c.load(w/'shadow_meta_last.pth');ref[j,side]=extract(model,ids,ns,anchor);membership[j,side]=set(pair[side]);del model;c.release()
    valid=[i for i in ids if all(i in d for d in ref.values())];cal=[i for i in p['controls'] if i in valid];assert len(cal)>=12 and all(i in valid for i in p['targets'])
    def baseline(i,js):return np.mean([ref[j,s][i] for j in js for s in ('A','B') if i not in membership[j,s]],axis=0)
    def fit(js,cols):
        xx=[];yy=[]
        for j in js:
            others=[k for k in js if k!=j];assert others
            for i in cal:
                b=baseline(i,others)
                for s in ('A','B'):xx.append((ref[j,s][i]-b)[cols]);yy.append(int(i in membership[j,s]))
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42)).fit(xx,yy)
    target={}
    for i in p['targets']:
        for method,path in c.target_paths(m,i):
            model,_=c.load(path);target[i,method]=extract(model,[i],ns,anchor)[i];del model;c.release()
    validation=[];results=[];js=list(range(PAIRS))
    for attack,cols in [('loss_confidence',slice(0,8)),('feature_only',slice(8,None)),('joint',slice(None))]:
        for j in js:
            rest=[k for k in js if k!=j];clf=fit(rest,cols)
            for i in p['targets']:
                b=baseline(i,rest)
                for side in ('A','B'):
                    v=float(clf.predict_proba([(ref[j,side][i]-b)[cols]])[0,1]);validation.append(dict(attack=attack,pair=j,forget_index=i,member=int(i in membership[j,side]),score=v))
        clf=fit(js,cols)
        for (i,method),v in target.items():
            pred=float(clf.predict_proba([(v-baseline(i,js))[cols]])[0,1]);results.append(dict(attack=attack,forget_index=i,method=method,in_score=pred))
    d=pd.DataFrame(validation);r=pd.DataFrame(results);summary=[]
    from sklearn.metrics import roc_auc_score
    for a,g in d.groupby('attack'):
        # Holdout validation across pairs and unseen target patient IDs. No low-FPR claim: only 18 OUT scores.
        pairs=g.pivot(index=['pair','forget_index'],columns='member',values='score');summary.append(dict(attack=a,shadow_auc=roc_auc_score(g.member,g.score),paired_concordance=np.mean((pairs[1]>pairs[0]).astype(float)+.5*(pairs[1]==pairs[0])),n_target_patients=len(p['targets']),n_shadow_pairs=PAIRS))
    dist=[]
    for a,g in r.groupby('attack'):
        w=g.pivot(index='forget_index',columns='method',values='in_score')
        for method in c.METHODS:dist.append(dict(attack=a,method=method,mean_in_score=w[method].mean(),mean_abs_to_retrain=np.abs(w[method]-w['Retrain-Full']).mean(),n_requests=len(w)))
    d.to_csv(out/'01_shadow_validation.csv',index=False);pd.DataFrame(summary).to_csv(out/'02_shadow_validation_summary.csv',index=False);r.to_csv(out/'03_target_scores.csv',index=False);pd.DataFrame(dist).to_csv(out/'04_target_summary.csv',index=False);(out/'00_config.json').write_text(json.dumps(dict(plan=p,valid_calibration_indices=cal,limitations='147 vs 162 training patients; same matched recipe in shadows, target training recipes/endpoints may differ; exploratory patient-level reference MIA; no low-FPR or certified deletion claim'),indent=2));print('Reference evaluation complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','score','plan']);ap.add_argument('--pairs',type=int,nargs='+',default=list(range(PAIRS)));ap.add_argument('--out');a=ap.parse_args()
    if a.mode=='plan':print(json.dumps(plan(),indent=2))
    elif a.mode=='train':
        for j in a.pairs:
            assert 0<=j<PAIRS
            for s in ('A','B'):train(j,s)
    else:
        out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);score(out)
