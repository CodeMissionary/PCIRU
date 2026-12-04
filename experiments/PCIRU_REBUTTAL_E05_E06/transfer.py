#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E05: fixed reference audit + target-domain transfer. No training of target/shadow models.
Raw and OUT-centered descriptors are pre-specified, both reported, no target tuning.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import common as c
import reference as r

ATTACKS={'loss_confidence':slice(0,8),'feature_only':slice(8,18),'joint':slice(0,18)}
PROTOCOLS=('raw','out_centered')
JS=(0,1,2)

def valid(o):
    return min(np.bincount(o['y'],minlength=2))>=2

def descriptor(o,a):
    x=r.descriptors(o,a)
    assert x.shape==(18,) and np.isfinite(x).all()
    return x

def fit_fold(ref,member,cal,rest,cols,protocol):
    xx=[]; yy=[]
    for j in rest:
        other=[k for k in rest if k!=j]
        for i in cal:
            for s in ('A','B'):
                x=ref[j,s][i]
                if protocol=='out_centered':x=x-baseline(ref,member,i,other)
                xx.append(x[cols]); yy.append(int(i in member[j,s]))
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42)).fit(np.asarray(xx),yy)

def baseline(ref,member,i,js):
    # Every training audit patient has exactly one OUT model per pair.
    # Test patients are OUT in both sides; choose A/B by fixed parity,
    # so the reference baseline uses equal numbers of models.
    arr=[]
    for j in js:
        sides=[s for s in ('A','B') if i not in member[j,s]]
        assert len(sides) in (1,2)
        s=sides[0] if len(sides)==1 else sides[j%2]
        arr.append(ref[j,s][i])
    return np.mean(arr,axis=0)

def predict(clf,x,base,cols,protocol):
    z=x if protocol=='raw' else x-base
    return float(clf.predict_proba(z[cols][None,:])[0,1])

def summarize(shadow,scores):
    sh=pd.DataFrame(shadow);sc=pd.DataFrame(scores)
    a=[]; b=[]; d=[]; e=[]
    for (p,k),g in sh.groupby(['protocol','attack']):
        w=g.pivot(index=['pair','patient'],columns='member',values='score')
        a.append(dict(protocol=p,attack=k,shadow_auc=roc_auc_score(g.member,g.score),paired_concordance=np.mean((w[1]>w[0])+.5*(w[1]==w[0])),n_patients=g.patient.nunique(),n_pairs=g.pair.nunique(),n_out=len(w)))
    # Ensemble folds only within each patient/model; no pseudo-replication.
    sc=sc.groupby(['protocol','attack','request','method','role','patient'],as_index=False).score.mean()
    for (p,k,i,m),g in sc.groupby(['protocol','attack','request','method']):
        t=g[g.role=='target'];n=g[g.role=='test'];assert len(t)==1 and len(n)>0
        v=float(t.score.iloc[0]);z=n.score.to_numpy();q=float(np.mean((v>z)+.5*(v==z)))
        b.append(dict(protocol=p,attack=k,request=i,method=m,target_score=v,test_mean=z.mean(),signed_concordance=q,gap=abs(q-.5),n_test=len(z),interpretation='true IN vs OUT' if m=='Original' else 'target-vs-test distinguishability; not true membership labels'))
    b=pd.DataFrame(b)
    for (p,k,m),g in b.groupby(['protocol','attack','method']):
        base=b[(b.protocol==p)&(b.attack==k)&(b.method=='Retrain-Full')].set_index('request')
        gg=g.set_index('request');assert set(gg.index)==set(base.index)
        d.append(dict(protocol=p,attack=k,method=m,n_requests=len(g),mean_target_score=g.target_score.mean(),mean_test_score=g.test_mean.mean(),mean_signed_concordance=g.signed_concordance.mean(),mean_gap=g.gap.mean(),mean_abs_target_score_to_retrain=np.abs(gg.target_score-base.target_score).mean()))
    for (p,k),g in sc[sc.method=='Original'].groupby(['protocol','attack']):
        # Original is one shared model. Deduplicate its repeated test scores.
        check=g.groupby(['role','patient']).score.agg(['min','max'])
        assert (check['max']-check['min']).max()<1e-8
        u=g.groupby(['role','patient'],as_index=False).score.mean()
        ins=u[u.role=='target'].score.to_numpy(); outs=u[u.role=='test'].score.to_numpy()
        orig=b[(b.protocol==p)&(b.attack==k)&(b.method=='Original')].set_index('request');ret=b[(b.protocol==p)&(b.attack==k)&(b.method=='Retrain-Full')].set_index('request')
        x=orig.target_score; y=ret.target_score.reindex(x.index)
        e.append(dict(protocol=p,attack=k,original_true_members_vs_test_auc=c.auc(ins,outs),n_true_members=len(ins),n_true_nonmembers=len(outs),original_vs_retrain_same_patient_concordance=np.mean((x>y)+.5*(x==y)),original_mean=ins.mean(),test_mean=outs.mean(),retrain_target_mean=y.mean(),min_empirical_nonzero_fpr=1/len(outs)))
    return pd.DataFrame(a),b,pd.DataFrame(d),pd.DataFrame(e),sc

def main(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    c.init();plan=r.plan();ns=c.names();manifest=c.manifest();ids=plan['targets']+plan['controls'];
    val=c.CachedNPZDataset(str(c.DATA/'validation'));anchor=c.cap(val,1000,42)
    test=c.CachedNPZDataset(str(c.DATA/'test'));groups=np.array([c.norm(Path(str(x)).name.split('-')[0]) for x in test.filename]);assert len(test)==10436 and len(np.unique(groups))==24
    assert not (set(groups)&set(map(c.norm,ns)))
    ty=np.asarray(c.mod.convert_labels(test.y,2),dtype=int)
    # Anonymized labels, shared within this audit only; no patient filenames exported.
    tests={f'test_{i:02d}':np.flatnonzero(groups==g) for i,g in enumerate(np.unique(groups)) if min(np.bincount(ty[groups==g],minlength=2))>=2}
    assert len(tests)>=2
    excluded=24-len(tests)
    def get(model,trainids):
        a=c.collect(model,anchor,True);assert valid(a)
        vals={}
        for i in trainids:
            ds=c.CachedNPZDataset(str(c.DATA/'train_split_by_patient'/ns[i]))
            try:o=c.collect(model,ds,True)
            finally:ds.close()
            if valid(o):vals[i]=descriptor(o,a)
        z=c.collect(model,test,True);assert np.array_equal(z['y'],ty)
        for key,index in tests.items():vals[key]=descriptor({k:v[index] for k,v in z.items()},a)
        return vals
    ref={};member={};checkpoints=[]
    for pair in plan['pairs']:
        j=pair['pair']
        for side in ('A','B'):
            w=r.WORK/('pair%d_%s'%(j,side));rec=json.loads((w/'complete.json').read_text());assert rec['plan']==plan
            ck=w/'shadow_meta_last.pth';model,_=c.load(ck);ref[j,side]=get(model,ids);member[j,side]=set(pair[side]);checkpoints.append(str(ck));del model;c.release();print('SHADOW DONE',j,side,flush=True)
    cal=[i for i in plan['controls'] if all(i in x for x in ref.values())];assert len(cal)>=12 and all(i in x for x in ref.values() for i in plan['targets'])
    shadow=[];clfs={}
    for protocol in PROTOCOLS:
        for attack,cols in ATTACKS.items():
            for j in JS:
                rest=[k for k in JS if k!=j];clf=fit_fold(ref,member,cal,rest,cols,protocol);clfs[protocol,attack,j]=clf
                for i in plan['targets']:
                    base=baseline(ref,member,i,rest)
                    for side in ('A','B'):
                        shadow.append(dict(protocol=protocol,attack=attack,pair=j,patient=i,member=int(i in member[j,side]),score=predict(clf,ref[j,side][i],base,cols,protocol)))
    scores=[];original=None
    for i in plan['targets']:
        for m,path in c.target_paths(manifest,i):
            if m=='Original':
                if original is None:
                    model,_=c.load(path);original=get(model,plan['targets']);del model;c.release()
                desc=original
            else:
                model,_=c.load(path);desc=get(model,[i]);del model;c.release()
            assert i in desc
            for protocol in PROTOCOLS:
                for attack,cols in ATTACKS.items():
                    for j in JS:
                        rest=[k for k in JS if k!=j];clf=clfs[protocol,attack,j]
                        for key in [i]+list(tests):
                            s=predict(clf,desc[key],baseline(ref,member,key,rest),cols,protocol)
                            scores.append(dict(protocol=protocol,attack=attack,request=i,method=m,role='target' if key==i else 'test',patient=str(key),fold=j,score=s))
            print('TARGET DONE',i,m,flush=True)
    a,b,d,e,sc=summarize(shadow,scores)
    pd.DataFrame(shadow).to_csv(out/'01_shadow_scores.csv',index=False);a.to_csv(out/'02_shadow_summary.csv',index=False);sc.to_csv(out/'03_patient_scores.csv',index=False);b.to_csv(out/'04_request_metrics.csv',index=False);d.to_csv(out/'05_target_summary.csv',index=False);e.to_csv(out/'06_transfer_validation.csv',index=False)
    (out/'00_config.json').write_text(json.dumps(dict(plan=plan,calibration=cal,reference_work=str(r.WORK),reference_checkpoints=checkpoints,manifest_sha256=hashlib.sha256((c.HERE/'manifest_candidates.csv').read_bytes()).hexdigest(),protocols=PROTOCOLS,attacks=list(ATTACKS),n_test_eligible=len(tests),n_test_excluded_insufficient_class=excluded,endpoint='fixed historical Last candidates; Original Best',notes='No target-dependent attack fitting, selection or orientation. Ensemble three leave-pair-out fits; controls only for fitting; target six and held-out test for transfer. Raw and centered both reported. Original IN vs test OUT is actual membership but between-patient confounded; other target vs test is distinguishability not actual membership. Reference training recipe/domain shift, few patients and reused evaluation cohort limit inference; no reliable low-FPR claim. Not a new independent attack family; re-audit of E02 descriptors.'),indent=2))
    val.close();test.close();print('COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--reference-work',required=True);args=ap.parse_args();r.WORK=Path(args.reference_work).resolve();main(args.out)
