#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PCIRU 权重敏感性：只改变实际源码中的 impairment 或整个 repair 权重。"""
import os,sys,json,hashlib,subprocess,time,re,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import common as c

# 以历史实现为基准，不是重新实现论文公式。
VARIANTS={'A_imp025':(.25,1.),'B_imp050':(.5,1.),'C_imp075':(.75,1.),'D_original':(1.,1.),'E_repair2':(1.,2.)}

def patch(out):
    source=c.ROOT/'unlearning2_ablation_nonv2.py';raw=source.read_bytes();s=raw.decode('utf-8-sig')
    changes={ '        lam_forget=1.0,\n        lam_ng=env_float': '        lam_forget=env_float("REBUTTAL_LAM_FORGET", 1.0),\n        lam_ng=env_float',
    '    bestsavename = f"./log1/{exp_name}_best.pth"':'    bestsavename = os.path.join(os.environ["REBUTTAL_SAVE_DIR"], f"{exp_name}_best.pth")',
    '    lastname = f"./log1/{exp_name}_last.pth"':'    lastname = os.path.join(os.environ["REBUTTAL_SAVE_DIR"], f"{exp_name}_last.pth")'}
    for a,b in changes.items():
        if s.count(a)!=1:raise RuntimeError('Source differs from audited version; refusing patch: '+a)
        s=s.replace(a,b)
    script=out/'unlearning_sensitivity_copy.py';compile(s,str(script),'exec');script.write_text(s,encoding='utf8');return script,hashlib.sha256(raw).hexdigest(),hashlib.sha256(script.read_bytes()).hexdigest()

def eval_one(path,idx,ns,ref,f,r,t,pp,mp,variant):
    model,cnt=c.load(path);assert cnt['lora_params']==17424 and cnt['deployed_params']==2161939
    obs={'forget':c.collect(model,f),'retain':c.collect(model,r),'test':c.collect(model,t)};del model;c.release();row=dict(forget_index=idx,variant=variant,checkpoint=str(path),lora_ratio_pct=cnt['lora_ratio_pct'])
    for split,a in obs.items():
        row.update({split+'_'+k:v for k,v in c.compare(a,ref[split]).items()});row[split+'_f1']=f1_score(a['y'],a['p'].argmax(1),labels=[0,1],average='macro',zero_division=0)
    for k in c.SCORES:
        a=obs['forget'][k];b=obs['test'][k];row[k+'_raw_auc']=c.auc(a,b);row[k+'_raw_gap']=abs(row[k+'_raw_auc']-.5);v=np.array([c.auc(a[x],b[y]) for x,y in mp]);row[k+'_matched_auc']=v.mean();row[k+'_matched_gap']=np.abs(v-.5).mean()
    rows=[]
    for k in c.SCORES:
        for n,pl in pp.items():
            for agg in ('mean','median','max'):
                rows.append(dict(forget_index=idx,variant=variant,score=k,n_recordings=n,aggregation=agg,**c.patient_metric(obs['forget'][k],obs['test'][k],pl,agg)))
    return row,rows

def main(a):
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);script,orig_hash,patch_hash=patch(out);c.init();ns=c.names();m=c.manifest();t=c.CachedNPZDataset(str(c.DATA/'test'));groups=np.array([c.norm(Path(str(x)).name.split('-')[0]) for x in t.filename]);assert len(t)==10436 and len(np.unique(groups))==24
    config=dict(patients=a.patients,variants=VARIANTS,max_epochs=(2 if a.smoke else 150),smoke=a.smoke,early_stopping='original retain floor and signed MIA rule retained; realized budget may differ',endpoint='last, no selection by new attacks',source_sha256=orig_hash,patched_sha256=patch_hash,base=str(c.BASE),data_root=str(c.DATA),notes='actual implementation uniform_kl uses KL(uniform||student), T_forget=5; repair CE=.5, KD=1; E doubles both. This is an implementation sensitivity study, not a replacement for submitted table.')
    (out/'00_config.json').write_text(json.dumps(config,indent=2));rows=[];pr=[]
    for idx in a.patients:
        assert idx in c.TARGETS;f=c.CachedNPZDataset(str(c.DATA/'train_split_by_patient'/ns[idx]));r=c.CachedTrainDataset(str(c.DATA/'train_split_by_patient'),ns[idx],include=False);rsmall=c.cap(r,1000,42+idx*100+23);fy=np.array(c.mod.convert_labels(f.y,2));ty=np.array(c.mod.convert_labels(t.y,2));pp=c.patient_plan(fy,ty,groups,20260724);mp=c.matching_plan(fy,ty,20260724)
        paths=dict(c.target_paths(m,idx));model,_=c.load(paths['Retrain-Full']);ref={'forget':c.collect(model,f),'retain':c.collect(model,rsmall),'test':c.collect(model,t)};del model;c.release()
        # Historical PCIRU is kept separate from newly rerun control D.
        row,p=eval_one(paths['PCIRU'],idx,ns,ref,f,rsmall,t,pp,mp,'Historical_last');rows.append(row);pr+=p
        for name,(imp,rep) in VARIANTS.items():
            if a.smoke and name!='D_original':continue
            work=out/('idx%d_%s'%(idx,name));work.mkdir();tag='idx%d_%s'%(idx,name)
            env={k:v for k,v in os.environ.items() if not k.startswith('UNLEARN_') and not k.startswith('REBUTTAL_')};env.update(PYTHONPATH=str(c.ROOT)+os.pathsep+env.get('PYTHONPATH',''),DATA_ROOT=str(c.DATA),BASE_MODEL_PATH=str(c.BASE),REBUTTAL_SAVE_DIR=str(work),REBUTTAL_LAM_FORGET=str(imp),UNLEARN_RUN_NAME=tag,UNLEARN_METHOD=name,UNLEARN_FORGET_INDEX=str(idx),UNLEARN_EPOCHS='2' if a.smoke else '150',UNLEARN_LR='2e-5',UNLEARN_BATCH_SIZE='2',UNLEARN_EVAL_BATCH_SIZE='16',UNLEARN_EVAL_SAMPLE_CAP='1000',UNLEARN_NUM_WORKERS='0',UNLEARN_PIN_MEMORY='0',UNLEARN_MIA_MAX_SAMPLES='1000',UNLEARN_CONF_MAX_SAMPLES='1000',UNLEARN_RETAIN_FLOOR='0.80',UNLEARN_TARGET_MIA='0.52',UNLEARN_EVAL_EVERY='2',UNLEARN_USE_LORA='1',UNLEARN_USE_REPAIR='1',UNLEARN_USE_PCGRAD='1',UNLEARN_USE_FISHER='1',UNLEARN_FISHER_BATCHES='10',UNLEARN_TRAIN_PROJ_HEAD='0',UNLEARN_USE_REP_HOOKS='0',UNLEARN_LAM_REP_RETAIN='0',UNLEARN_LAM_REP_FORGET='0',UNLEARN_K_FORGET='1',UNLEARN_K_FORGET_MAX='1',UNLEARN_K_FORGET_WARMUP='1',UNLEARN_FORGET_WARMUP_EPOCHS='2',UNLEARN_FORGET_REPEAT='1',UNLEARN_ADAPTIVE_K_FORGET='0',UNLEARN_LAM_NG='0',UNLEARN_LAM_CE=str(.5*rep),UNLEARN_LAM_KD=str(rep),UNLEARN_LAM_ANCHOR='0.0001',UNLEARN_SAVE_CONF_PLOTS='0')
            (work/'settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith(('UNLEARN_','REBUTTAL_'))},indent=2));print('START',idx,name,flush=True);start=time.monotonic()
            with (work/'train.log').open('w') as log:subprocess.run([sys.executable,'-u',str(script)],cwd=str(c.ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            ck=work/(tag+'_last.pth');assert ck.is_file();row,p=eval_one(ck,idx,ns,ref,f,rsmall,t,pp,mp,name);text=(work/'train.log').read_text(errors='replace');epochs=[int(x) for x in re.findall(r'\[Epoch (\d+)/\d+\]',text)];row.update(impair_weight=imp,repair_multiplier=rep,realized_epochs=max(epochs) if epochs else np.nan,wall_seconds=time.monotonic()-start);rows.append(row);pr+=p
            pd.DataFrame(rows).to_csv(out/'01_request_metrics.csv',index=False);pd.DataFrame(pr).to_csv(out/'02_patient_metrics.csv',index=False);print('DONE',idx,name,flush=True)
        f.close();del r,rsmall,ref;c.release()
    d=pd.DataFrame(rows);p=pd.DataFrame(pr);c.summary(d,['variant'],[x for x in d.select_dtypes(include=[np.number]).columns if x!='forget_index']).to_csv(out/'03_metrics_summary.csv',index=False);c.summary(p,['variant','score','n_recordings','aggregation'],['gap','concordance','mean_controls']).to_csv(out/'04_patient_summary.csv',index=False);print('COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--patients',type=int,nargs='+',default=[33,104,125]);ap.add_argument('--smoke',action='store_true');main(ap.parse_args())
