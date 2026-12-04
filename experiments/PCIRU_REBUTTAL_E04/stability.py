#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, ast, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import common as c
import sensitivity as s
HERE=Path(__file__).resolve().parent
VARIANTS={'Full':(1,1),'NoPCGrad':(0,1),'NoFisher_L2':(1,0)}

def patch(out,source=None):
    source=source or c.ROOT/'unlearning2_ablation_nonv2.py'
    raw=source.read_bytes(); t=raw.decode('utf-8-sig')
    def rep(a,b,n=1):
        nonlocal t
        if t.count(a)!=n:raise RuntimeError('Audited source mismatch: '+a[:120]+' count='+str(t.count(a)))
        t=t.replace(a,b)
    rep('import torch\n','import torch\nimport instrumentation as e04\n')
    rep('    bestsavename = f"./log1/{exp_name}_best.pth"','    bestsavename = os.path.join(os.environ["REBUTTAL_SAVE_DIR"], f"{exp_name}_best.pth")')
    rep('    lastname = f"./log1/{exp_name}_last.pth"','    lastname = os.path.join(os.environ["REBUTTAL_SAVE_DIR"], f"{exp_name}_last.pth")')
    rep('def step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm: float = 1.0):','def step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm: float = 1.0, e04_sample=False):')
    rep('    grads = pcgrad_apply(grads_f, grads_r, params)\n','    grads = pcgrad_apply(grads_f, grads_r, params)\n    if e04_sample:\n        e04.record(grads_f, grads_r, params, grads)\n')
    rep('    # --- 表示层 hook（默认：中间层 + 最后一层 encoder） ---','    e04_fref = e04.reference(model, init_params, fisher, use_fisher_anchor)\n    # --- 表示层 hook（默认：中间层 + 最后一层 encoder） ---')
    rep('step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm=1.0)','step_with_pcgrad(model, optimizer, loss_forget_total, loss_repair_total, clip_norm=1.0, e04_sample=(global_step % 20 == 0))')
    rep('                    else:\n                        optimizer.zero_grad(set_to_none=True)\n                        loss.backward()', '''                    else:
                        if do_repair and global_step % 20 == 0:
                            e04_params = [p for p in model.parameters() if p.requires_grad]
                            e04_f = lam_forget * loss_forget + lam_anchor * anchor + lam_rep_forget * loss_rep_forget
                            e04_r = lam_ce * loss_ce + lam_kd * loss_kd + lam_rep_retain * loss_rep_retain
                            e04_gf = torch.autograd.grad(e04_f, e04_params, retain_graph=True, allow_unused=True)
                            e04_gr = torch.autograd.grad(e04_r, e04_params, retain_graph=True, allow_unused=True)
                            e04.record(e04_gf, e04_gr, e04_params)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()''')
    rep('            # 训练更新阶段结束，记录 train-only 耗时。','            e04.epoch_record(epoch+1, global_step, model, init_params, e04_fref)\n            # 训练更新阶段结束，记录 train-only 耗时。')
    rep('    _, acc_retain, f1_retain = evaluate(model, retain_dataloader, weights, class_num, device)\n','    e04_retain_loss, acc_retain, f1_retain = evaluate(model, retain_dataloader, weights, class_num, device)\n',2)
    # 前一替换的字符串也匹配 epoch 内行，但保留了原缩进。
    rep('    print(f"[Before] retain_acc=', '    e04.write("retain_eval.jsonl", dict(epoch=0,retain_loss=e04_retain_loss,retain_f1=f1_retain,mia_auc=mia_before))\n    print(f"[Before] retain_acc=')
    rep('            tab_now = confidence_table(retain_conf, forget_conf, test_conf)','            tab_now = confidence_table(retain_conf, forget_conf, test_conf)\n            e04.write("retain_eval.jsonl", dict(epoch=epoch+1,retain_loss=e04_retain_loss,retain_f1=f1_retain,mia_auc=mia_now))')
    script=out/'unlearning_stability_copy.py'; ast.parse(t,feature_version=(3,8));script.write_text(t,encoding='utf8');return script,hashlib.sha256(raw).hexdigest()

def config_env(work,idx,name,smoke,ref):
    pc,fi=VARIANTS[name];env={k:v for k,v in os.environ.items() if not k.startswith(('UNLEARN_','REBUTTAL_','E04_'))}
    env.update(PYTHONPATH=str(HERE)+os.pathsep+str(c.ROOT)+os.pathsep+env.get('PYTHONPATH',''),DATA_ROOT=str(c.DATA),BASE_MODEL_PATH=str(c.BASE),REBUTTAL_SAVE_DIR=str(work),E04_FISHER_REF=str(ref),E04_VARIANT=name,UNLEARN_RUN_NAME='idx%d_%s'%(idx,name),UNLEARN_METHOD=name,UNLEARN_FORGET_INDEX=str(idx),UNLEARN_EPOCHS='2' if smoke else '150',UNLEARN_LR='2e-5',UNLEARN_BATCH_SIZE='2',UNLEARN_EVAL_BATCH_SIZE='16',UNLEARN_EVAL_SAMPLE_CAP='1000',UNLEARN_NUM_WORKERS='0',UNLEARN_PIN_MEMORY='0',UNLEARN_MIA_MAX_SAMPLES='1000',UNLEARN_CONF_MAX_SAMPLES='1000',UNLEARN_RETAIN_FLOOR='0.80',UNLEARN_TARGET_MIA='0.52',UNLEARN_EVAL_EVERY='2',UNLEARN_USE_LORA='1',UNLEARN_USE_REPAIR='1',UNLEARN_USE_PCGRAD=str(pc),UNLEARN_USE_FISHER=str(fi),UNLEARN_FISHER_BATCHES='10',UNLEARN_TRAIN_PROJ_HEAD='0',UNLEARN_USE_REP_HOOKS='0',UNLEARN_LAM_REP_RETAIN='0',UNLEARN_LAM_REP_FORGET='0',UNLEARN_K_FORGET='1',UNLEARN_K_FORGET_MAX='1',UNLEARN_K_FORGET_WARMUP='1',UNLEARN_FORGET_WARMUP_EPOCHS='2',UNLEARN_FORGET_REPEAT='1',UNLEARN_ADAPTIVE_K_FORGET='0',UNLEARN_LAM_NG='0',UNLEARN_LAM_CE='0.5',UNLEARN_LAM_KD='1.0',UNLEARN_LAM_ANCHOR='0.0001',UNLEARN_SAVE_CONF_PLOTS='0')
    return env

def summarize(out,rows,attacks,traj):
    d=pd.DataFrame(rows); a=pd.DataFrame(attacks); q=pd.concat(traj,ignore_index=True)
    d.to_csv(out/'01_endpoint_metrics.csv',index=False);a.to_csv(out/'02_patient_attacks.csv',index=False);q.to_csv(out/'03_epoch_trajectory.csv',index=False)
    common=[]
    for idx,group in q.groupby('forget_index'):
        if set(group.variant)!=set(VARIANTS):continue
        horizon=int(group.groupby('variant').epoch.max().min())
        for name,g in group.groupby('variant'):
            g=g[g.epoch<=horizon].sort_values('epoch');ev=g.dropna(subset=['retain_loss']);last=g.iloc[-1];n=g.n_grad_samples.sum()
            common.append(dict(forget_index=idx,variant=name,common_epoch=horizon,global_step=int(last.global_step),n_grad_samples=int(n),pre_conflict_rate=g.conflicts_pre.sum()/n if n else np.nan,post_conflict_rate=g.conflicts_post.sum()/n if n else np.nan,mean_pre_cos=g.cos_pre_sum.sum()/n if n else np.nan,mean_post_cos=g.cos_post_sum.sum()/n if n else np.nan,fisher_weighted_mse=last.fisher_weighted_mse,l2_mse=last.l2_mse,retain_loss_final=ev.retain_loss.iloc[-1],retain_loss_mean_abs_step_change=ev.retain_loss.diff().abs().mean(),retain_f1_final=ev.retain_f1.iloc[-1],mia_auc_final=ev.mia_auc.iloc[-1],last_eval_epoch=int(ev.epoch.iloc[-1])))
    if common:
        z=pd.DataFrame(common);z.to_csv(out/'04_common_horizon.csv',index=False);c.summary(z,['variant'],[x for x in z.select_dtypes(include=[np.number]).columns if x!='forget_index']).to_csv(out/'05_mechanism_summary.csv',index=False)
    c.summary(d,['variant'],[x for x in d.select_dtypes(include=[np.number]).columns if x!='forget_index']).to_csv(out/'06_endpoint_summary.csv',index=False)

def main(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False);script,h=patch(out);c.init();ns=c.names();m=c.manifest();t=c.CachedNPZDataset(str(c.DATA/'test'));groups=np.array([c.norm(Path(str(x)).name.split('-')[0]) for x in t.filename]);assert len(t)==10436 and len(np.unique(groups))==24
    (out/'00_config.json').write_text(json.dumps(dict(patients=args.patients,variants=VARIANTS,source_sha256=h,patch_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),seed=42,epochs=2 if args.smoke else 150,endpoint='Last',sample='joint repair steps with global_step divisible by 20',notes='NoFisher_L2 retains original ordinary L2 anchor; diagnostic Fisher frozen from same patient Full run. Original early stopping retained; common horizon reported separately. Retain eval loss is original capped weighted focal loss; timing includes instrumentation.',data_root=str(c.DATA),base=str(c.BASE)),indent=2))
    rows=[];attacks=[];traj=[]
    for idx in args.patients:
        assert idx in c.TARGETS;f=c.CachedNPZDataset(str(c.DATA/'train_split_by_patient'/ns[idx]));r=c.CachedTrainDataset(str(c.DATA/'train_split_by_patient'),ns[idx],include=False);rsmall=c.cap(r,1000,42+idx*100+23);fy=np.array(c.mod.convert_labels(f.y,2));ty=np.array(c.mod.convert_labels(t.y,2));pp=c.patient_plan(fy,ty,groups,20260724);mp=c.matching_plan(fy,ty,20260724)
        paths=dict(c.target_paths(m,idx));model,_=c.load(paths['Retrain-Full']);ref={k:c.collect(model,ds) for k,ds in [('forget',f),('retain',rsmall),('test',t)]};del model;c.release()
        hist,_=s.eval_one(paths['PCIRU'],idx,ns,ref,f,rsmall,t,pp,mp,'Historical_last')
        fisher=out/('idx%d_fisher_reference.pth'%idx)
        for name in VARIANTS:
            work=out/('idx%d_%s'%(idx,name));work.mkdir();env=config_env(work,idx,name,args.smoke,fisher);(work/'settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith(('UNLEARN_','REBUTTAL_','E04_'))},indent=2));print('START',idx,name,flush=True);start=time.monotonic()
            with (work/'train.log').open('w') as log:subprocess.run([sys.executable,'-u',str(script)],cwd=str(c.ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            ck=work/('idx%d_%s_last.pth'%(idx,name));assert ck.is_file();row,p=s.eval_one(ck,idx,ns,ref,f,rsmall,t,pp,mp,name)
            g=pd.read_json(work/'mechanism.jsonl',lines=True);v=pd.read_json(work/'retain_eval.jsonl',lines=True);assert len(g)>0 and g.n_grad_samples.sum()>0 and len(v)>1 and g.epoch.is_unique and v.epoch.is_unique
            zero=dict(epoch=0,global_step=0,n_grad_samples=0,cos_pre_sum=0.,cos_post_sum=0.,conflicts_pre=0,conflicts_post=0,fisher_weighted_mse=0.,fisher_anchor_stat=0.,l2_mse=0.,fisher_weight_sum=g.fisher_weight_sum.iloc[0]);merged=pd.concat([pd.DataFrame([zero]),g],ignore_index=True).merge(v,on='epoch',how='left');merged['forget_index']=idx;merged['variant']=name;traj.append(merged)
            row.update(realized_epochs=int(g.epoch.max()),wall_seconds=time.monotonic()-start,full_historical_absmax=max(abs(row[k]-hist[k]) for k in ('retain_f1','forget_f1','test_f1','forget_js','forget_tv')) if name=='Full' else np.nan);rows.append(row);attacks.extend(p);summarize(out,rows,attacks,traj);print('DONE',idx,name,'epochs',g.epoch.max(),'samples',g.n_grad_samples.sum(), 'Full endpoint delta',row['full_historical_absmax'],flush=True)
        f.close();del r,rsmall,ref;c.release()
    print('COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--patients',type=int,nargs='+',default=[33,104,125]);p.add_argument('--smoke',action='store_true');main(p.parse_args())
