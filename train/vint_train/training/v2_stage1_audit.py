"""Read-only checks of the actual 3/10 training budgets and restorable checkpoints.

Run on CPU with CUDA_VISIBLE_DEVICES='' in a separate process after the trainer.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers.training_utils import EMAModel

from vint_train.data.simulation import file_sha256
from vint_train.models.weights import weights_sha256
from .v2_stage1 import OUT, MODELS, SUPPORTED, FINGERPRINT, make_settings
from .simulation_train import build_model, make_optimizer
from .simulation_checkpoint import restore_sim_checkpoint
from .v2_gpu import board


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text())


def verify_epoch(folder, number, provenance, metric):
    """Actually restore on CPU including optimizer, EMA and LR but take no steps."""
    path = folder/f'checkpoint_{number-1}.pth'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    spec = provenance['training_spec']
    cfg = saved['inference_config']
    # Resolve the same hyperparameters without trusting the schedule in the file.
    settings = make_settings(folder.name)
    for k in ('seed','epochs','warmup_epochs','lr','weight_decay','alpha','batch_size',
              'relation_batch_size','gradient_accumulation_steps','amp','amp_scaler','num_workers',
              'len_traj_pred','context_size','max_norm','goal_mask_prob'):
        require(spec[k]==settings[k]==cfg[k],k)
    require(cfg['train_subset']==1 and cfg['checkpoint_every']==1 and not cfg.get('pilot_only'), 'profile')
    require(cfg['goal_relation']['enabled']==(folder.name=='B3'),'relation head')
    require(cfg['spatial_bottleneck']['enabled']==(folder.name in ('A4','B3')),'spatial head')
    if folder.name in ('A4','B3'):
        spatial = spec['spatial_bottleneck']
        require(spatial==cfg['spatial_bottleneck'] and spatial['visitation_horizon_steps']==16
                and spatial['mode']=='bottleneck' and spatial['lambda_visitation']==.1,
                '4 s bottleneck settings')
    if folder.name=='B3':
        require(spec['spatial_bottleneck']['visitation_horizon_steps']==16 and spec['match_relation_tail']
                and spec['training_turn_sampling']['enabled'], 'B3 settings')
    model=build_model(cfg)
    ema=EMAModel(model=model, power=.75)
    opt=make_optimizer(model,cfg)
    warmup=torch.optim.lr_scheduler.LinearLR(opt,start_factor=.1,end_factor=1.,total_iters=1)
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=9)
    sched=torch.optim.lr_scheduler.SequentialLR(opt,[warmup,cosine],milestones=[1])
    scaler=torch.amp.GradScaler("cpu",**cfg['amp_scaler'])
    next_epoch, updates=restore_sim_checkpoint(saved,model,ema,opt,sched,scaler,spec,FINGERPRINT)
    require(next_epoch==number and updates==metric['successful_steps']==ema.optimization_step,'update count')
    expected=5e-5*.5*(1+math.cos(math.pi*(number-1)/9))
    require(sched.last_epoch==number and all(math.isclose(g['lr'],expected) for g in opt.param_groups)
            and math.isclose(metric['next_lr'],expected),'LR schedule')
    ema_hash=weights_sha256(ema.averaged_model)
    require(ema_hash==load(folder/f'val_{number}_panel.json')['weight_sha256'],'panel weights')
    if number==3:
        require(ema_hash==load(folder/f'val_{number}_full.json')['weight_sha256'],'full weights')
    return dict(file=path.name, sha256=file_sha256(path), ema_sha256=ema_hash,
                steps=updates, next_epoch=next_epoch+1,next_lr=expected,amp_scale=scaler.get_scale(),
                optimizer_states=len(opt.state),restored_on_cpu=True)


def check_run(name, count=3):
    folder=OUT/name
    p=load(folder/'provenance.json')
    require(p['common_initialization_verified'] and p['data_fingerprint']==FINGERPRINT, 'provenance')
    metrics=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines() if line.strip()]
    require([r['epoch'] for r in metrics[:count]]==list(range(count)),'missing epochs')
    train=[m['train'] for m in metrics[:count]]
    if count==3:
        require(len(metrics)==3 and not (folder/'checkpoint_3.pth').exists(), 'stop boundary')
    for m in train:
        require(m['action_samples']==333720 and m['windows']==20858 and
                m['updates']+m['amp_skips']+m['unsupervised_windows']==20858,'exposure')
        require(m['relation_samples']==(333720 if name=='B3' else 0), 'relations')
        require((m['updated_visitation_valid_samples'] > 0)==(name in ('A4','B3')), 'spatial supervision')
        if name=='B3':
            require(m['goal_relation_positive_count']==m['goal_relation_negative_count']==166860
                    and m['goal_relation_unknown_count']==0 and m['sampled_side_positives']=={'left':1170,'right':1170},
                    'draw protocol')
    result=dict(initial=p['initial_common_weights_sha256'],parameters=p['parameter_counts']['total'],
                train=train,checkpoints=[],steps=[],**board(folder/'gpu.csv',train))
    exposure=hashlib.sha256()
    visitation=hashlib.sha256()
    applied=hashlib.sha256()
    with (folder/'steps.jsonl').open() as stream:
        for i,m in enumerate(train):
            norms=[]
            sums,counts={},{}
            first_lr=None
            for j in range(1,m['windows']+1):
                step=json.loads(next(stream))
                require((step['epoch'],step['window'])==(i,j),'step ordering')
                den=step['window_denominators']
                lr=step['learning_rates']['vision']
                first_lr=lr if first_lr is None else first_lr
                require(first_lr==lr,'unexpected within-epoch lr change')
                exposure.update(json.dumps([den['action_samples'],den['action_count'],den['temporal_count'],lr]).encode())
                if name in ('A4','B3'):
                    visitation.update(bytes([den['visitation']]))
                applied.update(bytes([step['did_update']]))
                if not step['did_update']:
                    continue
                norms.append(step['grad_norm_before_clip'])
                for key,v in step['losses'].items():
                    if v is not None and den[key]:
                        sums[key]=sums.get(key,0)+v*den[key]
                        counts[key]=counts.get(key,0)+den[key]
            require(len(norms)==m['updates'] and np.isfinite(norms).all(),'bad gradient log')
            result['steps'].append(dict(lr=first_lr,losses={k:v/counts[k] for k,v in sums.items()},
                     grad_p50_p95_max=np.percentile(norms,[50,95,100]).tolist(),
                     clipped_fraction=float(np.mean(np.array(norms)>1))))
            result['checkpoints'].append(verify_epoch(folder,i+1,p,metrics[i]))
        if count==3:
            require(not stream.readline(),'unexpected extra updates')
    result.update(exposure=exposure.hexdigest(),applied=applied.hexdigest())
    if name in ('A4','B3'):
        result.update(spatial_initial=p['initial_spatial_bottleneck_weights_sha256'],
                      visitation=visitation.hexdigest())
    if count==3:
        require(file_sha256(folder/'checkpoint_latest.pth')==result['checkpoints'][-1]['sha256']
                or weights_sha256_from_latest(folder)==result['checkpoints'][-1]['ema_sha256'],'latest checkpoint')
    return result


def weights_sha256_from_latest(folder):
    ckpt=torch.load(folder/'checkpoint_latest.pth',map_location='cpu',weights_only=False)
    model=build_model(ckpt['inference_config'])
    model.load_state_dict(ckpt['ema']['model'])
    require(ckpt['epoch']==2,'unexpected latest epoch')
    return weights_sha256(model)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUT,
                        help='Stage 1 output parent, including a --resume-root directory')
    parser.add_argument('--models',nargs='+',choices=SUPPORTED,default=MODELS)
    parser.add_argument('--count',type=int,choices=range(1,4),default=3)
    args=parser.parse_args()
    OUT=args.root.resolve()
    torch.set_num_threads(1)
    results={k:check_run(k,args.count) for k in args.models}
    checks={k:len({r[k] for r in results.values()})==1 for k in ['initial','exposure','applied']}
    if {'A4','B3'} <= results.keys():
        for k in ('spatial_initial','visitation'):
            checks[k]=bool(results['A4'][k]) and results['A4'][k]==results['B3'][k]
        checks['spatial_config']=(load(OUT/'A4/provenance.json')['training_spec']['spatial_bottleneck']
                                  ==load(OUT/'B3/provenance.json')['training_spec']['spatial_bottleneck'])
        checks['visitation_updates']=([m['updated_visitation_valid_samples'] for m in results['A4']['train']]
                                      ==[m['updated_visitation_valid_samples'] for m in results['B3']['train']])
    path='audit.json' if set(results)==set(MODELS) and args.count==3 else f"audit_{'_'.join(results)}_{args.count}.json"
    (OUT/path).write_text(json.dumps(dict(checks=checks,runs=results),allow_nan=False,indent=2))
    print(path,checks)
