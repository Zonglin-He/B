"""Re-evaluate the two local-baseline rows under the historical shortcut runner's settings."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
up=ROOT/'outputs/mlmp_comparison/upstream'
sys.path.insert(0,str(up))
from adapt import METHOD_CLASSES
from utils.misc import set_global_seeds
from trace_ovss.configs import best_config, VISION_OUTPUTS
from trace_ovss.data import prepare_data
from trace_ovss.evaluation import SegmentationMetrics

p=argparse.ArgumentParser()
p.add_argument('dataset',choices=['coco_cd','waterbirds_seg'])
p.add_argument('name',choices=['noadapt',*METHOD_CLASSES])
p.add_argument('--backend',choices=['opencv','pillow'],default='opencv')
p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
args=p.parse_args()
torch.set_num_threads(2)
cfg=best_config(args.dataset,OUT/'historical_data')
cfg['resize_backend']=args.backend
# From the historical run_extra_baselines_shortcut.py and best_clean.DATASETS.
bs={'coco_cd':4,'waterbirds_seg':2}[args.dataset]
cfg['batch_size']=bs
loader,v=prepare_data(cfg,workers=0)
ds=loader.dataset
expected={'coco_cd':500,'waterbirds_seg':5322}[args.dataset]
assert len(ds)==expected
from torch.utils.data import DataLoader
from trace_ovss.data.datasets import trace_collate
dest=OUT/f'baseline_{args.backend}'/args.dataset/args.name
dest.mkdir(parents=True,exist_ok=True)
for seed in args.seeds:
    summary=dest/f'seed{seed}.json'
    if summary.exists():
        continue
    set_global_seeds(seed)
    opts=dict(ovss_type='naclip',ovss_backbone='ViT-L/14',lr=0.001,classes=v.classes,device='cuda')
    method='tent' if args.name=='noadapt' else args.name
    if method!='watt':
        opts['steps']=10
    if method in ('mlmp','watt'):
        opts['prompt_dir']=str(up/'prompts.yaml')
    if method=='mlmp':
        opts.update(vision_outputs=VISION_OUTPUTS,alpha_cls=1.)
    if method=='watt':
        opts.update(watt_l=2,watt_m=5)
    adapter=METHOD_CLASSES[method](**opts)
    batches=DataLoader(ds,batch_size=bs,shuffle=True,num_workers=2,collate_fn=trace_collate)
    metrics=SegmentationMetrics(len(v.classes))
    n=0
    started=time.perf_counter()
    for data in batches:
        x=data['img_patches'].cuda()
        adapter.reset()
        if args.name!='noadapt':
            losses=adapter.adapt(x)
            if not np.isfinite(losses).all():
                raise RuntimeError('Nonfinite adaptation trajectory')
        preds=adapter.evaluate(x)
        for logits,gt in zip(preds,data['gt']):
            metrics.update(logits.softmax(0).argmax(0),gt[0])
        n+=len(data['gt'])
        if n%400==0: print(args.dataset, args.name, seed, n,flush=True)
    assert n==expected
    result=dict(dataset=args.dataset,method=args.name,seed=seed,images=n,batch_size=bs,
                steps=(0 if args.name=='noadapt' else
                       adapter.l * adapter.m * len(adapter.prompt_templates) if args.name=='watt' else 10),
                lr=0.001,
                preprocessing=args.backend, duration=time.perf_counter()-started,
                scores=metrics.compute())
    temp=summary.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(summary)
    print(result,flush=True)
    del adapter
