"""Paired x2 sampling experiment, locked development cohort and fixed validation grids."""
import csv
import argparse
from update_guard import UpdateGuard
import hashlib
import json
from datetime import datetime,timezone
import sys
import numpy as np
import torch
from short_e1 import ROOT,pair,ResidualCNN,sample,predictions,F,infer
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicate',type=int,choices=(42,137))
    parser.add_argument('--bounded-followup',action='store_true',help='Seed 137: broad CNN and bias-0.1 ArSSR, 768 updates')
    parser.add_argument('--seed42-head',choices=('official','bias01'),help='Matched 768-step broad ArSSR comparison')
    args=parser.parse_args()
    seed=args.replicate
    if args.seed42_head:
        if seed!=42: parser.error('--seed42-head requires --replicate 42')
        args.bounded_followup=True
    elif args.bounded_followup and seed!=137: parser.error('follow-up requires --replicate 137')
    reuse=seed==42 and not args.seed42_head
    parent=ROOT/'data/runs/20261119T234448Z_short_e1'
    meta=json.loads((parent/'run.json').read_text())
    split=ROOT/'data/processed/IXI/split_v1.csv'
    assert hashlib.sha256(split.read_bytes()).hexdigest()==meta['split_sha256']
    actual={r['subject']:r for r in csv.DictReader(split.open())}
    for role in ('train','val'):
        assert all(r==actual[r['subject']] and r['split']==role for r in meta[role])
    out=ROOT/'data/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_sampling')+(f'_seed{seed}' if seed else ''))
    if args.bounded_followup: out=out.with_name(out.name+'_followup')
    if args.seed42_head: out=out.with_name(out.name+'_'+args.seed42_head)
    out.mkdir()
    if seed is not None:
        initial={r['subject'] for r in meta['val']}
        for site in sorted({r['site'] for r in meta['val']}):
            pool=[r for r in actual.values() if r['site']==site and r['split']=='val' and r['subject'] not in initial]
            meta['val'].extend(sorted(pool,key=lambda r:hashlib.sha256(('replication-v1:'+r['subject']).encode()).digest())[:2])
        (out/'plan.json').write_text(json.dumps(dict(seed=seed,validation=meta['val'],previous=sorted(initial),
            train=meta['train'],steps=768 if args.bounded_followup else 384,old_weights='20261119T235939Z_sampling' if reuse else None,
            primary=('Paired ArSSR visual review, 768 steps: '+args.seed42_head) if args.seed42_head else ('Broad CNN and last-bias-0.1 ArSSR, checkpoints 384/768' if args.bounded_followup else 'ArSSR foreground and CNN full: paired broad minus center on six new subjects, separately per seed')),indent=2))
    sys.path.insert(0,str(ROOT/'third_party/ArSSR'))
    from model import ArSSR
    validation=[]
    for row in meta['val']:
        lr,ref=pair(row['path_relative_to_data'])
        threshold=.1*np.percentile(ref[ref>0],99)
        labels,_=ndimage.label(ref>threshold)
        mask=ndimage.binary_fill_holes(labels==np.bincount(labels.ravel())[1:].argmax()+1)
        validation.append((row['subject'],lr,ref,mask))
    rows=[]; coverage=[]; history=[]
    for kind,arm in [('trilinear','control')]+[(k,a) for k in ('cnn','arssr') for a in ('center','broad')]:
        if args.bounded_followup and arm!='broad': continue
        if args.seed42_head and kind!='arssr': continue
        base_seed=seed or 42
        torch.manual_seed(base_seed); rng=np.random.default_rng(base_seed+1); loc=np.random.default_rng(base_seed+2)
        if kind!='trilinear':
            net=(ResidualCNN() if kind=='cnn' else ArSSR('ResCNN',128,4,256)).cuda()
            if args.bounded_followup and kind=='arssr' and args.seed42_head!='official':
                with torch.no_grad(): net.decoder.stage_two[-2].bias.fill_(0.1)
            opt=torch.optim.Adam(net.parameters(),lr=1e-4)
            guard=UpdateGuard()
        for epoch in range(1 if kind=='trilinear' else (8 if args.bounded_followup else 4)):
            steps=0 if kind=='trilinear' else (epoch+1)*96
            if kind!='trilinear':
                if reuse and epoch!=3: continue
                net.train()
                for order in ([] if reuse else rng.permutation(len(meta['train']))):
                    row=meta['train'][order]; arrays=pair(row['path_relative_to_data']); lr=arrays[0]
                    threshold=.1*np.percentile(lr[lr>0],99)
                    for idx in range(8):
                        pos=None
                        if arm=='broad':
                            for attempt in range(64):
                                pos=[int(loc.integers(0,n-15)) for n in lr.shape]
                                block=lr[tuple(slice(s,s+16) for s in pos)]
                                if idx%4==0 or (block>threshold).mean()>=.25: break
                            coverage.append([kind,epoch,row['subject'],*pos,float((block>threshold).mean())])
                        batch=sample(arrays,rng,pos)
                        loss=F.l1_loss(predictions(net,kind,batch),batch[-1])
                        opt.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                        guard.step(opt);history.append([kind,arm,loss.item()])
                if epoch not in ((3,7) if args.bounded_followup else (0,3)): continue
                if args.seed42_head and epoch!=7: continue
                if seed is not None and not args.bounded_followup and epoch!=3: continue
                net.eval(); weights=out/f'{kind}_{arm}_{steps}.pt'
                if reuse:
                    weights=out.parent/'20261119T235939Z_sampling'/weights.name
                    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
                else: torch.save(net.state_dict(),weights)
            for subject,lr,ref,mask in validation:
                tensor=torch.from_numpy(np.ascontiguousarray(lr))[None,None].cuda()
                with torch.inference_mode():
                    if kind=='arssr': pred=infer(tensor,ref.shape,32768,weights)
                    else:
                        base=F.interpolate(tensor,scale_factor=2,mode='trilinear',align_corners=False)
                        if kind=='trilinear': pred=base[0,0].cpu().numpy()
                        else:
                            slabs=[]
                            for s in range(0,ref.shape[0],12):
                                end=min(s+12,ref.shape[0]); lo=max(0,s-3)
                                tile=base[:,:,lo:end+3]
                                slabs.append((tile+net.detail(tile))[0,0,s-lo:end-lo].cpu().numpy())
                            pred=np.concatenate(slabs)
                err=np.abs(pred-ref)
                assert np.isfinite(err).all()
                if args.seed42_head:
                    np.savez_compressed(out/f'{subject}_slice.npz',ref=ref[ref.shape[0]//2],sr=pred[ref.shape[0]//2])
                rows.append(dict(subject=subject,model=kind,sampling=arm,steps=steps,full=err.mean(),foreground=err[mask].mean(),outside=err[~mask].mean(),fraction=mask.mean()))
                if seed is None and steps in (0,384):
                    plane=ref.shape[0]//2
                    fig,axs=plt.subplots(1,3,figsize=(8,3))
                    for ax,img,title,limit in zip(axs,[ref[plane],pred[plane],err[plane]],['Reference',kind,'Absolute error'],[1,1,.15]):
                        ax.imshow(img.T,cmap='gray' if title!='Absolute error' else 'inferno',vmin=0,vmax=limit,origin='lower');ax.set_title(title);ax.axis('off')
                    fig.tight_layout();fig.savefig(out/f'{subject}_{kind}_{arm}.png');plt.close(fig)
            print(kind,arm,steps,flush=True)
    with (out/'validation.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (out/'run.json').write_text(json.dumps(dict(parent=parent.name,coverage=coverage,train_l1=history,
        split_sha256=meta['split_sha256'],script_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())))
    print(out)


if __name__=='__main__':
    main()
