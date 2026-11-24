"""Bounded D1 x2 E1; a checkpoint commits one full epoch and its validation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from short_e1 import ROOT, pair, sample, predictions, ResidualCNN, F, infer
from pilot_sr import save_volume
from update_guard import UpdateGuard


def atomic_save(obj,path):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['cnn','arssr'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--reconstruct',metavar='VALIDATION_SUBJECT')
    parser.add_argument('--checkpoint',choices=['best','latest'],default='best')
    args=parser.parse_args()
    out=ROOT/'data/runs'/('e1_resume_check_v1' if args.smoke else 'e1_formal_v1')/args.kind
    out.mkdir(parents=True,exist_ok=True)
    split=ROOT/'data/processed/IXI/split_v1.csv'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(split)=='576577235e2b8bb9267c0421f0f92665209ce258b6508c6f3d575f229e2b3063'
    rows=list(csv.DictReader(split.open()))
    def cohort(role,n):
        return [r for site in ('Guys','HH','IOP') for r in sorted(
            (r for r in rows if r['site']==site and r['split']==role),
            key=lambda r:hashlib.sha256(('formal-v1:'+r['subject']).encode()).digest())[:n]]
    train=cohort('train',1 if args.smoke else 32)
    locked=json.loads((ROOT/'data/runs/20261120T004934Z_sampling_seed137_followup/plan.json').read_text())
    val=locked['validation'][:1] if args.smoke else locked['validation']
    assert all(r in rows and r['split']=='val' for r in val)
    epochs,patches=(2,1) if args.smoke else (6,8)
    plan=dict(train=train,val=val,epochs=epochs,patches=patches,seed=42,kind=args.kind,
              criterion='minimum mean subject coarse foreground MAE, earliest tie',split=sha(split),
              source={p:sha(ROOT/'scripts'/p) for p in ['formal_e1.py','e1_x2.py','short_e1.py','pilot_sr.py','update_guard.py']},
              torch=torch.__version__,cuda=torch.version.cuda)
    manifest=out/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==plan
        if not(args.resume or args.reconstruct): raise RuntimeError('Existing run: use --resume')
    else: manifest.write_text(json.dumps(plan,indent=2))
    sys.path.insert(0,str(ROOT/'third_party/ArSSR'))
    from model import ArSSR
    torch.manual_seed(42)
    net=(ResidualCNN() if args.kind=='cnn' else ArSSR('ResCNN',128,4,256)).cuda()
    if args.kind=='arssr':
        with torch.no_grad(): net.decoder.stage_two[-2].bias.fill_(0.1)
    opt=torch.optim.Adam(net.parameters(),lr=.0001);guard=UpdateGuard()
    latest=out/'latest.pt'; history=[];best=float('inf')
    if args.resume and latest.exists() or args.reconstruct:
        path=out/(args.checkpoint+'.pt') if args.reconstruct else latest
        state=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];guard.streak=state['streak']
        print('Loaded',path.name,'epoch',len(history),flush=True)
    @torch.inference_mode()
    def predict(row):
        lr,ref=pair(row['path_relative_to_data'])
        tensor=torch.from_numpy(np.ascontiguousarray(lr))[None,None].cuda()
        if args.kind=='arssr':
            atomic_save(net.state_dict(),out/'inference_weights.pt')
            pred=infer(tensor,ref.shape,32768,out/'inference_weights.pt')
        else:
            base=F.interpolate(tensor,scale_factor=2,mode='trilinear',align_corners=False)
            chunks=[]
            for s in range(0,ref.shape[0],12):
                a=max(0,s-3);e=min(s+12,ref.shape[0]);tile=base[:,:,a:e+3]
                chunks.append((tile+net.detail(tile))[0,0,s-a:e-a].cpu().numpy())
            pred=np.concatenate(chunks)
        assert np.isfinite(pred).all()
        return pred,ref
    if args.reconstruct:
        row=next(r for r in val if r['subject']==args.reconstruct)
        net.eval();pred,_=predict(row);img=nib.load(ROOT/'data'/row['path_relative_to_data'])
        save_volume(out/f"{args.reconstruct}_epoch{len(history)}.nii.gz",pred.T,img.affine,img.header.get_xyzt_units())
        return
    for epoch in range(len(history),epochs):
        rng=np.random.default_rng(4300+epoch);loc=np.random.default_rng(4400+epoch)
        net.train()
        for i in rng.permutation(len(train)):
            arrays=pair(train[i]['path_relative_to_data']);lr=arrays[0]
            threshold=.1*np.percentile(lr[lr>0],99)
            for j in range(patches):
                for _ in range(64):
                    pos=[int(loc.integers(0,n-15)) for n in lr.shape]
                    if j%4==0 or (lr[tuple(slice(s,s+16) for s in pos)]>threshold).mean()>=.25: break
                batch=sample(arrays,rng,pos);opt.zero_grad()
                F.l1_loss(predictions(net,args.kind,batch),batch[-1]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                guard.step(opt)
        net.eval();metrics=[]
        for row in val:
            pred,ref=predict(row);err=np.abs(pred-ref)
            labels,_=ndimage.label(ref>.1*np.percentile(ref[ref>0],99))
            mask=ndimage.binary_fill_holes(labels==np.bincount(labels.ravel())[1:].argmax()+1)
            metrics.append(dict(subject=row['subject'],full=float(err.mean()),foreground=float(err[mask].mean()),
                                outside=float(err[~mask].mean()),psnr=float(-10*np.log10(np.mean(err**2)))))
        score=float(np.mean([r['foreground'] for r in metrics]));improved=score<best
        best=min(score,best);history.append(metrics)
        state=dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,best=best,streak=guard.streak)
        if improved: atomic_save(state,out/'best.pt')
        atomic_save(state,latest)
        (out/'validation.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch+1}/{epochs} foreground MAE {score:.6f} best {best:.6f}',flush=True)
        if args.stop_after==epoch+1: break


if __name__=='__main__':
    main()
