"""Train and compare fixed-x2 models on aligned D1 pairs prepared by pilot_sr."""
import argparse
from update_guard import UpdateGuard
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv3d(1,24,3,padding=1),nn.ReLU(),
                                    nn.Conv3d(24,24,3,padding=1),nn.ReLU(),
                                    nn.Conv3d(24,1,3,padding=1))

    def forward(self, patch):
        base = F.interpolate(patch,scale_factor=2,mode='trilinear',align_corners=False)
        return base + self.detail(base)


def load_pairs(paths, subjects):
    pairs = []
    for path in paths:
        meta = json.loads((path/'run.json').read_text())
        subject = Path(meta['source']).name.split('-')[0]
        if subject in subjects:
            raise ValueError(f'Repeated subject: {subject}')
        subjects.add(subject)
        low, high = [nib.load(path/name) for name in ('lr.nii.gz','reference.nii.gz')]
        transform = np.diag([2.,2.,2.,1.]); transform[:3,3] = 0.5
        if tuple(2*n for n in low.shape)!=high.shape or not np.allclose(low.affine,high.affine@transform,atol=1e-4,rtol=0):
            raise ValueError(f'Misaligned x2 pair: {subject}')
        pairs.append(tuple(np.asarray(img.dataobj).T for img in (low,high)))
    return pairs


def sample(pair, generator, position=None):
    lr, ref = pair
    start=[generator.integers(max(0,n//2-20),min(n-16,n//2+4)+1) for n in lr.shape]
    if position is not None:
        start=position
    patch=lr[tuple(slice(s,s+16) for s in start)]
    target=ref[tuple(slice(2*s,2*s+32) for s in start)]
    flat=torch.from_numpy(generator.choice(32**3,2048,replace=False)).cuda()
    coords=torch.stack((flat//1024,flat//32%32,flat%32),-1)
    return (torch.from_numpy(patch.copy())[None,None].cuda(), flat,
            (2*(coords.float()+0.5)/32-1)[None],torch.from_numpy(target.copy()).cuda().flatten()[flat])


def predictions(net, kind, batch):
    patch,flat,coords,target=batch
    if kind=='arssr':
        return net(patch,coords).flatten()
    dense=net(patch) if kind=='cnn' else F.interpolate(patch,scale_factor=2,mode='trilinear',align_corners=False)
    return dense.flatten()[flat]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for role in ('train','val'):
        parser.add_argument('--'+role,nargs='+',required=True,type=Path)
    parser.add_argument('--steps',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.steps<1:
        parser.error('steps must be positive')
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'third_party/ArSSR'))
    from model import ArSSR
    subjects=set()
    train=load_pairs(args.train,subjects)
    val=load_pairs(args.val,subjects)
    fixed=np.random.default_rng(args.seed+1)
    batches=[sample(pair,fixed) for pair in val]
    out=root/'data/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_e1_dev')
    out.mkdir()
    scores={}
    for kind in ('trilinear','cnn','arssr'):
        torch.manual_seed(args.seed)
        rng=np.random.default_rng(args.seed)
        net=None
        losses=[]
        if kind!='trilinear':
            net=(ResidualCNN() if kind=='cnn' else ArSSR('ResCNN',128,4,256)).cuda()
            opt=torch.optim.Adam(net.parameters(),lr=1e-4)
            guard=UpdateGuard()
            for _ in range(args.steps):
                batch=sample(train[rng.integers(len(train))],rng)
                loss=F.l1_loss(predictions(net,kind,batch),batch[-1])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                guard.step(opt)
                losses.append(loss.item())
            net.eval()
            torch.save(net.state_dict(),out/(kind+'.pt'))
        with torch.inference_mode():
            errors=[F.l1_loss(predictions(net,kind,b),b[-1]).item() for b in batches]
        if not np.isfinite(errors+losses).all():
            raise ValueError('Nonfinite result')
        scores[kind]=dict(train_l1=losses,val_patch_mae=errors)
    report=dict(status='development_patch_only',train=list(map(str,args.train)),val=list(map(str,args.val)),
                steps=args.steps,seed=args.seed,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scores=scores)
    (out/'run.json').write_text(json.dumps(report,indent=2))
    print(out, scores)


if __name__=='__main__':
    main()
