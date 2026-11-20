"""Fixed budget x2 development benchmark; never reads test images."""
import csv
import json
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import hashlib
import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from e1_x2 import ResidualCNN,sample,predictions,F
from pilot_sr import infer,preview
from update_guard import UpdateGuard

ROOT=Path(__file__).resolve().parents[1]


@lru_cache(maxsize=2)
def pair(path):
    img=nib.load(ROOT/'data'/path)
    raw=img.get_fdata(dtype=np.float32)
    ref=raw[tuple(slice(0,n-n%2) for n in raw.shape)]
    b=gaussian_filter(ref,0.8,mode='reflect')
    x,y,z=ref.shape
    lr=b.reshape(x//2,2,y//2,2,z//2,2).mean(axis=(1,3,5))
    low,high=lr.min(),lr.max()
    assert np.isfinite(ref).all() and high>low
    return ((lr-low)/(high-low)).T,((ref-low)/(high-low)).T


def main():
    split=ROOT/'data/processed/IXI/split_v1.csv'
    rows=list(csv.DictReader(split.open()))
    rng=np.random.default_rng(42)
    train=[]; val=[]
    for site in sorted({r['site'] for r in rows}):
        for role,count,dest in [('train',4,train),('val',1,val)]:
            pool=[r for r in rows if r['site']==site and r['split']==role]
            dest.extend(pool[i] for i in rng.choice(len(pool),count,replace=False))
    out=ROOT/'data/runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_short_e1')
    out.mkdir()
    sys.path.insert(0,str(ROOT/'third_party/ArSSR'))
    from model import ArSSR
    results=[]
    timings={}
    for kind in ['trilinear','cnn','arssr']:
        torch.manual_seed(42); rng=np.random.default_rng(43)
        start=time.monotonic()
        if kind!='trilinear':
            net=(ResidualCNN() if kind=='cnn' else ArSSR('ResCNN',128,4,256)).cuda()
            opt=torch.optim.Adam(net.parameters(),lr=1e-4)
            guard=UpdateGuard()
            losses=[]
            for order in rng.permutation(len(train)):
                arrays=pair(train[order]['path_relative_to_data'])
                for _ in range(8):
                    batch=sample(arrays,rng)
                    loss=F.l1_loss(predictions(net,kind,batch),batch[-1])
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                    guard.step(opt); losses.append(loss.item())
            net.eval(); torch.save(net.state_dict(),out/(kind+'.pt'))
            (out/(kind+'_loss.json')).write_text(json.dumps(losses))
        timings[kind]=time.monotonic()-start
        for row in val:
            lr,ref=pair(row['path_relative_to_data'])
            tensor=torch.from_numpy(np.ascontiguousarray(lr))[None,None].cuda()
            with torch.inference_mode():
                if kind=='arssr': pred=infer(tensor,ref.shape,32768,out/'arssr.pt')
                else:
                    base=F.interpolate(tensor,scale_factor=2,mode='trilinear',align_corners=False)
                    if kind=='trilinear': pred=base[0,0].cpu().numpy()
                    else:
                        slabs=[]
                        for s in range(0,ref.shape[0],12):
                            e=min(s+12,ref.shape[0]); a=max(0,s-3); b=min(ref.shape[0],e+3)
                            tile=base[:,:,a:b]
                            slabs.append((tile+net.detail(tile))[0,0,s-a:e-a].cpu().numpy())
                        pred=np.concatenate(slabs)
            delta=pred-ref
            assert np.isfinite(delta).all()
            results.append(dict(subject=row['subject'],site=row['site'],method=kind,
                                full_mae=float(np.abs(delta).mean()),psnr_unit_range=float(-10*np.log10(np.mean(delta**2))),
                                nrmse=float(np.sqrt(np.mean(delta**2)/np.mean(ref**2)))))
        print(kind,timings[kind],flush=True)
    with (out/'validation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    (out/'run.json').write_text(json.dumps(dict(train=train,val=val,steps=96,seed_selection=42,seed_sampling=43,
        split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),training_wall_seconds=timings,
        status='short_e1_validation_only',metrics='whole volume; PSNR dynamic range 1; no clipping',torch=torch.__version__),indent=2))
    print(out)


if __name__=='__main__':
    main()
