"""Bounded patch-level E2/E3 checks; same short-E1 subjects, no blind-test data."""
import argparse
import json
import sys
from pathlib import Path
from functools import lru_cache
import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import torch.nn.functional as F
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/ArSSR'))
from model import ArSSR


@lru_cache(maxsize=2)
def volume(path):
    return nib.load(ROOT/'data'/path).get_fdata(dtype=np.float32).T


def batch(row,seed,scale,domain):
    rng=np.random.default_rng(seed)
    vol=volume(row['path_relative_to_data'])
    n=int(16*scale)
    start=[int(m//2-n//2+rng.integers(-16,17)) for m in vol.shape]
    ref=vol[tuple(slice(s,s+n) for s in start)].copy()
    if domain=='D1':
        blur=torch.from_numpy(gaussian_filter(ref,0.4*scale))[None,None]
        lr=F.interpolate(blur,size=(16,)*3,mode='area')
    else:
        # Keep symmetric low frequencies, omit ambiguous Nyquist, then sample LR cell centers.
        freq=np.fft.fftfreq(n)*n
        fz,fy,fx=np.meshgrid(freq,freq,freq,indexing='ij',sparse=True)
        filt=(abs(fz)<8)&(abs(fy)<8)&(abs(fx)<8)
        phase=np.exp(2j*np.pi*(fz+fy+fx)*0.5/n)
        low=np.fft.ifftn(np.fft.fftn(ref)*filt*phase).real[::2,::2,::2]
        lr=torch.from_numpy(low.astype('float32'))[None,None]
    lo,hi=lr.min().item(),lr.max().item()
    assert hi>lo
    patch=((lr-lo)/(hi-lo)).cuda()
    ids=torch.tensor(rng.choice(n**3,2048,replace=False),device='cuda')
    coords=torch.stack((ids//(n*n),ids//n%n,ids%n),-1)
    return patch,(2*(coords.float()+0.5)/n-1)[None],torch.from_numpy((ref-lo)/(hi-lo)).cuda().flatten()[ids],ids,n


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parent',type=Path)
    parent=parser.parse_args().parent
    meta=json.loads((parent/'run.json').read_text())
    out=ROOT/'data/runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_scale_degradation')
    out.mkdir()
    records=[]
    for arm in ['multi','D1','D2']:
        torch.manual_seed(42)
        net=ArSSR('ResCNN',128,4,256).cuda()
        opt=torch.optim.Adam(net.parameters(),lr=1e-4)
        for step in range(96):
            scale=(1.5,2,3)[step%3] if arm=='multi' else 2
            patch,coords,target,_,_=batch(meta['train'][step//8],1000+step,scale,'D2' if arm=='D2' else 'D1')
            loss=F.l1_loss(net(patch,coords).flatten(),target)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
        torch.save(net.state_dict(),out/(arm+'.pt'))
        net.eval()
        with torch.inference_mode():
            for row in meta['val']:
                for scale,domain in ([(1.5,'D1'),(2,'D1'),(3,'D1')] if arm=='multi' else [(2,'D1'),(2,'D2')]):
                    patch,coords,target,ids,n=batch(row,12345,scale,domain)
                    vals=[F.l1_loss(pred,target).item() for pred in (net(patch,coords).flatten(),F.interpolate(patch,size=(n,)*3,mode='trilinear',align_corners=False).flatten()[ids])]
                    assert np.isfinite(vals).all()
                    records.append(dict(subject=row['subject'],arm=arm,scale=scale,domain=domain,model_mae=vals[0],interp_mae=vals[1]))
    (out/'run.json').write_text(json.dumps(dict(parent=str(parent),status='patch_smoke_only',steps=96,records=records),indent=2))
    print(out,flush=True)


if __name__=='__main__':
    main()
