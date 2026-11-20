"""Paired last-ReLU diagnostic; never reads validation or test subjects."""
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'third_party/ArSSR')]
from short_e1 import pair,sample,F
from model import ArSSR
from update_guard import UpdateGuard


def main():
    parent=json.loads((ROOT/'data/runs/20261119T234448Z_short_e1/run.json').read_text())
    row=parent['train'][0]
    assert row['split']=='train'
    patch,_,coords,target=sample(pair(row['path_relative_to_data']),np.random.default_rng(901))
    assert target.abs().mean()>0
    out=ROOT/'data/runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_relu')
    out.mkdir()
    records=[]
    for bias in [None,0.1]:
        for seed in [42,137]:
            torch.manual_seed(seed)
            net=ArSSR('ResCNN',128,4,256).cuda()
            head=net.decoder.stage_two[-2]
            if bias is not None:
                with torch.no_grad(): head.bias.fill_(bias)
            before_relu=[]
            handle=head.register_forward_hook(lambda module,args,value:before_relu.append(value.detach()))
            opt=torch.optim.Adam(net.parameters(),lr=1e-4)
            guard=UpdateGuard()
            for step in range(1,9):
                before_relu.clear()
                opt.zero_grad(); predicted=net(patch,coords).flatten()
                predicted.retain_grad()
                loss=F.l1_loss(predicted,target);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)
                z=before_relu[0]
                entry=dict(seed=seed,bias=bias,step=step,loss=loss.item(),zmin=z.min().item(),zmax=z.max().item(),
                           positive=(predicted>0).float().mean().item(),grad=norm.item(),loss_grad_output=predicted.grad.norm().item())
                try: entry['delta']=guard.step(opt)
                except RuntimeError as exc:
                    if str(exc)!='3 consecutive zero parameter updates': raise
                    entry.update(delta=0,stopped=str(exc))
                records.append(entry)
                if step==1 or 'stopped' in entry: print(entry,flush=True)
                if 'stopped' in entry: break
            handle.remove()
    (out/'run.json').write_text(json.dumps(dict(subject=row,patch_seed=901,optimizer='Adam',lr=.0001,records=records),indent=2))
    print(out)


if __name__=='__main__':
    main()
