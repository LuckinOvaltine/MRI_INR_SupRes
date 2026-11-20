"""Exercise one real IXI patch, gradients and checkpoint reload; no validation claim."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'third_party/ArSSR'))
    from model import ArSSR
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 3*1024**3:
        raise RuntimeError('Select an available CUDA device')
    torch.manual_seed(42)
    parent = json.loads((args.pilot/'run.json').read_text())
    lr = np.ascontiguousarray(nib.load(args.pilot/'lr.nii.gz').get_fdata(dtype=np.float32).T)
    ref = np.ascontiguousarray(nib.load(args.pilot/'reference.nii.gz').get_fdata(dtype=np.float32).T)
    if tuple(2*n for n in lr.shape) != ref.shape:
        raise ValueError('Expected aligned x2 pilot inputs')
    edge = 16
    start = tuple(n//2 - edge//2 for n in lr.shape)
    patch = torch.from_numpy(lr[tuple(slice(s,s+edge) for s in start)].copy())[None,None].cuda()
    label = torch.from_numpy(ref[tuple(slice(2*s,2*(s+edge)) for s in start)].copy()).cuda()
    side = edge*2
    flat = torch.randperm(side**3, device='cuda')[:2048]
    indices = torch.stack((flat//(side**2), flat//side%side, flat%side), dim=-1)
    coords = (2*(indices.float()+0.5)/side-1)[None]
    target = label.flatten()[flat]
    network = ArSSR('ResCNN',128,4,256).cuda()
    network.load_state_dict(torch.load(root/'data/weights/ArSSR/ArSSR_ResCNN.pkl',weights_only=True,map_location='cpu'))
    optimizer = torch.optim.Adam(network.parameters(),lr=1e-5)
    losses, norms = [], []
    network.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        predicted = network(patch,coords).flatten()
        loss = (predicted-target).abs().mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(network.parameters(),float('inf'),error_if_nonfinite=True)
        if not torch.isfinite(loss) or grad_norm <= 0:
            raise ValueError('Expected finite loss and nonzero gradients')
        optimizer.step()
        losses.append(loss.item()); norms.append(grad_norm.item())
    run = root/'data/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_train_smoke')
    run.mkdir(exist_ok=False)
    torch.save(network.state_dict(),run/'smoke_weights.pt')
    fresh = ArSSR('ResCNN',128,4,256).cuda().eval()
    fresh.load_state_dict(torch.load(run/'smoke_weights.pt',weights_only=True,map_location='cpu'))
    with torch.inference_mode():
        expected = network.eval()(patch,coords)
        torch.testing.assert_close(fresh(patch,coords), expected)
    info = dict(status='training_smoke_only',parent_pilot=parent['run_id'],seed=42,lr_patch=edge,
                queries=2048,optimizer='Adam',learning_rate=1e-5,loss='L1',losses=losses,grad_norms=norms,
                reload_checked=True,run_id=run.name)
    (run/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
