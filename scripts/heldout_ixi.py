"""Frozen IXI held-out evaluation. Resume at subject boundaries."""
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import ndimage
import torch

from formal_e2 import arrays
from formal_e3 import d2_pair, measure
from pilot_sr import ROOT, UPSTREAM, digest, infer
from short_e1 import F, ResidualCNN, pair

RUNS = ROOT/'data/runs'
OUT = RUNS/'blind_v1'
WEIGHTS = {key:RUNS/path for key,path in {
    'cnn':'e1_formal_v1/cnn/best.pt','d1':'e3_formal_v1/frozen_d1.pt',
    'multi':'e2_formal_v1/best.pt','d2':'e3_formal_v1/best.pt'}.items()}
ARMS = [('D1',1.5,['interp','multi']),('D1',2,['interp','cnn','d1','multi','d2']),
        ('D1',3,['interp','multi']),('D2',2,['interp','d1','d2'])]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def ssim(x,y):
    # Slabs with three-voxel halos keep all valid 7^3 windows, each exactly once.
    total = 0.
    count = 0
    for start in range(0,x.shape[0]-6,16):
        a,b = (v[start:start+22].astype(np.float64) for v in (x,y))
        def avg(v):
            return ndimage.uniform_filter(v,7)[3:-3,3:-3,3:-3]
        ma,mb = avg(a),avg(b)
        var = avg(a*a)+avg(b*b)-ma*ma-mb*mb
        cov = avg(a*b)-ma*mb
        score = ((2*ma*mb+.0001)*(2*cov+.0009))/((ma*ma+mb*mb+.0001)*(var+.0009))
        total += score.sum()
        count += score.size
    assert count==np.prod(np.array(x.shape)-6)
    return float(total/count)


def cnn_predict(net,base):
    chunks = []
    for start in range(0,base.shape[2],12):
        lo = max(0,start-3)
        end = min(start+12,base.shape[2])
        tile = base[:,:,lo:end+3]
        chunks.append((tile+net.detail(tile))[0,0,start-lo:end-lo].cpu().numpy())
    return np.concatenate(chunks)


@torch.inference_mode()
def evaluate(row,cnn):
    result = []
    for domain,scale,methods in ARMS:
        lr,ref = arrays(row,scale) if domain=='D1' else d2_pair(row['path_relative_to_data'])
        common = ref if domain=='D1' else pair(row['path_relative_to_data'])[1]
        gain = float(np.ptp(common)/np.ptp(ref))
        offset = float(common.min()-gain*ref.min())
        np.testing.assert_allclose(gain*ref+offset,common,atol=2e-6)
        labels,_ = ndimage.label(common>.1*np.percentile(common[common>0],99))
        mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
        x = torch.from_numpy(lr.copy()).cuda()[None,None]
        base = F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)
        for method in methods:
            if method=='interp':
                pred = base[0,0].cpu().numpy()
            elif method=='cnn':
                pred = cnn_predict(cnn,base)
            else:
                pred = infer(x,ref.shape,32768,WEIGHTS[method])
            pred = gain*pred+offset
            stats = measure(common,pred,mask)
            stats.update(outside=float(np.abs(common[~mask]-pred[~mask]).mean()),
                         nrmse=float(np.sqrt(np.mean((common-pred)**2)/np.mean(common**2))),
                         ssim=ssim(common,pred))
            result.append(dict(subject=row['subject'],site=row['site'],domain=domain,scale=scale,
                               method=method,**stats))
    return result


def validation_gate(rows):
    sources = {name:read(RUNS/path) for name,path in
        [('e1','e1_formal_v1/review/paired.csv'),('e2','e2_formal_v1/paired.csv'),('e3','e3_formal_v1/paired.csv')]}
    for r in rows:
        method = r['method']
        if method=='cnn':
            candidates = [p for p in sources['e1'] if p['method']=='cnn']
        elif method=='multi' or r['scale']!=2:
            name = 'arssr' if method=='multi' else 'trilinear'
            candidates = [p for p in sources['e2'] if float(p['scale'])==r['scale'] and p['method']==name]
        else:
            name = {'d1':'D1-trained','d2':'D2-trained','interp':'Trilinear'}[method]
            candidates = [p for p in sources['e3'] if p['domain']==r['domain'] and p['method']==name]
        ref, = [p for p in candidates if p['subject']==r['subject']]
        for key in ('full','foreground','psnr'):
            np.testing.assert_allclose(r[key],float(ref[key]),rtol=1e-5,atol=1e-7)


def main():
    OUT.mkdir(exist_ok=True)
    split = ROOT/'data/processed/IXI/split_v1.csv'
    assert digest(split)=='576577235e2b8bb9267c0421f0f92665209ce258b6508c6f3d575f229e2b3063'
    rows = read(split)
    tests = [r for r in rows if r['split']=='test']
    assert len(tests)==57 and len({r['subject'] for r in rows})==len(rows)
    probe, = [r for r in rows if r['subject']=='IXI504' and r['split']=='val']
    source = [Path(__file__).resolve(),*(ROOT/'scripts'/name for name in
        ['formal_e2.py','formal_e3.py','pilot_sr.py','short_e1.py','e1_x2.py']),*sorted(UPSTREAM.glob('*.py'))]
    plan = dict(split=digest(split),subjects=[r['subject'] for r in tests],arms=ARMS,
                weights={k:digest(v) for k,v in WEIGHTS.items()},code={str(p.relative_to(ROOT)):digest(p) for p in source},
                torch=str(torch.__version__),cuda=torch.version.cuda,aggregation='unweighted subject means',
                protocol='MAE full, E1 coarse foreground, outside; whole-volume unit-range PSNR, L2-relative NRMSE, 3D valid uniform 7^3 SSIM population covariance K1=.01 K2=.03 range=1; no clipping. D2 mapped to D1 units.',
                gate='replay all 12 IXI504 validation arms before reading test images')
    manifest = OUT/'protocol.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==json.loads(json.dumps(plan))
    else:
        save(manifest,plan)
    a = np.ones((26,9,10))
    np.testing.assert_allclose(ssim(a,2*a),(4+.0001)/(5+.0001))
    print('Protocol frozen. Waiting for one idle 4090.',flush=True)
    while True:
        status = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                                          '--format=csv,noheader,nounits'],text=True)
        free = [gpu for gpu in csv.reader(status.splitlines(),skipinitialspace=True)
                if int(gpu[2])>=22000 and int(gpu[3])<=5]
        if free:
            os.environ['CUDA_VISIBLE_DEVICES'] = free[0][1]
            break
        time.sleep(60)
    print('Using GPU',free[0][0],flush=True)
    cnn = ResidualCNN().cuda().eval()
    cnn.load_state_dict(torch.load(WEIGHTS['cnn'],weights_only=True,map_location='cpu')['model'])
    check = evaluate(probe,cnn)
    validation_gate(check)
    save(OUT/'validation_gate.json',check)
    combined = []
    for idx,row in enumerate(tests,1):
        path = OUT/(row['subject']+'.json')
        if not path.exists():
            save(path,evaluate(row,cnn))
        records = json.loads(path.read_text())
        assert [(r['subject'],r['scale'],r['domain'],r['method']) for r in records]==[
            (row['subject'],s,d,m) for d,s,methods in ARMS for m in methods]
        combined.extend(records)
        print(f'Completed {idx}/57 subjects',flush=True)
    with (OUT/'paired.tmp').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=combined[0])
        w.writeheader()
        w.writerows(combined)
    (OUT/'paired.tmp').replace(OUT/'paired.csv')
    summary = []
    for d,s,methods in ARMS:
        for m in methods:
            group = [r for r in combined if (r['domain'],r['scale'],r['method'])==(d,s,m)]
            summary.append(dict(domain=d,scale=s,method=m,n=len(group),**{k:float(np.mean([r[k] for r in group]))
                           for k in ('full','foreground','outside','psnr','nrmse','ssim')}))
    save(OUT/'summary.json',summary)
    print('Completed frozen evaluation.',flush=True)


if __name__=='__main__':
    main()
