"""Verify IXI inventory and freeze site-balanced 80/10/10 subject partitions."""
import csv
import hashlib
from pathlib import Path
import nibabel as nib
import numpy as np


def main(data):
    folder=data/'processed/IXI'
    rows=list(csv.DictReader((folder/'t1_inventory.csv').open()))
    seen={r['subject'] for r in csv.DictReader((folder/'t1_first_24.csv').open())}
    assert len(rows)==len(set(r['subject'] for r in rows))==len(set(r['sha256'] for r in rows))
    assert seen <= {r['subject'] for r in rows}
    assert {data/r['path_relative_to_data'] for r in rows}==set((data/'raw/IXI/T1').glob('*.nii.gz'))
    for r in rows:
        p=data/r['path_relative_to_data']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
        img=nib.load(p)
        assert img.shape==tuple(int(r[k]) for k in ('nx','ny','nz')) and abs(np.linalg.det(img.affine[:3,:3]))>0
        assert np.allclose(nib.affines.voxel_sizes(img.affine),[float(r[k]) for k in ('sx_mm','sy_mm','sz_mm')],atol=1e-4)
        r['split']='train'
    for site in sorted({r['site'] for r in rows}):
        group=[r for r in rows if r['site']==site]
        group_clean=sorted((r for r in group if r['subject'] not in seen),key=lambda r: hashlib.sha256(('ixi-v1:'+r['subject']).encode()).digest())
        n=round(len(group)*0.1)
        for r in group_clean[:n]: r['split']='val'
        for r in group_clean[n:2*n]: r['split']='test'
    target=folder/'split_v1.csv'
    import io
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=['subject','site','path_relative_to_data','split'],extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows)
    payload=buf.getvalue().encode()
    if target.exists(): assert target.read_bytes()==payload
    else: target.write_bytes(payload)
    print(len(rows),hashlib.sha256(payload).hexdigest(),flush=True)


if __name__=='__main__':
    main(Path(__file__).resolve().parents[1]/'data')
