"""Read-only native-grid QC; candidate masks are whole-head foreground, not brain masks."""
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage


def candidate(volume, threshold):
    labels, count = ndimage.label(volume > threshold)
    if not count:
        raise ValueError('Empty mask')
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    return ndimage.binary_fill_holes(labels == largest)


def audit(data, index):
    rows = list(csv.DictReader(index.open()))
    assert len(rows) == len({r['subject'] for r in rows}) == 24
    out = data/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_ixi24_qc')
    out.mkdir()
    results = []
    for number, row in enumerate(rows):
        path = data/row['path_relative_to_data']
        image = nib.load(path)
        native = image.get_fdata(dtype=np.float32)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        assert native.shape == tuple(int(row[k]) for k in ('nx','ny','nz'))
        assert np.isfinite(native).all() and image.header.get_xyzt_units()[0] == 'mm'
        spacing = nib.affines.voxel_sizes(image.affine)
        assert np.allclose(spacing, [float(row[k]) for k in ('sx_mm','sy_mm','sz_mm')], atol=1e-4)
        assert abs(np.linalg.det(image.affine[:3,:3])) > 1e-6
        qform, qcode = image.get_qform(coded=True)
        sform, scode = image.get_sform(coded=True)
        canonical = nib.as_closest_canonical(image)
        vol = canonical.get_fdata(dtype=np.float32)
        positive = vol[vol>0]
        p50, p99 = np.percentile(positive,[50,99])
        mask = candidate(vol, 0.05*p99)
        stricter = candidate(vol, 0.10*p99)
        dice = 2*np.count_nonzero(mask & stricter)/(mask.sum()+stricter.sum())
        rec = dict(subject=row['subject'],site=row['site'],orientation=''.join(nib.aff2axcodes(image.affine)),
                   native_shape='x'.join(map(str,native.shape)), obliquity_deg=np.rad2deg(nib.affines.obliquity(image.affine)).max(),
                   qcode=int(qcode),scode=int(scode),q_s_max_abs=np.max(np.abs(qform-sform)) if qcode and scode else '',
                   minimum=vol.min(),maximum=vol.max(),positive_p50=p50,positive_p99=p99,zero_fraction=np.mean(vol==0),
                   fraction05=mask.mean(),fraction10=stricter.mean(),dice05_10=dice)
        for dim,axis in enumerate('ijk'):
            rec['spacing_'+axis]=spacing[dim]
            rec['fov_'+axis]=spacing[dim]*native.shape[dim]
        results.append(rec)
        if number%6 == 0:
            fig, axes = plt.subplots(6,3,figsize=(8,13),constrained_layout=True)
        for axis in range(3):
            ax=axes[number%6,axis]
            cut=vol.shape[axis]//2
            other=[k for k in range(3) if k!=axis]
            zoom=nib.affines.voxel_sizes(canonical.affine)
            ax.imshow(np.take(vol,cut,axis).T,origin='lower',cmap='gray',vmin=0,vmax=p99,aspect=zoom[other[1]]/zoom[other[0]])
            for region,color in ((mask,'cyan'),(stricter,'orange')):
                ax.contour(np.take(region,cut,axis).T,levels=[0.5],colors=[color],linewidths=0.45)
            ax.set_title(f"{row['subject']} {row['site']} | {('sag','cor','axi')[axis]}",fontsize=9)
            ax.axis('off')
        if number%6 == 5:
            fig.savefig(out/f'overlay_{number//6+1}.png',dpi=95)
            plt.close(fig)
    with (out/'subject_qc.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    print(out)
    for key in results[0]:
        values=[r[key] for r in results]
        print(key, min(values), max(values))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'data'
    audit(root, root/'processed/IXI/t1_first_24.csv')
