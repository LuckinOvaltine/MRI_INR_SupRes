"""Native Magdeburg paired T1w experiment, rigid evaluation on the acquired HR grid."""
import argparse
import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.io import savemat
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rdn_decoder_x2 import ArSSR, ROOT, RUNS, WEIGHT, F, digest, write_csv

OUT = RUNS/'magdeburg_native_x2_v1'
RAW = ROOT/'data/raw/Magdeburg_7T'
FLIP = np.diag([-1.,-1.,1.,1.])


def load_native():
    manifest = json.loads((RAW/'source.json').read_text())['files']
    images = []
    for name in ('sub-01_ses-07_T1w.gz','sub-01_ses-06_T1w.nii.gz'):
        p = RAW/name
        assert hashlib.md5(p.read_bytes()).hexdigest()==manifest[name]['md5']
        with gzip.open(p,'rb') as stream:
            im = nib.Nifti1Image.from_bytes(stream.read())
        np.testing.assert_allclose(im.get_qform(),im.get_sform(),atol=1e-4)
        np.testing.assert_allclose(im.header.get_zooms()[:3],manifest[name]['native_spacing_mm'])
        assert nib.aff2axcodes(im.affine)==('L','A','S')
        images.append(im)
    return images


def itk(im):
    arr = im.get_fdata(dtype=np.float32)
    assert np.isfinite(arr).all() and np.ptp(arr)>0
    result = sitk.GetImageFromArray(arr.T)
    affine = FLIP @ im.affine
    spacing = nib.affines.voxel_sizes(affine)
    result.SetSpacing(tuple(spacing))
    result.SetDirection(tuple((affine[:3,:3]/spacing).ravel()))
    result.SetOrigin(tuple(affine[:3,3]))
    return result


def transform_matrix(transform):
    origin = np.array(transform.TransformPoint((0.,0.,0.)))
    mat = np.eye(4)
    mat[:3,:3] = np.stack([transform.TransformPoint(tuple(v))-origin for v in np.eye(3)],axis=1)
    mat[:3,3] = origin
    return mat


def head_mask(a):
    mask = a>np.percentile(a[a>0],99)*.1
    labels,_ = ndi.label(mask)
    mask = ndi.binary_fill_holes(labels==np.bincount(labels.ravel())[1:].argmax()+1)
    return ndi.binary_erosion(mask,iterations=2)


def save_json(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2))


def register():
    if (OUT/'geometry.json').exists():
        raise FileExistsError('Registered run already exists')
    lr,hr = load_native()
    low,high = itk(lr),itk(hr)
    fixed = sitk.Shrink(sitk.SmoothingRecursiveGaussian(high,.45),[2]*3)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(48)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(.20,1742)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([4,2,1])
    reg.SetSmoothingSigmasPerLevel([2,1,0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(2,.002,200,relaxationFactor=.5)
    reg.SetOptimizerScalesFromPhysicalShift()
    tx = sitk.Euler3DTransform()
    tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(tuple((np.array(fixed.GetSize())-1)/2)))
    reg.SetInitialTransform(tx,inPlace=True)
    reg.Execute(fixed,low)
    mat = transform_matrix(tx)
    np.testing.assert_allclose(np.linalg.det(mat[:3,:3]),1,atol=1e-8)
    G = np.linalg.inv(lr.affine) @ FLIP @ mat @ FLIP @ hr.affine
    sitk.WriteTransform(tx,str(OUT/'hr_to_lr_lps.tfm'))
    h = sitk.GetArrayFromImage(fixed)
    before = sitk.GetArrayFromImage(sitk.Resample(low,fixed,sitk.Transform(),sitk.sitkLinear,0))
    after = sitk.GetArrayFromImage(sitk.Resample(low,fixed,tx,sitk.sitkLinear,0))
    fg = head_mask(h)
    common = fg & (before>0) & (after>0)
    corr = [float(np.corrcoef(h[common],a[common])[0,1]) for a in (before,after)]
    fig,axes=plt.subplots(3,3,figsize=(8,8),constrained_layout=True)
    def disp(x): return np.clip(x/np.percentile(x[fg],98),0,1)
    ref=disp(h)
    for axis in range(3):
        cut=lambda x:np.take(x,x.shape[axis]//2,axis=axis)
        for ax,im,title in zip(axes[axis],[ref,disp(before),disp(after)],['HR (1 mm QC)','Header overlay','Rigid overlay']):
            a=cut(im); b=cut(ref)
            ax.imshow(np.stack([b,a,a],-1),origin='lower')
            ax.set_title(title); ax.axis('off')
    fig.savefig(OUT/'registration.png',dpi=150)
    plt.close(fig)
    save_json('geometry.json',dict(hr_to_lr_voxel=G.tolist(),hr_to_lr_lps_mm=mat.tolist(),
              lr_shape=lr.shape,hr_shape=hr.shape,correlation_before_after=corr,
              overlap_head_fraction=float(((after>0)&fg).sum()/fg.sum()),
              LR_min_max=[float(lr.get_fdata(dtype=np.float32).min()),float(lr.get_fdata(dtype=np.float32).max())],
              HR_min_max=[float(hr.get_fdata(dtype=np.float32).min()),float(hr.get_fdata(dtype=np.float32).max())],
              source_md5=json.loads((RAW/'source.json').read_text())['files'],metric='Mattes MI',
              seed=1742,sitk=sitk.Version_VersionString(),optimizer=reg.GetOptimizerStopConditionDescription()))
    print('Registration NCC',corr,flush=True)


@torch.inference_mode()
def reconstruct():
    lr,hr=load_native()
    geom=json.loads((OUT/'refined_geometry.json').read_text())
    G=np.array(geom['hr_to_lr_voxel'])
    bundle=json.loads((RUNS/'fractional_decoder768_v1/plan.json').read_text())
    endpoint=RUNS/'rdn_decoder_x2_v1/decoder_step768.pt'
    assert digest(WEIGHT)==bundle['official'] and digest(endpoint)==bundle['decoder']
    if (OUT/'inference.json').exists():
        raise FileExistsError('Completed inference')
    a=lr.get_fdata(dtype=np.float32)
    a=(a-a.min())/np.ptp(a)
    x=torch.from_numpy(np.ascontiguousarray(a.T))[None,None]
    net=ArSSR('RDN',128,4,256).eval()
    net.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=True))
    tuned=copy.deepcopy(net.decoder)
    tuned.load_state_dict(torch.load(endpoint,map_location='cpu',weights_only=True))
    print('Encoding native LR',flush=True)
    # RDN radius is 2 shallow + 8*3 dense + 1 fusion + 1 output = 28 voxels.
    # Tile only the encoder; the decoder keeps coordinates relative to the full native volume.
    feat=torch.empty((1,128,*x.shape[2:]),dtype=x.dtype)
    for k in range(0,x.shape[2],48):
        end=min(k+48,x.shape[2])
        lo=max(k-28,0); hi=min(end+28,x.shape[2])
        piece=net.encoder(x[:,:,lo:hi])
        feat[:,:,k:end]=piece[:,:,k-lo:end-lo]
        del piece
        print('Encoded LR slab',k,end,flush=True)
    decoders={'official':net.decoder,'step768':tuned}
    volumes={name:np.zeros(hr.shape,np.float32) for name in ['trilinear',*decoders]}
    valid=np.zeros(hr.shape,bool)
    yz=np.indices(hr.shape[1:],dtype=np.float64).reshape(2,-1)
    base=G[:3,1:3] @ yz+G[:3,3:4]
    size=np.array(a.shape)
    for i in range(hr.shape[0]):
        vox=(base+i*G[:3,0:1]).T
        inside=np.all((vox>=0)&(vox<=size-1),axis=1)
        valid[i]=inside.reshape(hr.shape[1:])
        for ids in np.array_split(np.flatnonzero(inside),6):
            if len(ids)==0: continue
            # grid_sample takes native i,j,k while decoder concatenates network k,j,i coordinates.
            grid=torch.from_numpy((2*(vox[ids]+.5)/size-1).astype(np.float32))
            coord=grid[None,None,None]
            tri=F.grid_sample(x,coord,align_corners=False).flatten()
            volumes['trilinear'][i].ravel()[ids]=tri.numpy()
            features=F.grid_sample(feat,coord,align_corners=False)[0,:,0,0].T
            query=torch.cat((features,grid.flip(-1)),dim=1)
            for n,d in decoders.items(): volumes[n][i].ravel()[ids]=d(query).flatten().numpy()
        if i%50==0: print('HR slab',i,flush=True)
    probe=np.array(np.where(valid[:,::17,::17]))[:,::31];probe[1:]*=17
    expected=ndi.map_coordinates(a,G[:3,:3]@probe+G[:3,3:4],order=1,mode='nearest')
    np.testing.assert_allclose(volumes['trilinear'][tuple(probe)],expected,atol=2e-5)
    for name,v in dict(**volumes,valid=valid.astype('uint8')).items():
        assert np.isfinite(v).all()
        nib.save(nib.Nifti1Image(v,hr.affine),OUT/(name+'.nii.gz'))
    save_json('inference.json',dict(official=bundle['official'],step768=bundle['decoder'],torch=str(torch.__version__),
              script_sha256=digest(Path(__file__)),cpu_threads=torch.get_num_threads(),valid_fraction=float(valid.mean()),
              geometry_sha256=digest(OUT/'refined_geometry.json'),
              input='native LR min-max',grid='registered native HR voxel centers, reference not resampled'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['register','reconstruct'])
    stage=parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(6)
    torch.set_num_threads(12)
    {'register':register,'reconstruct':reconstruct}[stage]()
