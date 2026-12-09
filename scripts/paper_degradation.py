"""Render matched sagittal sections and image-domain spectra from the project data."""
import gzip
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from anisotropic_arssr import degrade
from cubic_x2 import inputs
from formal_e3 import fourier_low

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "runs/paper_degradation_v1"
LAS = nib.orientations.axcodes2ornt(("L", "A", "S"))


def orient(img):
    return nib.orientations.ornt_transform(nib.io_orientation(img.affine), LAS)


def ixi(meta):
    path = "raw/IXI/T1/IXI491-Guys-1032-T1.nii.gz"
    img = nib.load(DATA/path)
    smooth, cubic, ref = inputs(dict(path_relative_to_data=path))
    ref = ref.T
    raw = img.get_fdata(dtype=np.float32)[tuple(slice(0,n) for n in ref.shape)]
    # Undo the common min-max transform to plot spectra in original magnitude units.
    gain = np.ptp(raw)/np.ptp(ref)
    offset = raw.min()-ref.min()*gain
    np.testing.assert_allclose(ref*gain+offset, raw, atol=.002)
    volumes = [raw, smooth.T*gain+offset, fourier_low(raw), cubic.T*gain+offset]
    np.testing.assert_allclose(volumes[3], ndi.zoom(raw,.5,order=3,grid_mode=True,mode="reflect"),atol=.003)
    sp = nib.affines.voxel_sizes(img.as_reoriented(orient(img)).affine)
    planes = []
    for idx, v in enumerate(volumes):
        a = nib.orientations.apply_orientation(v, orient(img))
        assert np.isfinite(a).all()
        if idx:
            assert np.array_equal(np.array(v.shape)*2,raw.shape)
        # A shared physical plane at the field-of-view center.
        m = len(a)//2
        planes.append(a[m-1+len(a)%2:m+1].mean(0).T)
    meta.update(ixi=path, spacing_las_mm=sp.tolist(), ixi_window=float(np.percentile(raw,99.9)),
                ixi_shapes=[list(v.shape) for v in volumes])
    return planes, sp[1:]


def leiden(meta):
    root = DATA/"runs/leiden_native_dc_v1"
    case = "sub-0047"
    files = json.loads((root/"plan.json").read_text())["series"][case]
    geo = json.loads((root/case/"geometry.json").read_text())
    def load(key):
        img = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(files[key])))
        return img.as_reoriented(orient(img))
    with zipfile.ZipFile(DATA/"raw/Leiden_3T_64mT/leiden_v5.zip") as z:
        lr, hr = load("acq-lowres"), load("acq-highres")
    ref = nib.load(root/case/"Reference.nii.gz")
    ls, hs, ts = [nib.affines.voxel_sizes(a.affine) for a in (lr,hr,ref)]
    np.testing.assert_allclose(ls,[1.375,1.375,5],atol=.001)
    np.testing.assert_allclose(hs,[.491071,.491071,1],atol=.001)
    ratio = np.divide(lr.shape,ref.shape)
    t = np.diag([*ratio,1.])
    t[:3,3]=(ratio-1)/2
    np.testing.assert_allclose(lr.affine@t,ref.affine,atol=.0001)
    flip = np.diag([-1.,-1.,1.,1.])
    g = np.linalg.inv(hr.affine)@flip@np.array(geo["lr_to_hr_LPS_mm"])@flip@ref.affine
    raw = hr.get_fdata(dtype=np.float32)
    smooth = ndi.gaussian_filter(raw,.425*np.sqrt(np.maximum(0,(ts.mean()/hs)**2-1)))
    replay = ndi.affine_transform(smooth,g[:3,:3],g[:3,3],output_shape=ref.shape,order=1)
    target = ref.get_fdata(dtype=np.float32)
    scale = float(np.sum(target*replay,dtype=float)/np.sum(replay**2,dtype=float))
    err = float(np.max(abs(target-replay*scale)))
    assert err < .0002, err
    native = lr.get_fdata(dtype=np.float32)
    native = (native-native.min())/np.ptp(native)
    box = degrade(target,[2],ref.shape[2]/lr.shape[2])
    assert box.shape == native.shape == (160,160,31)
    np.testing.assert_allclose(box.mean(2),target.mean(2),atol=1e-6)
    # Reformat the independent scan without additional smoothing.
    x = 80
    fov = ts[1:]*ref.shape[1:]
    n = np.rint(fov/hs[1:]).astype(int)
    yz = (np.indices(n).reshape(2,-1)+.5)*np.array(ref.shape[1:])[:,None]/n[:,None]-.5
    coords = g[:3,1:3]@yz + (g[:3,0]*x+g[:3,3])[:,None]
    fine = ndi.map_coordinates(raw,coords,order=1).reshape(n)*scale
    meta.update(leiden=files, reference=str(ref.get_filename().split("runs/")[-1]),
                max_reference_error=err, hr_multiplier=scale, reference_spacing=ts.tolist(),
                hr_file_spacing=hs.tolist(),native_spacing=ls.tolist(), sagittal_index=x, leiden_window=float(np.percentile(target,99.9)))
    return [fine.T,target[x].T,box[x].T,native[x].T],fov


def render():
    OUT.mkdir(exist_ok=True)
    meta = {}
    planes, spacing = ixi(meta)
    scans, fov = leiden(meta)
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"svg.fonttype":"none",
                         "text.color":"#183349","axes.labelcolor":"#183349"})
    fig = plt.figure(figsize=(7.2,6.25),facecolor="white")
    def header(y,letter,title):
        fig.text(.061,y,letter,color="#00766c",size=11,weight="bold")
        fig.text(.097,y,title,size=10,weight="bold")
    header(.96,"A","Simulated twofold downsampling along all three axes")
    header(.325,"B","Paired 3 T scans and simulated through-plane averaging")
    def anatomical(ax,a,size,limit):
        w,h = size
        ax.imshow(a,cmap="gray",origin="lower",extent=[0,w,0,h],vmin=0,vmax=limit,interpolation="nearest")
        ax.set_axis_off()
    for i,(a,b) in enumerate(zip(planes,scans)):
        x=.063+.235*i
        def label(y,s,**kw):
            fig.text(x+.112,y,s,ha="center",**kw)
        label(.916,["Source volume","Gaussian + averaging","Fourier low-pass","Cubic resampling"][i],weight="bold")
        size = spacing*np.array(planes[0].shape[::-1])
        anatomical(fig.add_axes([x,.645,.224,.258]),a,size,meta["ixi_window"])
        ax=fig.add_axes([x,.438,.224,.19])
        # Display the native discrete Fourier support on a common physical scale.
        spec=np.abs(np.fft.fftshift(np.fft.fft2(a)))
        db=20*np.log10(np.maximum(spec/spec.max(),1e-6))
        ext=[]
        for length,k in zip(size,a.shape[::-1]):
            ext.extend([(-(k//2)-.5)/length,(k-k//2-.5)/length])
        ax.set_facecolor("#e6ecf0")
        im=ax.imshow(db,origin="lower",extent=ext,vmin=-85,vmax=0,cmap="magma",interpolation="nearest")
        ax.set(xlim=(-.55,.55),ylim=(-.55,.55),xticks=[-.5,0,.5],yticks=[-.5,0,.5])
        ax.tick_params(labelsize=7,pad=1,length=2,labelleft=i==0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if not i:
            ax.set_ylabel("Superior–inferior (cycles/mm)",fontsize=7,labelpad=1)
        label(.281,["High-resolution scan","Registered reference","Simulated thick slices","Acquired thick slices"][i],weight="bold")
        label(.246,["0.491 × 0.491 × 1 mm","1.375 × 1.375 × 1.372 mm","1.375 × 1.375 × 5 mm","1.375 × 1.375 × 5 mm"][i],size=7.5)
        anatomical(fig.add_axes([x,.035,.224,.205]),b,fov,meta["leiden_window"])
    fig.text(.064,.372,"Anterior–posterior (cycles/mm)",size=8)
    fig.text(.48,.372,"Relative level (dB)",size=8)
    cb=fig.colorbar(im,cax=fig.add_axes([.665,.383,.322,.013]),orientation="horizontal",ticks=[-85,-60,-40,-20,0])
    cb.ax.tick_params(labelsize=7,length=2,pad=1)
    cb.outline.set_visible(False)
    fig.text(.062,.012,"Values indicate voxel spacing on each image grid.",size=7.5)
    for ext in ["pdf","svg","png"]:
        fig.savefig(OUT/("degradation."+ext),dpi=450)
    fig.savefig(OUT/"preview.png",dpi=165)
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2))
    caption = ("Simulated degradation and independent MRI acquisitions. "
               "(A) Sagittal images from one IXI volume before and after twofold downsampling "
               "by Gaussian filtering and voxel averaging, Fourier low-pass filtering of the magnitude "
               "volume, or cubic resampling. Each two-dimensional spectrum is normalized to its "
               "zero-frequency amplitude. Gray areas lie outside the sampled frequency range. "
               "(B) The high-resolution Leiden scan is shown as a sagittal reformat and as a "
               "smoothed reference after rigid registration to the low-resolution scan. "
               "Through-plane averaging of the reference yields the same grid as the independent "
               "low-resolution acquisition. Grid spacing does not measure effective resolution.")
    (OUT/"caption.txt").write_text(caption+"\\n",encoding="utf-8")
    print("Reference replay max error:",meta["max_reference_error"])


if __name__=="__main__":
    render()

