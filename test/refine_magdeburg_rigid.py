"""Check a single intracranial rigid refinement before accepting submillimeter comparisons."""
import json
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from magdeburg_x2 import OUT, FLIP, load_native, save_json, plt, sitk


def local_contrast(a,sigma):
    low=ndi.gaussian_filter(a,sigma)
    var=ndi.gaussian_filter(a*a,sigma)-low*low
    return (a-low)/np.sqrt(np.maximum(var,0)+(.025*np.percentile(a[::4,::4,::4],99))**2)


def main():
    lr,hr=load_native()
    initial=json.loads((OUT/'geometry.json').read_text())
    G=np.array(initial['hr_to_lr_voxel'])
    # Match the effective scales for local contrast computation and limit the fit to upper brain.
    hraw=hr.get_fdata(dtype=np.float32)
    h=local_contrast(ndi.gaussian_filter(hraw,1.0)[::2,::2,::2],3.)
    a=local_contrast(lr.get_fdata(dtype=np.float32),3.)
    center=np.array([88,105,136])
    rng=np.random.default_rng(1742)
    xyz=rng.uniform(center[:,None]-np.array([59,75,55])[:,None],
                    center[:,None]+np.array([59,75,55])[:,None],size=(3,90000))
    xyz=xyz[:,np.sum(((xyz-center[:,None])/np.array([59,75,55])[:,None])**2,axis=0)<1]
    hrvals=ndi.map_coordinates(h,xyz,order=1,prefilter=False)
    pts=G[:3,:3]@(2*xyz)+G[:3,3:4]
    pivot=pts.mean(axis=1)
    def correction(p):
        R=Rotation.from_rotvec(p[:3]*np.pi/180).as_matrix()
        t=pivot-R@pivot+p[3:]
        m=np.eye(4);m[:3,:3]=R;m[:3,3]=t
        return m
    def residual(p):
        m=correction(p)
        return ndi.map_coordinates(a,m[:3,:3]@pts+m[:3,3:4],order=1,prefilter=False).astype(float)-hrvals
    # Explicit central differences in degrees and mm avoid sub-float32 finite differences.
    def jac(p):
        eps=.015*np.eye(6)
        return np.stack([(residual(p+e)-residual(p-e))/.03 for e in eps],axis=1)
    opt=least_squares(residual,np.zeros(6),jac=jac,bounds=(-10,10),loss='soft_l1',f_scale=.6,max_nfev=70)
    refined=correction(opt.x)@G
    def check_probe(center,grid):
        v=np.indices((25,25,25)).reshape(3,-1)-12+np.array(center)[:,None]
        tgt=h[tuple(v)]
        sample=grid[:3,:3]@(2*v)+grid[:3,3:4]
        moving=ndi.map_coordinates(a,sample,order=1,prefilter=False)
        return float(np.corrcoef(tgt,moving)[0,1])
    locations=[(88,122,140),(74,87,151),(100,138,142),(64,108,128),(109,95,161),(85,132,158)]
    quality=[dict(center_HR_indices=[2*q for q in c],initial=check_probe(c,G),refined=check_probe(c,refined)) for c in locations]
    m=FLIP@lr.affine@refined@np.linalg.inv(hr.affine)@FLIP
    np.testing.assert_allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-5)
    tx=sitk.AffineTransform(3);tx.SetMatrix(m[:3,:3].ravel());tx.SetTranslation(m[:3,3])
    sitk.WriteTransform(tx,str(OUT/'intracranial_rigid.tfm'))
    info=dict(initial,hr_to_lr_voxel=refined.tolist(),hr_to_lr_lps_mm=m.tolist(),refinement_parameters=opt.x.tolist(),
              local_contrast_probes=quality,refinement='single rigid; local contrast normalized same-contrast fit; native images only')
    save_json('refined_geometry.json',info)
    fig,axs=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
    for row,grid in enumerate([G,refined]):
        for axis,ind in enumerate((88,105,136)):
            sl=[slice(None)]*3;sl[axis]=slice(ind,ind+1)
            xyz0=np.indices(h[tuple(sl)].shape).reshape(3,-1);xyz0[axis]+=ind
            v=grid[:3,:3]@(2*xyz0)+grid[:3,3:4]
            rr=np.clip(.5+.28*h[tuple(sl)].squeeze().T,0,1)
            mm=ndi.map_coordinates(a,v,order=1).reshape(h[tuple(sl)].shape).squeeze().T
            mm=np.clip(.5+.28*mm,0,1)
            axs[row,axis].imshow(np.stack([rr,mm,mm],-1),origin='lower')
            axs[row,axis].axis('off')
            axs[row,axis].set_title(('Initial','Refined')[row]+' '+('sagittal','coronal','axial')[axis])
    fig.savefig(OUT/'registration_refined.png',dpi=145);plt.close(fig)
    print(opt.x,quality,flush=True)


if __name__=='__main__':
    main()
