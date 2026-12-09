"""Reproduce Leiden comparison planes, checking frozen scores before plotting."""
import copy
import json
import zipfile
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parents[1]/"data/runs"
OUT = RUN/"paper_leiden_v1"
CASES = ["sub-0047","sub-0048"]
TAGS = ["x3p64","native"]
METHODS = ["Trilinear","Official","A1","B1"]


def prepare():
    import torch
    import leiden_b1 as b
    a = b.base
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"checks.csv").exists()
    hashes = json.loads((RUN/"paper_architecture_v1/weights.json").read_text())
    for name,path in zip(["official","a1","b1"],[a.WEIGHT,b.OLD/"paired.pt",b.OUT/"b1.pt"]):
        assert a.digest(path)==hashes[name]
    net,head=b.model()
    tail=copy.deepcopy(net)
    tail.load_state_dict(torch.load(b.OUT/"b1.pt",map_location="cpu",weights_only=True)["model"])
    records=a.read(b.OUT/"paired.csv")
    checks=[]
    roi=np.s_[40:120,40:120,70:100]
    for s in CASES:
        ref,aff=a.reference(dict(subject=s))
        src=a.LEIDEN/s
        def volume(path):
            img=a.nib.load(path)
            np.testing.assert_allclose(img.affine,aff,atol=2e-5)
            return img.get_fdata(dtype=np.float32)
        tri=volume(src/"TrilinearOff.nii.gz")
        mask=a.head_mask(tri)&(ref>0)
        win=json.loads((src/"geometry.json").read_text())["window"]
        member=json.loads((a.LEIDEN/"plan.json").read_text())["series"][s]["acq-lowres"]
        with zipfile.ZipFile(a.RAW/"leiden_v5.zip") as archive:
            img=a.image(archive,member)
            native=a.normalize(img.get_fdata(dtype=np.float32))[0]
        ratio=np.divide(native.shape,ref.shape)
        grid=np.diag([*ratio,1.])
        grid[:3,3]=(ratio-1)/2
        np.testing.assert_allclose(img.affine@grid,aff,atol=2e-5)
        assert ref.shape==(160,160,113) and native.shape==(160,160,31)
        for tag in TAGS:
            if tag=="native":
                low=native
                v=[tri,None,volume(b.OLD/"paired"/s/"A1.nii.gz"),volume(b.OUT/"paired"/s/"B1.nii.gz")]
            else:
                low,gain,offset=a.normalize(a.degrade(ref,(2,),a.SCALES[tag]))
                assert low.shape==native.shape
                interp=a.F.interpolate(torch.from_numpy(low.T)[None,None],size=ref.shape[::-1],
                                       mode="trilinear",align_corners=False)[0,0].numpy().T
                v=[interp*gain+offset,None]
                with torch.inference_mode():
                    for name,encoder,decoder in [("A1",net.encoder,head),("B1",tail.encoder,tail.decoder)]:
                        pred=a.infer(encoder,{name:decoder},low,ref.shape,"cpu")[name]
                        v.append(pred*gain+offset)
            v[1]=np.load(b.OLD/"A0"/s/(tag+"_Official.npy"))
            for name,p in zip(METHODS,v):
                assert p.shape==ref.shape and np.isfinite(p).all()
                scores=a.metrics(p,ref,mask,roi)
                m=mask[roi]
                valid=m[:,:,1:]&m[:,:,:-1]
                g=np.diff(ref[roi],axis=2)[valid]
                e=np.diff(p[roi],axis=2)[valid]-g
                scores["SI_strong_MAE"]=float(abs(e[abs(g)>=np.percentile(abs(g),90)]).mean())
                scores["ROI_centered_MAE"]=float(abs((p-ref)[roi][m]-scores["ROI_bias"]).mean())
                old,=[r for r in records if (r["subject"],r["input"],r["method"])==(s,tag,name)]
                delta=max(abs(val-float(old[k])) for k,val in scores.items())
                assert np.isfinite(list(scores.values())).all() and delta<2e-6,(s,tag,name,delta)
                checks.append(dict(subject=s,input=tag,method=name,max_delta=delta,**scores))
            np.savez_compressed(OUT/f"{s}_{tag}.npz",planes=np.stack([p[[80,56]] for p in v+[ref]]),
                                window=win,spacing=a.nib.affines.voxel_sizes(aff))
            print(s,tag,"verified",flush=True)
    assert len(checks)==16
    a.write_csv(OUT/"checks.csv",checks)

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    import csv
    with (OUT/"checks.csv").open() as f:
        assert len(list(csv.DictReader(f)))==16
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"text.color":"#19364b"})
    labels=["Trilinear\ninterpolation","Pretrained\nArSSR","Decoder\nfine-tuning","Decoder + late\nencoder fine-tuning","Registered\nreference"]
    colors=["#646a76","#1469a2","#be581e","#007965","#152530"]
    rows=["Simulated","Acquired"]
    def load(s):
        pair=[np.load(OUT/f"{s}_{t}.npz") for t in TAGS]
        for k in ("window","spacing","planes"):
            np.testing.assert_array_equal(*[d[k][-1] if k=="planes" else d[k] for d in pair])
        return np.stack([d["planes"] for d in pair]),pair[0]["window"],pair[0]["spacing"][2]
    def titles(fig):
        for j,l in enumerate(labels):
            fig.text(.106+.197*j,.993,l,ha="center",va="top",size=7.9,weight="bold")
    def save(fig,name):
        pdf.savefig(fig,dpi=400)
        fig.savefig(OUT/(name+".pdf"),dpi=400)
        fig.savefig(OUT/(name+".png"),dpi=400)
        fig.savefig(OUT/(name+"_preview.png"),dpi=150)
        plt.close(fig)
    def image(fig,v,j,t,h,win,zoom=False):
        ax=fig.add_axes([.01+.197*j,t-h,.192,h])
        ax.imshow(v.T,origin="lower",cmap="gray",
                     vmin=win[0],vmax=win[1],interpolation="nearest")
        if zoom:
            ax.set(xlim=(39.5,119.5),ylim=(69.5,99.5))
        else:
            ax.add_patch(Rectangle((39.5,69.5),80,30,fill=False,ec="#53e2de",lw=.7))
        ax.set_aspect(dz/1.375)
        ax.axis("off")
        return ax
    with PdfPages(OUT/"review.pdf") as pdf:
        fig=plt.figure(figsize=(7.2,7.65))
        titles(fig)
        for i,s in enumerate(CASES):
            v,win,dz=load(s)
            for k,tag in enumerate(rows):
                top=.918-(2*i+k)*.229
                fig.text(.011,top+.007,f"{s}   ·   {tag} low-resolution input",weight="bold",color="#006c63")
                for j in range(5):
                    image(fig,v[k,j,0],j,top,.129,win)
                    ax=image(fig,v[k,j,0],j,top-.134,.068,win,True)
                    if j==4:
                        ax.plot([108,108+10/1.375],[72,72],lw=1.5,color="white")
        save(fig,"comparison")
        for s in CASES:
            v,win,dz=load(s)
            fig=plt.figure(figsize=(7.2,6.35))
            titles(fig)
            for k,tag in enumerate(rows):
                top=.897-.302*k
                fig.text(.01,top+.009,s+"   ·   "+tag+" low-resolution input",weight="bold",color="#006c63")
                for j in range(5):
                    p=v[k,j,1]
                    image(fig,p,j,top,.154,win)
                    ax=image(fig,p,j,top-.157,.082,win,True)
                    if j==4:
                        ax.plot([80,80],[70,99],lw=1,color="#52e6ec",ls="--")
            fig.text(.01,.318,"Through-plane intensity profiles",weight="bold",size=9)
            for k,tag in enumerate(rows):
                ax=fig.add_axes([.083+.48*k,.092,.41,.18])
                for j in [0,1,2,3,4]:
                    p=v[k,j,1,79:82,70:100].mean(0)
                    ax.plot(np.arange(30)*dz,p,color=colors[j],lw=[1,1.4,1.2,1.1,1.3][j],
                            ls=["--","-","-",(0,(2,1)),(0,(5,2))][j])
                ax.set(xlim=(0,29*dz),ylim=(0,max(.54,v[:,:,1,79:82,70:100].max()*1.05)),
                       xlabel="Distance (mm)",ylabel="Intensity (a.u.)" if not k else "")
                ax.set_title(tag,size=8,pad=3)
                ax.spines[["top","right"]].set_visible(False)
                ax.tick_params(labelsize=7,pad=1)
            fig.legend(ax.lines,["Trilinear","Pretrained","Decoder","Decoder + late encoder","Reference"],
                       loc="lower center",ncol=5,frameon=False,fontsize=7.3,columnspacing=1.1,borderaxespad=.15)
            save(fig,s)
    (OUT/"caption.txt").write_text(
        "Simulated and independently acquired low-resolution inputs in two Leiden development subjects. "
        "Through-plane averaging reduced the registered reference from 113 to 31 planes, matching "
        "the acquired 1.375 × 1.375 × 5 mm grid. All reconstructions share the same target grid "
        "and display window within each subject. Cyan boxes mark enlarged cortical regions. "
        "White bars represent 10 mm. Both fine-tuning strategies start from pretrained ArSSR. "
        "The fourth column also updates the final residual dense block, fusion layers and projection.\n\n"
        "Lateral views show the same region at sagittal index 56. Profiles follow the cyan line "
        "from inferior to superior and average three adjacent columns. Intensities are in arbitrary units. "
        "The independently acquired reference is rigidly aligned and resampled. Residual misalignment "
        "and contrast differences can affect comparisons with acquired inputs.\n",encoding="utf8")

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--prepare"]:
        prepare()
    else:
        plot()

