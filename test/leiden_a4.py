"""A4/A4.1: change only the training intensity calibration of A3-3 pairs."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
import subprocess
import zipfile

import numpy as np
import scipy
import torch

import anisotropic_study as base
import leiden_a3 as a3


ARM = os.environ.get("A4_VARIANT","A4")
if ARM not in ("A4","A4.1"):
    raise ValueError(ARM)
SHARED = ARM == "A4.1"
A4 = base.RUNS/"leiden_a4_v1"
OUT = base.RUNS/"leiden_a41_v1" if SHARED else A4
OLD = base.OUT


def sample_hashes():
    lines = (A4/"run.log").read_text().splitlines()
    hashes = {int(r.split()[1]):r.split()[-1] for r in lines if r.startswith("Checkpoint ")}
    assert set(hashes)==set(range(1,7))
    return hashes


def protocol():
    prior = base.manifest()
    old = json.loads((OLD/"plan.json").read_text())
    check = json.loads((OLD/"summary.json").read_text())
    assert check["steps_per_arm"] == 4608 and check["checkpoint"] == base.digest(OLD/"paired.pt")
    src = a3.DEST/"plan.json"
    fit = json.loads(src.read_text())
    assert fit["code"]["leiden_a3.py"] == base.digest(Path(a3.__file__))
    assert fit["axes"] == ["LR","AP","SI"]
    params = np.mean([fit["fitted_by_source"][s] for s in base.NATIVE],axis=0)
    assert params.shape == (3,2) and np.isfinite(params).all()
    plan = dict(train=prior["train"],val=prior["val"],development=base.NATIVE,
                split=old["split"],official=old["weight"],a1=check["checkpoint"],
                params_LAS=params.tolist(),filter="A3-3 after Box, average log coefficients across both development subjects",
                axes="SI response on each reduced axis, swap SI with first reduced axis if SI retained",
                sampling="A1 Box normalized rejection sampling, filtered LR min-max for input and target",
                seed=42,epoch_seeds=list(range(4300,4306)),epochs=6,patches=8,queries=2048,
                scales=base.SCALES,train_scales=base.TRAIN_SCALES,slots=base.AXES,
                optimizer="Adam lr=1e-5, L1, frozen encoder, decoder step 4608",
                evaluation="Native first, Leiden Box x3.64 and IXI val9 four original Box scales; no test-time A3",
                torch=str(torch.__version__),scipy=scipy.__version__,numpy=np.__version__,host=platform.node(),
                git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                provenance={str(p.relative_to(base.ROOT)):base.digest(p) for p in
                    [Path(__file__).resolve(),base.ROOT/"scripts/leiden_a4.sh",OLD/"plan.json",
                     OLD/"paired.csv",src,Path(a3.__file__).resolve()]})
    if SHARED:
        original = json.loads((A4/"plan.json").read_text())
        for name,value in plan.items():
            if name not in ("provenance","git"):
                assert json.loads(json.dumps(value))==original[name], name
        for f,sha in original["provenance"].items():
            if f not in ("test/leiden_a4.py","scripts/leiden_a4.sh"):
                assert base.digest(base.ROOT/f)==sha
        plan.update(arm=ARM,sampling="A1 Box selector and Box min/range for both A3-3 LR and HR, no clipping",
                    inference="Acquired LR min/range or unfiltered Box min/range; no HR-derived calibration on native",
                    sample_sha256=sample_hashes(),strong_edges="ROI top decile of absolute reference SI differences, both endpoints masked",
                    a4={f:base.digest(A4/f) for f in ("plan.json","paired.csv","decoder.pt")})
        assert plan["a4"]["decoder.pt"]==json.loads((A4/"summary.json").read_text())["checkpoint"]
    path = OUT/"plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(plan))
    else:
        base.save(path,plan)
    return prior,params


def response(params,axes):
    mapped = params.copy()
    if 2 not in axes:
        mapped[2] = params[axes[0]]
    mapped[list(axes)] = params[2]
    return mapped


def batches(ref,axes,scale,params,rng):
    box = base.degrade(ref,axes,scale)
    selector,gain,offset = base.normalize(box)
    filtered = a3.apply(box,response(params,axes),3)
    if SHARED:
        low = (filtered-offset)/gain
    else:
        low,gain,offset = base.normalize(filtered)
    target = (ref-offset)/gain
    threshold = .1*np.percentile(selector[selector>0],99)
    for j in range(8):
        # Only the unfiltered Box selector is allowed to advance the A1 RNG.
        old_crop,idx,y,origin = base.patch(selector,target,rng,threshold,j%4==0,"cpu")
        start = origin.numpy()[::-1]
        region = tuple(slice(i,i+n) for i,n in zip(start,old_crop.shape))
        assert np.shares_memory(old_crop,selector) and np.array_equal(old_crop,selector[region])
        yield low[region],idx,y,origin,low.shape


def train(net,rows,params,smoke=False):
    head = copy.deepcopy(net.decoder).requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(),lr=1e-5)
    guard = base.UpdateGuard()
    path = OUT/"decoder.pt"
    start = 0
    if path.exists() and not smoke:
        saved = torch.load(path,map_location="cpu",weights_only=True)
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["opt"])
        start = saved["epoch"]
    for epoch in range(start,6):
        rng = np.random.default_rng(4300+epoch)
        losses = []
        positions = hashlib.sha256()
        for i,index in enumerate(rng.permutation(len(rows))):
            ref,_ = base.reference(rows[index])
            axes = base.AXES[(i//3+epoch)%len(base.AXES)]
            tag = base.TRAIN_SCALES[(i+epoch)%3]
            for crop,idx,y,origin,shape in batches(ref,axes,base.SCALES[tag],params,rng):
                positions.update(origin.numpy().tobytes()+idx.numpy().tobytes())
                with torch.no_grad():
                    feat = base.encode(net.encoder,crop,"cpu")
                    q,_ = base.sample_features(feat,idx,feat.new_tensor(ref.shape[::-1]),
                                               feat.new_tensor(shape[::-1]),origin)
                opt.zero_grad(set_to_none=True)
                pred = head(q)
                if not losses and epoch == 0:
                    torch.testing.assert_close(pred,net.decoder(q))
                loss = base.F.l1_loss(pred.flatten(),y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),float("inf"),error_if_nonfinite=True)
                guard.step(opt)
                losses.append(loss.item())
                if smoke and len(losses)==3:
                    assert any(not torch.equal(a,b) for a,b in zip(head.parameters(),net.decoder.parameters()))
                    print("Smoke passed",rows[index]["subject"],losses,flush=True)
                    return head
            if i==0 or (i+1)%12==0:
                print(ARM,"epoch",epoch+1,"cases",i+1,"L1",np.mean(losses),flush=True)
        assert len(losses)==768 and all(int(v["step"])==(epoch+1)*768 for v in opt.state.values())
        if SHARED:
            assert positions.hexdigest()==sample_hashes()[epoch+1], "Sampling drift relative to A4"
        base.atomic_save(dict(epoch=epoch+1,head=head.state_dict(),opt=opt.state_dict()),path)
        print("Checkpoint",epoch+1,"sample SHA256",positions.hexdigest(),flush=True)
    return head.eval().requires_grad_(False)


def evaluate(row,encoder,heads,key,old):
    s = row["subject"]
    folder = OUT/"paired"/s
    folder.mkdir(parents=True,exist_ok=True)
    ref,aff = base.reference(row)
    if s in base.NATIVE:
        src = base.LEIDEN/s
        tri = base.nib.load(src/"TrilinearOff.nii.gz").get_fdata(dtype=np.float32)
        mask = base.head_mask(tri)&(ref>0)
        roi = np.s_[40:120,40:120,70:100]
        window = json.loads((src/"geometry.json").read_text())["window"]
        member = json.loads((base.LEIDEN/"plan.json").read_text())["series"][s]["acq-lowres"]
        with zipfile.ZipFile(base.RAW/"leiden_v5.zip") as archive:
            img = base.image(archive,member)
            native = base.normalize(img.get_fdata(dtype=np.float32))[0]
        ratio = np.array(native.shape)/ref.shape
        grid = np.diag([*ratio,1.])
        grid[:3,3] = (ratio-1)/2
        np.testing.assert_allclose(img.affine@grid,aff,atol=2e-5)
        tags = ["native","x3p64"]
    else:
        ref = base.normalize(ref)[0]
        mask = base.head_mask(ref)
        window = np.percentile(ref[mask],[1,99])
        points = np.array(np.where(mask))
        roi = tuple(slice(int(a+u*(b-a)),int(a+v*(b-a))) for a,b,u,v in
                    zip(points.min(1),points.max(1),(.24,.18,.50),(.76,.82,.91)))
        tags = list(base.SCALES)
    for tag in tags:
        marker = folder/(tag+".json")
        if marker.exists():
            yield from json.loads(marker.read_text())
            continue
        if tag=="native":
            low,gain,offset = native,1.,0.
        else:
            low,gain,offset = base.normalize(base.degrade(ref,(2,),base.SCALES[tag]))
        x = torch.from_numpy(low.T)[None,None]
        interp = base.F.interpolate(x,size=ref.shape[::-1],mode="trilinear",align_corners=False)[0,0].numpy().T
        volumes = {"Trilinear":interp*gain+offset,"Official":np.load(OLD/"A0"/s/(tag+"_Official.npy"))}
        for name,v in base.infer(encoder,heads,low,ref.shape,"cpu").items():
            volumes[name] = v*gain+offset
        if tag=="native":
            np.testing.assert_allclose(interp,tri,atol=2e-6)
            prior = base.nib.load(OLD/"paired"/s/"A1.nii.gz")
            np.testing.assert_allclose(prior.affine,aff,atol=2e-5)
            np.testing.assert_allclose(volumes["A1"],prior.get_fdata(dtype=np.float32),atol=5e-5,rtol=0)
            if SHARED:
                archived = base.nib.load(A4/"paired"/s/"A4.nii.gz")
                np.testing.assert_allclose(archived.affine,aff,atol=2e-5)
                np.testing.assert_allclose(volumes["A4"],archived.get_fdata(dtype=np.float32),atol=5e-5,rtol=0)
            base.nib.save(base.nib.Nifti1Image(volumes[ARM],aff),folder/(ARM+".nii.gz"))
        scores = []
        for name,v in volumes.items():
            values = base.metrics(v,ref,mask,roi)
            assert np.isfinite(v).all() and np.isfinite(list(values.values())).all()
            if name!=ARM:
                prev = old[s,tag,name]
                for k,val in values.items():
                    np.testing.assert_allclose(val,float(prev[k]),atol=2e-6,rtol=0)
            if SHARED:
                m = mask[roi]
                valid = m[:,:,1:] & m[:,:,:-1]
                g = np.diff(ref[roi],axis=2)[valid]
                strong = abs(g)>=np.percentile(abs(g),90)
                e = np.diff(v[roi],axis=2)[valid]-g
                values["SI_strong_MAE"] = float(abs(e[strong]).mean())
                values["ROI_centered_MAE"] = float(abs((v-ref)[roi][m]-values["ROI_bias"]).mean())
                assert np.isfinite(list(values.values())).all()
            scores.append(dict(subject=s,input=tag,scale=ref.shape[2]/low.shape[2],method=name,**values))
        volumes["Reference"] = ref
        base.panel(folder/(tag+".png"),volumes,{"Trilinear":"Trilinear",**key,"Reference":"Reference"},
                   roi,f"{s}  |  {tag}  |  SI scale {ref.shape[2]/low.shape[2]:.3f}",window)
        base.save(marker,scores)
        print("Paired",s,tag,"baseline replay passed",flush=True)
        yield from scores


def model():
    torch.manual_seed(42)
    net = base.ArSSR("RDN",128,4,256)
    net.load_state_dict(torch.load(base.WEIGHT,map_location="cpu",weights_only=True))
    net.eval().requires_grad_(False)
    net.encoder.to(memory_format=torch.channels_last_3d)
    ck = torch.load(OLD/"paired.pt",map_location="cpu",weights_only=True)
    assert ck["epoch"]==6 and all(int(v["step"])==4608 for v in ck["A1_opt"]["state"].values())
    a1 = copy.deepcopy(net.decoder)
    a1.load_state_dict(ck["A1"])
    return net,a1


def main():
    if (OUT/"summary.json").exists():
        raise FileExistsError("Completed run")
    prior,params = protocol()
    net,a1 = model()
    train(net,prior["train"][:1],params,smoke=True)
    rows = [dict(subject=s) for s in base.NATIVE]+prior["val"]
    methods = ["Official","A1","A4"]+(["A4.1"] if SHARED else [])
    keyfile = OUT/"review_key.json"
    if not keyfile.exists():
        rng = secrets.SystemRandom()
        base.save(keyfile,{r["subject"]:dict(zip("ABCD",rng.sample(methods,len(methods)))) for r in rows})
    keys = json.loads(keyfile.read_text())
    reader = OUT/"reader.csv"
    if not reader.exists():
        base.write_csv(reader,[dict(subject=r["subject"],input=t,preferred="",sulci="",artifacts="",notes="")
            for r in rows for t in (["native","x3p64"] if r["subject"] in base.NATIVE else base.SCALES)])
    old = {(r["subject"],r["input"],r["method"]):r for r in base.read((A4 if SHARED else OLD)/"paired.csv")}
    heads = {"A1":a1}
    if SHARED:
        ck = torch.load(A4/"decoder.pt",map_location="cpu",weights_only=True)
        assert ck["epoch"]==6 and all(int(v["step"])==4608 for v in ck["opt"]["state"].values())
        heads["A4"] = copy.deepcopy(net.decoder)
        heads["A4"].load_state_dict(ck["head"])
    head = train(net,prior["train"],params)
    heads[ARM] = head
    scores = []
    for row in rows:
        assert sorted(keys[row["subject"]].values())==sorted(methods)
        scores.extend(evaluate(row,net.encoder,heads,keys[row["subject"]],old))
        base.write_csv(OUT/"paired.csv",scores)
    assert len(scores)==40*(len(methods)+1) and len(list((OUT/"paired").glob("*/*.png")))==40
    base.save(OUT/"summary.json",dict(steps=4608,conditions=40,rows=len(scores),
                                    checkpoint=base.digest(OUT/"decoder.pt"),reader="pending"))
    print(ARM,"complete",flush=True)


if __name__=="__main__":
    main()
