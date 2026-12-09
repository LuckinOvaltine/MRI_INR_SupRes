"""B1: matched A1 Box training with the final RDN block and fusion/output unfrozen."""
import copy
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import zipfile

import numpy as np
import torch

import anisotropic_study as base
from leiden_a4 import model, sample_hashes

OLD = base.OUT
OUT = base.RUNS/"leiden_b1_v1"
TAIL = ("encoder.rdbs.7.", "encoder.gff.", "encoder.output.")
RATES = {"decoder": 1e-5, "encoder": 1e-6}


def protocol():
    assert (OLD/"plan.json").is_file()
    prior = base.manifest()
    check = json.loads((OLD/"summary.json").read_text())
    assert check["steps_per_arm"] == 4608 and check["checkpoint"] == base.digest(OLD/"paired.pt")
    files = [Path(__file__).resolve(), base.ROOT/"scripts/leiden_b1.sh",
             base.ROOT/"test/leiden_a4.py", base.ROOT/"scripts/update_guard.py",
             OLD/"plan.json", OLD/"paired.csv"]
    plan = dict(a1=json.loads((OLD/"plan.json").read_text()), checkpoint=check["checkpoint"],
                arm="B1", trainable=[*TAIL,"decoder."], adam=RATES, loss="L1",
                epoch_seeds=list(range(4300,4306)), sampling_sha256=sample_hashes(),
                device="cpu", threads=torch.get_num_threads(),
                evaluation="Leiden development native and Box x3p64, IXI val9 four Box scales",
                git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                files={str(p.relative_to(base.ROOT)):base.digest(p) for p in files})
    path = OUT/"plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(plan))
    else:
        base.save(path,plan)
    return prior


def check_changes(net, candidate):
    original = dict(net.named_parameters())
    changes = {}
    for name,p in candidate.named_parameters():
        delta = (p.detach()-original[name]).abs().max().item()
        if not p.requires_grad:
            assert delta == 0 and p.grad is None, name
        else:
            group = next(k for k in (*TAIL,"decoder.") if name.startswith(k))
            changes[group] = max(changes.get(group,0.),delta)
    assert len(changes)==4 and all(np.isfinite(v) and v>0 for v in changes.values())
    return changes


def train(net, rows, smoke=False):
    b1 = copy.deepcopy(net)
    assert len(b1.encoder.rdbs)==8
    for name,p in b1.named_parameters():
        p.requires_grad_(name.startswith((*TAIL,"decoder.")))
    groups = [dict(params=[p for p in getattr(b1,k).parameters() if p.requires_grad],lr=v)
              for k,v in RATES.items()]
    opt = torch.optim.Adam(groups)
    guard = base.UpdateGuard()
    path = OUT/"b1.pt"
    start = 0
    hashes = sample_hashes()
    if path.exists() and not smoke:
        saved = torch.load(path,map_location="cpu",weights_only=True)
        b1.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start = saved["epoch"]
        assert 1<=start<=6 and saved["sampling"]==hashes[start]
        assert [g["lr"] for g in opt.param_groups]==list(RATES.values())
        check_changes(net,b1)
    for epoch in range(start,6):
        rng = np.random.default_rng(4300+epoch)
        losses = []
        positions = hashlib.sha256()
        for i,index in enumerate(rng.permutation(len(rows))):
            ref,_ = base.reference(rows[index])
            axes = base.AXES[(i//3+epoch)%len(base.AXES)]
            tag = base.TRAIN_SCALES[(i+epoch)%3]
            low,gain,offset = base.normalize(base.degrade(ref,axes,base.SCALES[tag]))
            target = (ref-offset)/gain
            threshold = .1*np.percentile(low[low>0],99)
            for j in range(8):
                crop,idx,y,origin = base.patch(low,target,rng,threshold,j%4==0,"cpu")
                positions.update(origin.numpy().tobytes()+idx.numpy().tobytes())
                opt.zero_grad(set_to_none=True)
                feat = base.encode(b1.encoder,crop,"cpu")
                q,_ = base.sample_features(feat,idx,feat.new_tensor(ref.shape[::-1]),
                                           feat.new_tensor(low.shape[::-1]),origin)
                pred = b1.decoder(q)
                if not losses and epoch==0:
                    with torch.no_grad():
                        torch.testing.assert_close(feat,base.encode(net.encoder,crop,"cpu"))
                        torch.testing.assert_close(pred,net.decoder(q))
                loss = base.F.l1_loss(pred.flatten(),y)
                assert torch.isfinite(loss)
                loss.backward()
                norms = [torch.nn.utils.clip_grad_norm_(g["params"],float("inf"),
                         error_if_nonfinite=True).item() for g in opt.param_groups]
                guard.step(opt)
                losses.append(loss.item())
                if smoke and len(losses)==3:
                    print("Smoke passed",rows[index]["subject"],losses,"grad norms",norms,
                          "max changes",check_changes(net,b1),flush=True)
                    return b1.eval().requires_grad_(False)
            if i==0 or (i+1)%12==0:
                print("B1 epoch",epoch+1,"cases",i+1,"L1",np.mean(losses),flush=True)
        assert len(losses)==768 and positions.hexdigest()==hashes[epoch+1], "Sampling drift"
        assert len(opt.state)==sum(len(g["params"]) for g in opt.param_groups)
        assert all(int(v["step"])==(epoch+1)*768 for v in opt.state.values())
        changes = check_changes(net,b1)
        base.atomic_save(dict(epoch=epoch+1,model=b1.state_dict(),opt=opt.state_dict(),
                              sampling=positions.hexdigest()),path)
        print("Checkpoint",epoch+1,positions.hexdigest(),changes,flush=True)
    return b1.eval().requires_grad_(False)


def evaluate(row,net,a1,b1,key,old):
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
        # A1 and B1 must never share the adapted feature volume.
        for name,enc,head in (("A1",net.encoder,a1),("B1",b1.encoder,b1.decoder)):
            v = base.infer(enc,{name:head},low,ref.shape,"cpu")[name]
            volumes[name] = v*gain+offset
        if tag=="native":
            np.testing.assert_allclose(interp,tri,atol=2e-6)
            prior = base.nib.load(OLD/"paired"/s/"A1.nii.gz")
            np.testing.assert_allclose(prior.affine,aff,atol=2e-5)
            np.testing.assert_allclose(volumes["A1"],prior.get_fdata(dtype=np.float32),atol=5e-5,rtol=0)
            base.nib.save(base.nib.Nifti1Image(volumes["B1"],aff),folder/"B1.nii.gz")
        scores = []
        for name,v in volumes.items():
            values = base.metrics(v,ref,mask,roi)
            assert np.isfinite(v).all() and np.isfinite(list(values.values())).all()
            if name!="B1":
                prev = old[s,tag,name]
                for k,val in values.items():
                    np.testing.assert_allclose(val,float(prev[k]),atol=2e-6,rtol=0)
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


def main():
    if (OUT/"summary.json").exists():
        raise FileExistsError("Completed run")
    prior = protocol()
    net,a1 = model()
    train(net,prior["train"][:1],smoke=True)
    rows = [dict(subject=s) for s in base.NATIVE]+prior["val"]
    methods = ["Official","A1","B1"]
    keyfile = OUT/"review_key.json"
    if not keyfile.exists():
        rng = secrets.SystemRandom()
        base.save(keyfile,{r["subject"]:dict(zip("ABC",rng.sample(methods,len(methods)))) for r in rows})
    keys = json.loads(keyfile.read_text())
    reader = OUT/"reader.csv"
    if not reader.exists():
        base.write_csv(reader,[dict(subject=r["subject"],input=t,preferred="",sulci="",artifacts="",notes="")
            for r in rows for t in (["native","x3p64"] if r["subject"] in base.NATIVE else base.SCALES)])
    old = {(r["subject"],r["input"],r["method"]):r for r in base.read(OLD/"paired.csv")}
    b1 = train(net,prior["train"])
    scores = []
    for row in rows:
        assert sorted(keys[row["subject"]].values())==sorted(methods)
        scores.extend(evaluate(row,net,a1,b1,keys[row["subject"]],old))
        base.write_csv(OUT/"paired.csv",scores)
    assert len(scores)==40*(len(methods)+1) and len(list((OUT/"paired").glob("*/*.png")))==40
    base.save(OUT/"summary.json",dict(steps=4608,conditions=40,rows=len(scores),
                                    checkpoint=base.digest(OUT/"b1.pt"),reader="pending"))
    print("B1","complete",flush=True)


if __name__=="__main__":
    main()
