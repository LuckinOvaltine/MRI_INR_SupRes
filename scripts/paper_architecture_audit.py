"""Verify ArSSR parameter groups on CPU and plan post hoc IXI illustrations."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"data/runs"
OUT = RUN/"paper_architecture_v1"

def checkpoint(p, expected):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
    return torch.load(p, map_location="cpu", weights_only=True)

def audit():
    plan=json.loads((RUN/"leiden_b1_v1/plan.json").read_text())
    end=json.loads((RUN/"leiden_b1_v1/summary.json").read_text())
    base=checkpoint(ROOT/"data/weights/ArSSR/ArSSR_RDN.pkl",plan["a1"]["weight"])
    a=checkpoint(RUN/"anisotropic_arssr_v1/paired.pt",plan["checkpoint"])
    b=checkpoint(RUN/"leiden_b1_v1/b1.pt",end["checkpoint"])
    assert a["epoch"]==b["epoch"]==6 and end["steps"]==4608
    assert set(base)==set(b["model"])
    groups={"early":("encoder.sfe1.","encoder.sfe2.",*[f"encoder.rdbs.{i}." for i in range(7)]),
            "last":("encoder.rdbs.7.",),"fusion":("encoder.gff.",),"output":("encoder.output.",),"decoder":("decoder.",)}
    counts={}
    for group,prefixes in groups.items():
        keys=[k for k in base if k.startswith(prefixes)]
        diff=sum(not torch.equal(base[k],b["model"][k]) for k in keys)
        assert keys and (diff==0)==(group=="early")
        counts[group]=dict(parameters=sum(base[k].numel() for k in keys),tensors=len(keys),changed=diff)
    total=sum(x.numel() for x in base.values())
    assert total==sum(x["parameters"] for x in counts.values())
    assert all(k.startswith(tuple(plan["trainable"]))==(not k.startswith(groups["early"])) for k in base)
    n1=sum(v.numel() for v in a["A1"].values())
    assert n1==counts["decoder"]["parameters"]
    assert any(not torch.equal(base["decoder."+k],v) for k,v in a["A1"].items())
    n2=total-counts["early"]["parameters"]
    for opt,n in [(a["A1_opt"],n1),(b["opt"],n2)]:
        assert sum(v["exp_avg"].numel() for v in opt["state"].values())==n
        assert all(int(v["step"])==4608 for v in opt["state"].values())
    assert [g["lr"] for g in b["opt"]["param_groups"]]==[1e-5,1e-6]
    assert a["A1_opt"]["param_groups"][0]["lr"]==1e-5
    result=dict(total=total,A1=n1,B1=n2,groups=counts,steps=4608,official=plan["a1"]["weight"],a1=plan["checkpoint"],b1=end["checkpoint"])
    (OUT/"weights.json").write_text(json.dumps(result,indent=2))
    print(counts,total,n1,n2)

def examples():
    with (RUN/"blind_v1/paired.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["domain"]=="D1" and r["method"] in ("multi","interp")]
    t={(r["subject"],float(r["scale"]),r["method"]):r for r in rows}
    assert len(t)==len(rows)==342
    stats=[]
    for s in sorted({k[0] for k in t}):
        v=[s,t[s,2,"multi"]["site"]]
        for k in [1.5,2,3]:
            a,b=[float(t[s,k,m]["foreground"]) for m in ["interp","multi"]]
            v.append(100*(a-b)/a)
        stats.append(v+[float(np.mean(v[2:]))])
    with (OUT/"ixi_candidates.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["subject","site","gain_pct_x1p5","gain_pct_x2","gain_pct_x3","equal_scale_mean_pct","site_q75","illustration"])
        for site in sorted({v[1] for v in stats}):
            z=[v for v in stats if v[1]==site]
            q=np.percentile([v[-1] for v in z],75)
            pick=min(z,key=lambda v:(abs(v[-1]-q),v[0]))
            for v in z:w.writerow(v+[q,int(v==pick)])
            print(site,len(z),pick)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    audit()
    examples()
