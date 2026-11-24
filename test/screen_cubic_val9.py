"""Paired x2 validation screen using frozen HCP-RDN, one record per subject."""
import csv
import json
from pathlib import Path
from compare_lr_operators import ROOT, arrays, digest, predict, score, F, np, torch, ndimage, plt, scipy

OUT = ROOT/'data/runs/rdn_cubic_val9_v1'
OLD = ROOT/'data/runs/ixi491_lr_operator_v1'


def save(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def evaluate(row):
    d1, ref = arrays(row,2)
    ref = np.ascontiguousarray(ref)
    labels,_ = ndimage.label(ref>.1*np.percentile(ref[ref>0],99))
    mask = ndimage.binary_fill_holes(labels==1+np.bincount(labels.ravel())[1:].argmax())
    mid,h,w = len(ref)//2,*ref.shape[1:]
    roi = np.s_[h//5:h//5+72,w//2-36:w//2+36]
    hr = ref[mid,::-1][roi]
    fig,axes = plt.subplots(2,5,figsize=(12,5),constrained_layout=True)
    records = []
    for i,name in enumerate(('D1','Cubic')):
        lr = d1 if i==0 else ndimage.zoom(ref,.5,order=3,grid_mode=True,mode='reflect')
        assert lr.shape==d1.shape
        x = torch.from_numpy(lr.copy())[None,None]
        base = F.interpolate(x,size=ref.shape,mode='trilinear',align_corners=False)[0,0].numpy()
        sr = predict(x,ref.shape,'RDN')
        bp,sp = [v[mid,::-1][roi] for v in (base,sr)]
        records.append(dict(operator=name,interp=score(base,ref,mask,roi),sr=score(sr,ref,mask,roi)))
        native = lr[mid//2].repeat(2,0).repeat(2,1)[::-1][roi]
        for j,(ax,img) in enumerate(zip(axes[i],(native,bp,sp,hr,sp-hr))):
            ax.imshow(img,cmap='RdBu_r' if j==4 else 'gray',vmin=-.12 if j==4 else 0,
                      vmax=.12 if j==4 else 1,interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            if i==0:
                ax.set_title(('LR (nearest)','Trilinear','HCP RDN','Reference','SR minus HR')[j])
        axes[i,0].set_ylabel(name)
    fig.suptitle(f"{row['subject']} ({row['site']}) | x2 | cell-centered | common window [0,1]")
    fig.savefig(OUT/(row['subject']+'.png'),dpi=140)
    plt.close(fig)
    return records


def main():
    src = ROOT/'data/runs/e2_formal_v1/plan.json'
    val = json.loads(src.read_text())['val']
    weight = digest(ROOT/'data/weights/ArSSR/ArSSR_RDN.pkl')
    assert weight==json.loads((OLD/'plan.json').read_text())['weights']
    assert len(set(r['subject'] for r in val))==len(val)==9 and all(r['split']=='val' for r in val)
    dependencies = [Path(__file__),Path(__file__).with_name('compare_lr_operators.py'),Path(__file__).with_name('compare_hcp_encoders.py'),
                    *(ROOT/'scripts'/s for s in ('formal_e2.py','short_e1.py','heldout_ixi.py'))]
    plan = dict(val=val,weight=weight,code={p.name:digest(p) for p in dependencies},
                input_hash={r['subject']:digest(ROOT/'data'/r['path_relative_to_data']) for r in val},
                val_plan=digest(src),torch=str(torch.__version__),scipy=scipy.__version__,scale=2,
                operators=['D1','scipy cubic grid_mode=True reflect'],normalization='shared per-subject D1 minmax',
                primary='paired subject mean foreground MAE; compare interpolation gain vs RDN gain',
                look=['IXI484','IXI491',min(r['subject'] for r in val if r['site']=='IOP')],
                reuse_491=digest(OLD/'results.json'))
    manifest = OUT/'plan.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==plan
    else:
        save(manifest,plan)
    paired = []
    scores = []
    for r in sorted(val,key=lambda r:(r['subject'] not in plan['look'],r['subject'])):
        subject = r['subject']
        p = OUT/(subject+'.json')
        if not p.exists():
            print('Processing',subject,flush=True)
            if subject=='IXI491':
                assert plan['input_hash'][subject]==json.loads((OLD/'plan.json').read_text())['source_sha256']
                records = [dict(operator=n,interp=v['interp'],sr=v['sr']) for n in ('D1','Cubic')
                           for v in json.loads((OLD/'results.json').read_text()) if v['scale']==2 and
                           v['operator']=={'D1':'D1','Cubic':'Cubic (D1 grid)'}[n]]
            else:
                records = evaluate(r)
            save(p,records)
        d,c = json.loads(p.read_text())
        for v in (d,c):
            for m in ('interp','sr'):
                scores.append(dict(subject=subject,site=r['site'],operator=v['operator'],method=m,**v[m]))
        a = d['interp']['foreground']-c['interp']['foreground']
        b = d['sr']['foreground']-c['sr']['foreground']
        paired.append(dict(subject=subject,site=r['site'],interp_gain=a,rdn_gain=b,additional_gain=b-a))
        print(f'Completed {len(paired)}/9 {subject}',flush=True)
    for file,rows in [('scores.csv',scores),('paired.csv',paired)]:
        with (OUT/file).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    save(OUT/'summary.json',{k:dict(mean=float(np.mean([r[k] for r in paired])),
                                   positive=sum(r[k]>0 for r in paired),n=len(paired))
                             for k in ('interp_gain','rdn_gain','additional_gain')})
    print('Screen complete',flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        main()
