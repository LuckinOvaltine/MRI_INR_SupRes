"""Summarize paired whole-volume validation and verify the shared E1 x2 control."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/runs/e2_formal_v1'


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    subjects = [r['subject'] for r in plan['val']]
    rows = read(OUT/'paired.csv')
    keyed = {(r['subject'],float(r['scale']),r['method']): r for r in rows}
    assert len(keyed) == len(rows) == 54
    e1 = {(r['subject'],r['method']): r for r in read(ROOT/'data/runs/e1_formal_v1/review/paired.csv')}
    records = []
    fields = ('full','foreground','psnr')
    for scale in plan['scales']:
        def values(method):
            return np.array([[float(keyed[s,scale,method][k]) for k in fields] for s in subjects])
        sr, base = values('arssr'), values('trilinear')
        summary = dict(scale=scale, arssr=dict(zip(fields,sr.mean(0))),
                       trilinear=dict(zip(fields,base.mean(0))),
                       foreground_wins=int((sr[:,1]<base[:,1]).sum()),
                       full_wins=int((sr[:,0]<base[:,0]).sum()))
        if scale==2:
            base_e1 = np.array([[float(e1[s,'interp'][k]) for k in fields] for s in subjects])
            np.testing.assert_allclose(base,base_e1,rtol=1e-5,atol=1e-7)
            fixed = np.array([[float(e1[s,'arssr'][k]) for k in fields] for s in subjects])
            summary['multiscale_minus_e1_arssr'] = dict(zip(fields,(sr-fixed).mean(0)))
        records.append(summary)
    (OUT/'summary.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
