"""Summarize paired MAE by seed; separate new subjects from the original three."""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def main(paths):
    reference=None
    for path in paths:
        plan=json.loads((path/'plan.json').read_text())
        subjects=[r['subject'] for r in plan['validation']]
        if reference is None: reference=subjects
        assert subjects==reference and len(set(subjects))==9
        rows=list(csv.DictReader((path/'validation.csv').open()))
        lookup={(r['subject'],r['model'],r['sampling']):r for r in rows}
        assert len(lookup)==len(rows)==45
        previous=set(plan['previous'])
        for model,key in [('arssr','foreground'),('arssr','full'),('cnn','foreground'),('cnn','full')]:
            for subset,ids in [('new',[s for s in subjects if s not in previous]),('all',subjects)]:
                values=lambda m,a:np.array([float(lookup[s,m,a][key]) for s in ids])
                center,broad=values(model,'center'),values(model,'broad')
                interp=values('trilinear','control')
                assert np.isfinite([center,broad,interp]).all()
                print(plan['seed'],model,key,subset,*(f'{x:.6f}' for x in (center.mean(),broad.mean(),interp.mean())),
                      'wins',sum(broad<center),'vs_interp',sum(broad<interp))


if __name__=='__main__':
    main(list(map(Path,sys.argv[1:])))
