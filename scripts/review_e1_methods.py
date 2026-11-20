"""Compare the median and highest validation foreground-MAE cases, without retraining."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from short_e1 import ROOT, ResidualCNN, F, infer, pair


def main(parent):
    plan=json.loads((parent/'plan.json').read_text())
    rows=list(csv.DictReader((parent/'validation.csv').open()))
    ranked=sorted((r for r in rows if r['model']=='arssr' and r['steps']=='768'),key=lambda r:float(r['foreground']))
    assert len(ranked)==9
    out=ROOT/'data/runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_e1_gallery')
    out.mkdir()
    net=ResidualCNN().cuda().eval()
    net.load_state_dict(torch.load(parent/'cnn_broad_768.pt',map_location='cpu',weights_only=True))
    results=[]
    for role,record in [('median',ranked[4]),('highest',ranked[-1])]:
        case=next(r for r in plan['validation'] if r['subject']==record['subject'])
        assert case['split']=='val'
        lr,ref=pair(case['path_relative_to_data'])
        tensor=torch.from_numpy(np.ascontiguousarray(lr))[None,None].cuda()
        with torch.inference_mode():
            base=F.interpolate(tensor,scale_factor=2,mode='trilinear',align_corners=False)
            chunks=[]
            for s in range(0,ref.shape[0],12):
                e=min(s+12,ref.shape[0]);a=max(0,s-3);tile=base[:,:,a:e+3]
                chunks.append((tile+net.detail(tile))[0,0,s-a:e-a].cpu().numpy())
            cnn=np.concatenate(chunks)
            sr=infer(tensor,ref.shape,32768,parent/'arssr_broad_768.pt')
            interp=base[0,0].cpu().numpy()
        scores={k:float(np.abs(v-ref).mean()) for k,v in [('cnn',cnn),('arssr',sr),('trilinear',interp)]}
        for k in ('cnn','arssr'):
            saved=next(r for r in rows if r['subject']==case['subject'] and r['model']==k and r['steps']=='768')
            assert abs(scores[k]-float(saved['full']))<1e-6
        mid=ref.shape[0]//2
        # Nearest repeat for display only; preserve visible LR pixels and matched FOV.
        low=np.repeat(np.repeat(lr[mid//2],2,0),2,1)
        planes=[a[::-1,:] for a in (low,interp[mid],cnn[mid],sr[mid],ref[mid])]
        fig,axes=plt.subplots(3,5,figsize=(13,8),constrained_layout=True)
        h,w=planes[-1].shape; roi=np.s_[h//5:h//5+72,w//2-36:w//2+36]
        for col,(plane,title) in enumerate(zip(planes,['LR (native pixels)','Trilinear','CNN','ArSSR','Reference'])):
            for row,img in enumerate([plane,plane[roi],abs(plane-planes[-1])[roi]]):
                ax=axes[row,col];ax.axis('off')
                if row==2 and col in (0,4): continue
                ax.imshow(img,cmap='inferno' if row==2 else 'gray',vmin=0,vmax=.15 if row==2 else 1,interpolation='nearest')
                if row==0:
                    ax.set_title(title);ax.add_patch(plt.Rectangle((w//2-36,h//5),72,72,fill=False,color='cyan'))
        fig.suptitle(f"{case['subject']} ({case['site']}) | {role} ArSSR foreground MAE | ROI absolute error: 0 to 0.15")
        fig.savefig(out/f"{role}_{case['subject']}.png",dpi=125);plt.close(fig)
        results.append(dict(subject=case['subject'],role=role,full_mae=scores))
    (out/'selection.json').write_text(json.dumps(dict(parent=str(parent),selection='rank 5 and 9 of 9 by ArSSR foreground MAE',cases=results),indent=2))
    print(out,results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent',type=Path)
    main(parser.parse_args().parent)
