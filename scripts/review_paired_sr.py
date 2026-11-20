"""Render matched native middle slices without separate auto-windowing."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(official, modified):
    plan=json.loads((modified/'plan.json').read_text())
    assert plan['validation']==json.loads((official/'plan.json').read_text())['validation']
    for page in range(3):
        fig,axes=plt.subplots(3,6,figsize=(14,7),constrained_layout=True)
        for line,row in enumerate(plan['validation'][3*page:3*page+3]):
            name=row['subject']+'_slice.npz'
            with np.load(official/name) as a,np.load(modified/name) as b:
                ref=a['ref']; old=a['sr']; new=b['sr']
                assert np.array_equal(ref,b['ref'])
            # Native PSR inputs: change display order to superior-up, anterior-left.
            ref,old,new=(v[::-1,:] for v in (ref,old,new))
            h,w=ref.shape
            roi=np.s_[h//5:h//5+72,w//2-36:w//2+36]
            panels=(ref,ref[roi],old[roi],new[roi],abs(old-ref)[roi],abs(new-ref)[roi])
            titles=('Reference','Reference ROI','Official ROI','Bias 0.1 ROI','Official error','Bias 0.1 error')
            for i,(ax,im,title) in enumerate(zip(axes[line],panels,titles)):
                ax.imshow(im,cmap='gray' if i<4 else 'inferno',vmin=0,vmax=1 if i<4 else .15,interpolation='nearest')
                if i==0:
                    ax.add_patch(plt.Rectangle((w//2-36,h//5),72,72,fill=False,color='cyan'))
                ax.set_title(row['subject']+' | '+title,fontsize=9);ax.axis('off')
        fig.savefig(modified/f'paired_{page+1}.png',dpi=110);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('official',type=Path);parser.add_argument('modified',type=Path)
    args=parser.parse_args();main(args.official,args.modified)
