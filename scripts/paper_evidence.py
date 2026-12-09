"""Build paper evidence from frozen outputs, with no model fitting or test selection."""
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'data/runs'
OUT=RUN/'paper_evidence_v1'
OUT.mkdir(exist_ok=True)
paths={}
def source(name):
    p=RUN/name
    paths[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def load(name):
    return json.loads(source(name).read_text(encoding='utf8'))
def data(name):
    return pd.read_csv(source(name))

navy,blue,orange,teal,grey='#203647','#365C99','#B44C2E','#00786D','#647483'
colors=[grey,'#8961A7',blue,'#CB7940',teal]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A6B2BB',
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.frameon':False,'pdf.fonttype':42,
    'svg.fonttype':'none','svg.hashsalt':'ixi-leiden','axes.unicode_minus':True})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'))
    fig.savefig(OUT/(name+'.png'),dpi=300)
    if name=='01_methods':
        fig.savefig(OUT/(name+'.svg'))
        svg=(OUT/(name+'.svg')).read_text(encoding='utf8')
        svg=svg[svg.index('<svg '):].replace('<svg ','<svg role="img" aria-labelledby="title desc" style="width:100%;height:auto;min-width:900px" ',1)
        svg=svg.replace('<metadata>','<title id="title">ArSSR study design</title><desc id="desc">Coordinate decoding, training and evaluation cohorts, and RDN adaptation arms.</desc><metadata>')
        (OUT/(name+'.html')).write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>ArSSR study design</title><main style="max-width:1250px;margin:auto;overflow-x:auto">'+svg+'</main></html>',encoding='utf8')
    book.savefig(fig)
    plt.close(fig)

def methods():
    fig=plt.figure(figsize=(8.1,6.15))
    a=fig.add_axes([0,0,1,1],xlim=(0,100),ylim=(0,100))
    a.axis('off')
    def label(x,y,t,size=8,bold=False,c=navy,ha='left'):
        a.text(x,y,t,fontsize=size,ha=ha,va='center',color=c,weight='bold' if bold else 'normal')
    def box(x,y,w,h,t,sub,c):
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=0.9',fc=c+'0D',ec=c,lw=.85))
        label(x+w/2,y+h*.66,t,8.4,True,c,'center')
        label(x+w/2,y+h*.30,sub,7.6,False,navy,'center')
    def arrow(x,y,X,Y):
        a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1,color=grey,shrinkA=1,shrinkB=1))
    def title(y,t):
        label(2,y,t,10,True)
    title(97,'A   |   Arbitrary-scale reconstruction')
    for x,w,t,sub,c in [(2,17,'LR volume','LR min–max',grey),(23,19,'3D encoder','Feature lattice',blue),
        (46,22,'Feature sampling','Trilinear at q',blue),(72,26,'Coordinate decoder','MLP [feature, q] → Î(q)',teal)]:
        box(x,81,w,11,t,sub,c)
    for x in [19,42,68]:arrow(x,86.5,x+4,86.5)
    label(2,75.5,'Target voxel centers → normalized coordinates q',8.4,True)
    a.plot([43,85],[75.5]*2,color=grey,lw=1)
    for x in [57,85]:arrow(x,75.5,x,81)
    title(69,'B   |   Two training protocols and their evaluation sets')
    for y,t,u,v,w,s,z,c in [
        (54,'IXI T1  ·  96 train','D1 or D2','ResCNN–ArSSR + CNN¹','¹CNN at D1 ×2 only  ·  9 validation','I–II   IXI test  ·  57','Scale and degradation',blue),
        (41,'IXI T1  ·  same 96','Anisotropic box averaging','HCP–RDN initialization','A1 or B1  ·  fixed endpoint','III   IXI validation  ·  9','Through-plane ablation',teal),
        (28,'Leiden 3 T  ·  7 held out','Native 5 mm slice spacing','Frozen reconstruction','Linear, spline, Official, A1, B1','IV   Paired evaluation','Independent HR → LR frame',orange)]:
        box(2,y,26,10.5,t,u,c);box(32,y,32,10.5,v,w,c);box(68,y,30,10.5,s,z,c)
        arrow(28,y+5.25,32,y+5.25);arrow(64,y+5.25,68,y+5.25)
    title(23,'C   |   HCP–RDN adaptation on IXI')
    label(98,23,'Gray = frozen     Teal = learning rate',7.7,False,grey,'right')
    for x,w,k in [(20,30,'Shallow layers + RDB 1–7'),(51,31,'RDB 8 + fusion + output'),(83,15,'Decoder')]:
        label(x+w/2,18,k,8,True,navy,'center')
        for i,y in enumerate([13.7,8.9,4.1]):
            active=(x==83 and i>0) or (x==51 and i==2)
            a.add_patch(Rectangle((x,y-2),w,4,fc=teal if active else '#E3EAF0',lw=0))
            label(x+w/2,y,('1e−5' if x==83 else '1e−6') if active else 'Frozen',7.8,False,'white' if active else navy,'center')
    for t,y in zip(['Official','A1','B1'],[13.7,8.9,4.1]):label(3,y,t,8.4,True)
    save(fig,'01_methods')

def stats():
    global blind,adapt,leiden,paired
    blind=data('blind_v1/paired.csv')
    adapt=data('leiden_b1_v1/paired.csv')
    leiden=data('leiden_bspline_v1/paired.csv')
    confirm=data('leiden_confirm_v1/paired.csv')
    frac=data('fractional_d1_cubic_v2/scores.csv')
    mag=data('magdeburg_native_x2_v1/fidelity.csv')
    protocol=load('blind_v1/protocol.json')
    p=load('leiden_b1_v1/plan.json')['a1']
    train,val=[{a['subject'] for a in p[k]} for k in ('train','val')]
    test=set(protocol['subjects'])
    assert (len(train),len(val),len(test))==(96,9,57) and len(train|val|test)==162
    assert set(blind.subject)==test and set(adapt[adapt.subject.str.startswith('IXI')].subject)==val
    assert set(frac.subject)<=val
    hold=set(load('leiden_confirm_v1/plan.json')['subjects'])
    assert set(leiden.query("cohort=='confirmation'").subject)==hold and len(hold)==7
    assert not hold.intersection(adapt.subject)
    assert len(blind)==684 and len(adapt)==160 and len(leiden)==45 and len(confirm)==28
    for row in load('blind_v1/summary.json'):
        v=blind[(blind.domain==row['domain'])&(blind.scale==row['scale'])&(blind.method==row['method'])]
        assert len(v)==row['n']==57
        for k in ['foreground','full','ssim','psnr','nrmse','outside']:
            np.testing.assert_allclose(v[k].mean(),row[k],atol=1e-9)
    dev=adapt.query("input=='native'")
    for old in (confirm,dev):
        both=old.merge(leiden,on=['subject','method'],validate='one_to_one')
        assert len(both)==len(old)
        for k in set(confirm.columns)-{'subject','method'}:
            np.testing.assert_allclose(both[k+'_x'],both[k+'_y'],atol=2e-6,rtol=0)
    results=[]; effects=[]; details=[]
    rng=np.random.default_rng(20261208)
    def group(name,tag,df,n,metrics,comparisons):
        assert len(df)==n*df.method.nunique() and df.subject.nunique()==n
        idx=rng.integers(n,size=(20000,n)) if n>=7 else None
        for k in metrics:
            mat=df.pivot(index='subject',columns='method',values=k).sort_index()
            assert np.isfinite(mat.values).all()
            for m in mat:
                z=mat[m].to_numpy()
                results.append([name,tag,k,m,n,z.mean(),z.std(ddof=1),np.median(z),z.min(),z.max()])
            for c,b in comparisons:
                a=mat[c].to_numpy(); ref=mat[b].to_numpy()
                delta=a-ref
                ci=np.percentile(delta[idx].mean(1),[2.5,97.5]) if idx is not None else [None,None]
                win=delta>0 if k in ('psnr','ssim','SI_corr') else delta<0
                effects.append([name,tag,k,c,b,n,delta.mean(),*ci,int(win.sum()),int((delta==0).sum()),
                    100*delta.mean()/ref.mean() if k in ('foreground','full','ROI_MAE','SI_strong_MAE','foreground_MAE','roi') else None])
                details.extend([name,tag,k,c,b,s,u,v,u-v] for s,u,v in zip(mat.index,a,ref))
    for domain,s,arms in protocol['arms']:
        df=blind[(blind.domain==domain)&(blind.scale==s)]
        assert set(df.method)==set(arms)
        comps=[(k,'interp') for k in arms if k!='interp']
        if s==2:comps+=([('d1','cnn'),('multi','d1'),('d1','d2')] if domain=='D1' else [('d2','d1')])
        group('IXI_test',domain+' x'+str(float(s)),df,57,['foreground','full','outside','psnr','ssim','nrmse'],comps)
    metrics=['foreground_MAE','ROI_MAE','SI_strong_MAE','SI_difference_MAE','SI_corr','ROI_centered_MAE']
    comps=[('A1','Official'),('B1','A1'),('B1','Official'),('B1','Trilinear')]
    for tag in ['x2','x2p5','x3','x3p64']:
        group('IXI_val',tag,adapt[(adapt.input==tag)&adapt.subject.isin(val)],9,metrics,comps)
    for tag in ['native','x3p64']:
        group('Leiden_dev',tag,adapt[(adapt.input==tag)&~adapt.subject.isin(val)],2,metrics,comps)
    group('Leiden_holdout','native',leiden[leiden.subject.isin(hold)],7,metrics,
          comps+[('BSpline','Trilinear'),('Official','BSpline'),('B1','BSpline')])
    for (dom,s),df in frac.groupby(['domain','scale']):
        group('IXI_fractional',dom+' x'+str(s),df,3,['roi','foreground','ssim'],[('E2','Trilinear'),('HCP-RDN','E2')])
    cols=['cohort','condition','metric']
    pd.DataFrame(results,columns=cols+['method','n','mean','sd','median','min','max']).to_csv(OUT/'means.csv',index=False)
    paired=pd.DataFrame(effects,columns=cols+['candidate','baseline','n','delta','lo95','hi95','better','ties','change_pct'])
    paired.to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(details,columns=cols+['candidate','baseline','subject','value','reference_method_value','delta']).to_csv(OUT/'paired_values.csv',index=False)
    mag.to_csv(OUT/'magdeburg_case.csv',index=False)

    split_path=source('../processed/IXI/split_v1.csv')
    assert hashlib.sha256(split_path.read_bytes()).hexdigest()==protocol['split']
    split=pd.read_csv(split_path)
    assert split.subject.is_unique and split.split.value_counts().to_dict()=={'train':467,'test':57,'val':57}
    for k,ids in [('train',train),('val',val),('test',test)]:
        assert ids<=set(split.loc[split.split==k,'subject'])
    for n in ['e1_formal_v1/arssr','e1_formal_v1/cnn','e2_formal_v1','e3_formal_v1']:
        cfg=load(n+'/plan.json')
        assert cfg['split']==protocol['split']
        assert {row['subject'] for row in cfg['train']}==train
        assert {row['subject'] for row in cfg['val']}==val
    df=pd.read_csv(OUT/'paired_values.csv')
    sensitivity=[]
    for (m,c,b),z in df.query("cohort=='Leiden_holdout'").groupby(['metric','candidate','baseline']):
        assert z.subject.nunique()==len(z)==7
        loo=(z.delta.sum()-z.delta)/6
        sensitivity.append([m,c,b,z.delta.mean(),loo.min(),loo.max(),int((loo<0).sum())])
    pd.DataFrame(sensitivity,columns=['metric','candidate','baseline','mean_delta','loo_min','loo_max','negative_means']).to_csv(OUT/'leave_one_out.csv',index=False)
    s=pd.read_csv(OUT/'means.csv')
    for label,cohort,metrics,heads in [
        ('ixi','IXI_test',['foreground','full','psnr','ssim'],['FG MAE','Full MAE','PSNR (dB)','SSIM']),
        ('adaptation','IXI_val',['ROI_MAE','SI_strong_MAE','SI_corr'],['ROI MAE','Edge MAE','SI corr.']),
        ('leiden','Leiden_holdout',['foreground_MAE','ROI_MAE','SI_strong_MAE','SI_corr'],['FG MAE','ROI MAE','Edge MAE','SI corr.'])]:
        names={'interp':'Trilinear','d1':'ArSSR-D1','d2':'ArSSR-D2','multi':'ArSSR-Multi','cnn':'Residual CNN','BSpline':'B-spline (post hoc)'}
        tab=s[s.cohort==cohort].pivot(index=['condition','method'],columns='metric',values=['mean','sd'])
        lines=[r'\begin{tabular}{ll'+'r'*len(heads)+'}',r'\hline',' & '.join(['Input','Method']+heads)+r' \\',r'\hline']
        for (cond,m),row in tab.iterrows():
            cells=[cond.replace('p','.'),names.get(m,m)]
            for k in metrics:
                prec=2 if k=='psnr' else (4 if k in ('ssim','SI_corr') else 5)
                cells.append(f"{row['mean',k]:.{prec}f}"+r' $\pm$ '+f"{row['sd',k]:.{prec}f}")
            lines.append(' & '.join(cells)+r' \\')
        (OUT/(label+'.tex')).write_text('\n'.join(lines+[r'\hline',r'\end{tabular}'])+'\n',encoding='utf8')


def clean(ax,t):
    ax.set_title(t,loc='left',weight='bold',pad=9)
    ax.grid(axis='y',color='#DDE4E9',lw=.6)
    ax.set_axisbelow(True)
def scale_fig():
    fig,(a,b)=plt.subplots(1,2,figsize=(8.1,3.35))
    fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.22,wspace=.37)
    clean(a,'A   Shared weights across scales')
    clean(b,'B   Matched and mismatched inputs')
    for m,c,l in [('interp',grey,'Trilinear'),('multi',teal,'Multiscale ArSSR')]:
        z=blind[(blind.method==m)&(blind.domain=='D1')].pivot(index='subject',columns='scale',values='foreground')
        a.plot(z.columns,z.values.T*1000,c=c,alpha=.085,lw=.45)
        a.plot(z.columns,z.mean()*1000,'o-',c=c,label=l,lw=2,ms=5)
    a.set(xticks=[1.5,2,3],xlabel='D1 scale factor',ylabel='Foreground MAE (×10⁻³)')
    a.legend(loc='upper left',fontsize=7.7)
    for j,(m,l,c) in enumerate([('interp','Linear',grey),('d1','D1 training',blue),('d2','D2 training',orange)]):
        for i,dom in enumerate(['D1','D2']):
            v=blind[(blind.domain==dom)&(blind.scale==2)&(blind.method==m)].foreground.values*1000
            x=i+(j-1)*.21
            b.scatter(x+np.linspace(-.05,.05,len(v)),v,color=c,s=4,alpha=.36,edgecolors='none')
            b.plot(x,v.mean(),'D',color=c,ms=5,label=l if i==0 else None)
    b.set(xticks=[0,1],xticklabels=['D1 input','D2 input'],xlabel='Test degradation at ×2',ylabel='Foreground MAE (×10⁻³)')
    b.set_ylim(top=b.get_ylim()[1]*1.18)
    b.legend(ncol=3,loc='upper center',fontsize=7,columnspacing=.65,handletextpad=.1)
    fig.text(.5,.025,'IXI test cohort (n = 57)     •     Thin lines and dots show participants. Bold lines and diamonds show means.',ha='center',fontsize=8)
    save(fig,'02_ixi')
def ixival():
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.28))
    fig.subplots_adjust(left=.09,right=.98,top=.84,bottom=.24,wspace=.34)
    tags=['x2','x2p5','x3','x3p64']
    df=adapt[adapt.subject.str.startswith('IXI')]
    for a,k,title in zip(axes,['ROI_MAE','SI_strong_MAE'],['A   Regional intensity error','B   Strong through-plane edges']):
        clean(a,title)
        for m,c in zip(['Trilinear','Official','A1','B1'],[grey,blue,orange,teal]):
            y=df[df.method==m].groupby('input')[k].mean().loc[tags].values
            a.plot(range(4),y*1000,marker={'B1':'o','A1':'s','Trilinear':'^','Official':'D'}[m],
                ms=4.5,c=c,label=m,lw=1.45,ls='--' if m=='A1' else '-',mfc='white' if m=='A1' else c)
        a.set(xticks=range(4),xticklabels=['×2','×2.5','×3','×3.64'],ylabel='MAE (×10⁻³)',xlabel='Nominal through-plane scale')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
    fig.text(.09,.938,'IXI validation   /   9 participants   /   cell averaging along the superior–inferior axis',size=8.3)
    save(fig,'03_adaptation')

def paired_fig():
    fig,axes=plt.subplots(1,3,figsize=(8.1,3.55),sharey=True)
    fig.subplots_adjust(left=.184,right=.974,top=.78,bottom=.27,wspace=.21)
    for a,k,t in zip(axes,['foreground_MAE','ROI_MAE','SI_strong_MAE'],['A   Foreground','B   Fixed ROI','C   Strong SI edges']):
        a.axvline(0,c=grey,lw=.8)
        a.set_title(t,loc='left',weight='bold')
        z=leiden[leiden.cohort=='confirmation'].pivot(index='subject',columns='method',values=k)
        for j,(m,base,c) in enumerate([('BSpline','Trilinear','#8961A7'),('Official','BSpline',blue),('B1','BSpline',teal),('B1','A1',orange)]):
            v=(z[m]-z[base]).values*1000
            p=paired.query("cohort=='Leiden_holdout' and metric==@k and candidate==@m and baseline==@base").iloc[0]
            a.scatter(v,3-j+np.linspace(.09,.33,7),s=13,c=c,alpha=.8,edgecolors='none')
            a.plot([p.lo95*1000,p.hi95*1000],[2.91-j]*2,lw=1.65,c=c)
            a.plot(p.delta*1000,2.91-j,'D',ms=4,c=c)
        a.set(yticks=range(4),yticklabels=['B1 − A1','B1 − spline','Official − spline','Spline − linear'],ylim=(-.46,3.61))
        a.tick_params(axis='y',length=0)
        a.spines['left'].set_visible(False)
        a.set_xlabel('Δ MAE (×10⁻³)')
        a.locator_params(axis='x',nbins=4)
    fig.text(.03,.932,'Leiden 3 T   /   7 paired acquisitions',weight='bold',size=10)
    fig.text(.975,.932,'Lower error favors the first method  ←',ha='right',size=8.5)
    fig.text(.5,.059,'Dots: participants     •     Diamond: mean difference     •     Line: 95% paired bootstrap interval',ha='center',size=8)
    save(fig,'04_leiden')

def gallery():
    sys.path.append(str(ROOT/'data/cache/python39-nib'))
    import nibabel as nib
    df=leiden.query("cohort=='confirmation' and method=='Trilinear'").sort_values('ROI_MAE')
    subjects=df.subject.iloc[[3,6]].tolist()
    fig,axes=plt.subplots(4,6,figsize=(8.1,4.28),gridspec_kw={'height_ratios':[1,.41,1,.41]})
    fig.subplots_adjust(left=.055,right=.994,bottom=.066,top=.923,wspace=.035,hspace=.11)
    for i,s in enumerate(subjects):
        folder='leiden_confirm_v1/'+s+'/'
        window=load(folder+'geometry.json')['window']
        for j,m in enumerate(['Trilinear','BSpline','Official','A1','B1','Reference']):
            f=('leiden_bspline_v1/'+s+'/' if m=='BSpline' else folder)+m+'.nii.gz'
            img=nib.load(source(f))
            if j==0: affine=img.affine
            np.testing.assert_allclose(img.affine,affine,atol=2e-5)
            assert img.shape==(160,160,113)
            v=np.asarray(img.dataobj[80,:,:]).T
            for h,u in enumerate([v,v[70:100,40:120]]):
                a=axes[2*i+h,j]
                a.imshow(u,cmap='gray',origin='lower',interpolation='nearest',vmin=window[0],vmax=window[1])
                a.set_axis_off()
            axes[2*i,j].add_patch(Rectangle((39.5,69.5),80,30,fill=False,ec='#5CDBE2',lw=.7))
            if not i:axes[0,j].set_title('B-spline' if j==1 else m,size=8.6,weight='bold',pad=5)
        axes[2*i,0].text(-.13,.5,s,rotation=90,transform=axes[2*i,0].transAxes,ha='center',va='center',weight='bold')
    fig.text(.52,.022,'Sagittal slice at x = 80   /   Common window within each participant   /   Cyan boxes enlarged below',ha='center',fontsize=8)
    save(fig,'05_native')
    return subjects

if __name__=='__main__':
    stats()
    with PdfPages(OUT/'figures.pdf') as book:
        methods()
        scale_fig()
        ixival()
        paired_fig()
        selected=gallery()
    (OUT/'manifest.json').write_text(json.dumps(dict(seed=20261208,resamples=20000,
        contrast='candidate minus baseline; paired percentile bootstrap by subject within condition; descriptive only',
        gallery_selection='median and highest trilinear ROI MAE among seven, post hoc',subjects=selected,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=mpl.__version__,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),inputs=paths),indent=2))
    print('Verified four study components. Gallery:',selected)
