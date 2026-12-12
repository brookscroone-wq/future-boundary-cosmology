"""Rebuild the four manuscript figures directly from the supplied tables."""
import numpy as np,csv,sys
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.special import ndtr
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FuncFormatter
from matplotlib.lines import Line2D
root=Path(__file__).parent
out=Path(sys.argv[1] if len(sys.argv)>1 else 'plots')
out.mkdir(exist_ok=True,parents=True)
def rows(file):
    with (root/file).open() as f:return list(csv.DictReader(f))
def save(fig,tag):
    fig.savefig(out/(tag+'.pdf'),bbox_inches='tight',pad_inches=.028)
    plt.close(fig)
blue='#185680'; teal='#077761';orange='#bc4d1e';gray='#586370';ink='#142631';mid='#788590'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'xtick.labelsize':7.4,'ytick.labelsize':7.4,
 'mathtext.fontset':'stix','axes.linewidth':.7,'axes.edgecolor':gray,'axes.labelcolor':ink,
 'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.right':False,'axes.spines.top':False,
 'axes.grid':True,'grid.color':'#dedfe2','grid.linewidth':.45,'axes.axisbelow':True,
 'xtick.major.width':.65,'ytick.major.width':.65,'legend.frameon':False,'pdf.fonttype':42,
 'axes.titleweight':'bold','axes.titlesize':8.5, 'lines.linewidth':1.25, 'axes.titlelocation':'left'})
def title(ax,letter,words):
    ax.set_title('('+letter+')  '+words,pad=6)
def logx(ax,x0,x1,ticks):
    ax.set_xscale('log');ax.set_xlim(x0,x1);ax.set_xticks(ticks);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
z=np.load(root/'core/refined.npz')
b=3.9865886514554; i=np.argmin(abs(z['knee']-b))
a=1e5; j=np.argmin(abs(z['alpha']-a));ell=z['ell']
f=z['f'][j,:,2]/z['gt'][0,:,2];g=z['gt'][i,:,2]/z['gt'][0,:,2]
q=np.linspace(.07,11,32000)
T=CubicSpline(*np.loadtxt(root/'core/stress_transfer.csv',skiprows=1,delimiter=',').T)
C2=9*.315**2*.685/16
fig=plt.figure(figsize=(7.02,2.45),layout='constrained')
spec=fig.add_gridspec(3,2,width_ratios=[1.14,1])
ax=fig.add_subplot(spec[:,0]);ax2=fig.add_subplot(spec[:2,1]);ax3=fig.add_subplot(spec[2,1])
ax.plot(q,1/(1+a*T(q)**2),c=blue,lw=1.05,label='Terminal weight')
ax.plot(q,np.sqrt((q**6+.75*C2)/(q**6+(.75+a)*C2)),c=teal,lw=2.3,label='Dust phase average')
ax.plot(q,1/np.sqrt(1+(b/q)**6),c=orange,ls=(0,(3,1.8)),lw=1.25,label='Primordial cutoff')
ax.set(xlim=(0,11),ylim=(-.025,1.05),xlabel=r'$q=k c_{\rm light}/H_0$',ylabel='Fraction of primordial power')
ax.legend(loc='lower right',fontsize=7,frameon=True,framealpha=.97,edgecolor='none')
title(ax,'a','Before projection')
ax2.plot(ell,f,c=blue,marker='o',ms=2.6,label='Terminal');ax2.plot(ell,g,c=orange,ls='--',lw=1.45,label='Primordial')
ax2.set(ylabel=r'$C_\ell^{BB}/C_{\ell,0}^{BB}$',ylim=(0,1.06),yticks=[0,.25,.5,.75,1])
ax2.legend(loc='lower right',fontsize=7)
title(ax2,'b','Primary B modes')
ax3.axhline(0,color=mid,lw=.7)
ax3.plot(ell,100*(f/g-1),'-o',color=ink,ms=2)
ax3.set(ylabel='Diff. (%)',xlabel=r'Multipole $\ell$')
for axis in (ax2,ax3):logx(axis,1.9,40,[2,3,5,10,20,40])
ax2.tick_params(labelbottom=False)
save(fig,'spectra')
print('mean-scale', (a*C2)**(1/6),'max residual',np.max(abs(f/g-1)),'F2',f[0],'G2',g[0])
d=np.genfromtxt(root/'pump/fine_background.csv',delimiter=',',names=True)
n=d['N'];t=d['cT_before_return']
start=CubicSpline(d['ln_x'],n)(12.)
v=np.clip(n-start,1.e-8,1-1.e-8)
w=np.exp(-1/v)/(np.exp(-1/v)+np.exp(-1/(1-v)))
t=np.exp((1-w)*np.log(t))
fig,axs=plt.subplots(2,1,figsize=(3.34,2.55),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.4,1]})
for ax in axs:
    ax.axvspan(start,start+1,alpha=.15,color=mid,lw=0)
    ax.set_xlim(-.8,15);ax.set_xticks([0,3,6,9,12,15])
ax=axs[0];ax.plot(n,t,color=blue);ax.set(ylabel=r'Tensor speed $c_{\rm T}$',ylim=(.46,1.04),yticks=[.5,.75,1])
ax.annotate('Return to unity',xy=(start+.5,.88),xytext=(5.6,.62),arrowprops=dict(arrowstyle='->',color=gray,lw=.75),fontsize=7)
ax=axs[1];ax.plot(n,d['eps']*1e3,c=teal);ax.set(ylabel=r'$10^3\epsilon$',xlabel=r'$N=\ln(a/a_t)$',ylim=(.50,.98))
save(fig,'pump')
fig,ax=plt.subplots(figsize=(3.36,2.42),layout='constrained')
for name,label,c,ls in [('liu_uniform','Cubic rational',orange,'-.'),('exp3_uniform','Exponential',teal,'--'),('smooth','Invariant state',blue,'-')]:
    if name=='smooth':
        d=np.genfromtxt(root/'inputs/future-boundary-tests/experiments/primary/joint_intervals.csv',delimiter=',',names=True)
        X=d['alpha_hi'];Y=d['combined_upper']
    else:
        d=np.genfromtxt(root/('priority/'+name+'.csv'),delimiter=',',names=True)
        X=d['alpha_high'];Y=d['NP96']
    print(name,'ceiling',np.max(Y));ax.loglog(X,Y*100,c=c,ls=ls,label=label,lw=1.1)
ax.axhline(100*ndtr(-3),c=gray,ls=':',lw=1.1,label='False-alarm limit')
ax.set(xlim=(1,1e8),ylim=(.105,9),xticks=10.**np.arange(0,9,2),yticks=[.15,.3,.6,1,2,4,8],xlabel=r'Penalty strength $\alpha$',ylabel='Power ceiling (%)')
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.legend(loc='upper left',bbox_to_anchor=(0.0,.78),fontsize=7,frameon=True,framealpha=1,edgecolor='none')
save(fig,'ceilings')
fig,(ax,ax2)=plt.subplots(1,2,figsize=(7.02,2.62),layout='constrained',gridspec_kw={'width_ratios':[1.18,1]})
ref=[r for r in rows('core/refined_frontier.csv') if float(r['r'])==.01 and float(r['alpha'])==1.e5]
U={float(r['eta_min']):float(r['pair_upper']) for r in ref}
L={float(r['minimum_scalar_fraction']):float(r['power']) for r in rows('boltzmann/tables/partial_summary.csv') if r['run']=='refined'}
L[0]=ndtr(-3);L[.5]=float([r for r in rows('statcheck/staircase.csv') if r['grid']=='refined' and float(r['h'])==.5][0]['power'])
ax.axhline(50,color=mid,ls='--',lw=.9);ax.axhline(100*ndtr(-3),color=mid,ls=':',lw=.9)
for i,h in enumerate(U):
    x=i
    ax.plot([x,x],[L[h]*100,U[h]*100],c='#91a2ab',lw=2.8)
    ax.scatter(x,U[h]*100,marker='_',s=84,lw=1.7,c=orange,zorder=4,label='Pair ceiling' if i==0 else None)
    ax.scatter(x,L[h]*100,s=18,edgecolor='white',linewidth=.4,c=blue,zorder=5,label='Achieved' if i==0 else None)
ax.set_yscale('log');ax.set(xlim=(-.43,len(U)-.57),ylim=(.096,143),xticks=range(len(U)),xticklabels=[f'{100*k:g}' for k in U],yticks=[.1,.3,1,3,10,30,50,100],ylabel='Power (%)',xlabel=r'Minimum scalar share $h$ (%)')
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.legend(loc='upper left',bbox_to_anchor=(0.0,.78),fontsize=7,frameon=True,framealpha=1,edgecolor='none')
title(ax,'a','All-scale linkage')
for file,label,c,ds in [('refined_0.5_staircase_cells.csv','All scales, 50%',blue,'-'),('refined_wide_staircase_cells.csv','One decade, 51%',teal,'--')]:
    d=np.genfromtxt(root/('statcheck/'+file),delimiter=',',names=True)
    ax2.step(d['lo'],100*d['size_bound'],where='post',c=c,ls=ds,lw=1.2,label=label)
ax2.axhline(100*ndtr(-3),c=orange,lw=1,ls=':',label='False-alarm limit')
ax2.set(xlim=(0,5),ylim=(0,.146),yticks=[0,.03,.06,.09,.12],xlabel=r'Primordial turnover $b$',ylabel='Cell size bound (%)')
ax2.legend(loc='lower right',fontsize=6.8,frameon=True,framealpha=.94,edgecolor='none',borderpad=.25)
title(ax2,'b','Composite calibration')
save(fig,'linkage')

