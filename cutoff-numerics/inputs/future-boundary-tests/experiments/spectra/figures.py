"""Figures for the revision 4 follow-up note. Run from the spectra directory."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.stats import norm
from matplotlib.ticker import PercentFormatter
import json
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,
                     'axes.titleweight':'bold','axes.titlelocation':'left',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#acb5bc','xtick.color':'#45576a',
                     'ytick.color':'#45576a','text.color':'#162e43',
                     'axes.labelcolor':'#1f3a4a','pdf.fonttype':42})
teal='#008172'
rust='#bb4a2b'
slate='#173f61'
def pretty(ax):
    ax.grid(axis='y',alpha=.23)
    ax.set_axisbelow(True)
    ax.tick_params(direction='out',length=3)
data=np.load('baseline_bench.npz')
ell=data['ell']
a=data['alpha'][5]
qc=data['qc'][5]
true=data['ratios'][5]
smooth=data['trial'][5]
qgrid,t=np.loadtxt('stress_transfer.csv',delimiter=',',skiprows=1).T
ts=CubicSpline(qgrid,t)
q=np.linspace(.01,7.0,22000)
fig=plt.figure(figsize=(7.45,6.85),layout='constrained')
spec=fig.add_gridspec(3,1,height_ratios=[1.3,1.1,.85],hspace=.04)
ax=fig.add_subplot(spec[0]);pretty(ax)
ax.plot(q,1/(1+a*ts(q)**2),lw=1.7,label='Terminal penalty',color=slate)
ax.plot(q,(1+(qc/q)**6)**(-.5),lw=2,color=rust,ls='--',label='Smooth primordial turnover')
ax.set(xlim=(0,7),ylim=(-.03,1.05),ylabel='Surviving power',xlabel=r'Wavenumber $q=kc/H_0$')
ax.set_title('A    Primordial tensor power at the paper’s 50% benchmark',pad=7)
ax.legend(frameon=False,loc='lower right',fontsize=9)
ax=fig.add_subplot(spec[1]);pretty(ax)
ax.plot(ell[:12],true[:12],lw=1.4,ms=6,marker='o',color=slate,label='Terminal penalty')
ax.plot(ell[:12],smooth[:12],lw=1.6,ms=4,marker='x',color=rust,ls='--',label='Smooth turnover')
ax.set(ylim=(0,1.07),xlim=(1.7,13.3),ylabel='Power / flat reference',xticks=np.arange(2,14))
ax.set_title('B    After projection onto the same sky',pad=6)
ax.legend(frameon=False,loc='lower right',fontsize=9)
ax=fig.add_subplot(spec[2]);pretty(ax)
ax.bar(ell[:12],100*(true[:12]/smooth[:12]-1),color=[teal if r>1 else rust for r in true[:12]/smooth[:12]],width=.62)
ax.axhline(0,color='#555555',lw=.7)
ax.set(xlim=(1.7,13.3),xticks=np.arange(2,14),xlabel=r'Angular multipole $\ell$',ylabel='Relative gap',ylim=(-.58,.58))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=1))
ax.set_title('C    The largest relative gap across all 199 multipoles is below 0.46%',pad=6)
fig.savefig('projection.pdf')
fig.savefig('projection.png',dpi=140)
plt.close(fig)
d=np.load('baseline_sky.npz')
x=d['alpha']; mid=(x[1:]*x[:-1])**.5
f=d['ratios']; dof=2*d['ell']+1.
flat=.5*((f-1)-np.log(f)) @ dof
upper=np.loadtxt('baseline_ceilings.csv',delimiter=',',skiprows=1)
pair=np.array(json.load(open('pair_validation.json'))['curve'])
fig,axes=plt.subplots(2,1,figsize=(7.45,5.2),layout='constrained',sharex=True)
for ax in axes:
    pretty(ax)
    ax.set_xscale('log')
    ax.set_xlim(1,1e8)
    ax.axvline(a,color='#8a98a0',lw=1.,ls=':')
ax=axes[0]
ax.loglog(x,flat,color=slate,lw=2.,label='Distance to flat spectrum')
ax.loglog(mid,upper[:,2],color=rust,lw=1.7,label='Upper bound to a smooth rival')
ax.set_title('A    Expected separation depends on the comparison spectrum')
ax.set(ylabel='KL divergence (nats)',ylim=(1.e-8,2.e2))
ax.legend(frameon=False,loc='lower right',fontsize=9)
ax=axes[1]
ax.plot(mid,100*upper[:,4],color=rust,lw=1.7,label='Moment bound')
ax.plot(mid,100*pair,color=slate,lw=1.8,label='Likelihood-ratio bound')
ax.axhline(100*norm.sf(3),color=teal,lw=1.0,ls='--',label='False-alarm rate')
ax.set_title('B    Power ceilings when the smooth family is allowed')
ax.set(xlabel=r'Boundary coupling $\alpha$',ylabel='Rejection probability',ylim=(.105,.39))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=2))
ax.legend(frameon=False,loc='upper left',fontsize=9)
fig.savefig('power.pdf')
fig.savefig('power.png',dpi=140)
