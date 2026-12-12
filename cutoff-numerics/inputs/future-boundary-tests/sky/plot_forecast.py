"""Render the paper's sky figure from the supplied projected spectra and thresholds."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
data = np.genfromtxt(HERE/"final_stress_spectra.csv", delimiter=",", names=True)
scenarios = np.genfromtxt(HERE/"sky_scenarios.csv", delimiter=",", names=True)
alphas = np.unique(data["alpha"])
plt.rcParams.update({"font.size": 9, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False})
fig, (left,right) = plt.subplots(1,2,figsize=(8.1,3.5),layout="constrained")
colors = ["#216078","#ae4b27","#72569b"]
for alpha,color,ls in zip([4.,1e4,1e8],colors,["-","--","-."]):
    sel = (data["alpha"]==alpha)&(data["ell"]<=60)
    lab = "4" if alpha==4 else f"10^{{{round(np.log10(alpha))}}}"
    left.plot(data["ell"][sel], data["ratio_tensor"][sel], color=color,ls=ls,
              lw=2,label=rf"$\alpha={lab}$")
left.set(xscale="log",xlim=(2,60),ylim=(0,1.035),xlabel=r"Multipole $\ell$",
         ylabel=r"Primary tensor power $C_{\ell,\star}^{BB}/C_{\ell,0}^{BB}$")
left.set_xticks([2,3,5,10,20,40,60],["2","3","5","10","20","40","60"])
left.legend(frameon=False,loc="lower right",fontsize=8)
for (r,lens,label),color,ls in zip([(0.01,0,"Primary only"),(.001,1,r"Lensing, $r=10^{-3}$"),
                                     (.0001,1,r"Lensing, $r=10^{-4}$")],colors,["-","--","-."]):
    d=[]
    for alpha in alphas:
        block=data[(data["alpha"]==alpha)&(data["ell"]<=200)]
        s=block["tensor_C_ell_muK2"]*(r/.01)
        b=block["lensing_C_ell_muK2"]*lens
        g=s*(block["ratio_tensor"]-1)/(s+b)
        d.append(.5*np.dot(2*block["ell"]+1,g-np.log1p(g)))
    right.plot(alphas,d,color=color,ls=ls,lw=1.8,label=label)
    row=scenarios[(scenarios["r"]==r)&(scenarios["lensing_fraction"]==lens)][0]
    x=row["alpha_power50"]
    if np.isfinite(x):
        right.plot(x,np.exp(np.interp(np.log(x),np.log(alphas),np.log(d))),"D",ms=4.4,color=color)
right.axhline(4.5,color="#7b8083",ls=":",lw=.85,zorder=-1)
right.set(xscale="log",yscale="log",xlim=(1,1e8),ylim=(2e-7,150),
          xlabel=r"Boundary coupling $\alpha$",ylabel=r"$D_{\rm sky}$ (nats)")
right.set_xticks([1,1e2,1e4,1e6,1e8])
right.legend(frameon=False,loc="lower right",fontsize=7.5)
for ax in (left,right): ax.grid(axis="y",color="#c0c7ca",linewidth=.45,alpha=.65)
fig.savefig(HERE.parent/"sky_forecast.pdf")
