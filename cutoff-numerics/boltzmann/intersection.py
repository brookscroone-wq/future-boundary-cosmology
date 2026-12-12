"""Improve the composite test via independent least-favorable variances."""
import argparse,sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
from crosscheck import amplitude_kernel,project,write_rows
from shared_cutoff import scalar_kernel
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'inputs'/'experiments'/'primary'))
from power_bound import SignedLaw, SIZE

def C(c):
    return c[...,[0,3,3,1]].reshape(*c.shape[:-1],2,2)

def weights(target,pivot,null):
    wB=np.maximum(1./target[:,2]-1./pivot[:,2],0)
    wT=[]
    for a,b in zip(C(target),C(pivot)):
        e,v=eigh(a,b)
        wT.append(v*np.sqrt(np.maximum(1.-1/e,0.)))
    wT=np.array(wT)
    def evaluate(spectra):
        b=spectra[...,2]*wB
        t=np.linalg.eigvalsh(wT.swapaxes(-1,-2)@C(spectra)@wT)
        t=np.maximum(0.,t)
        return b,-t.reshape(*b.shape[:-1],-1)
    return evaluate(null),evaluate(target),evaluate(pivot)

def critical(law,p=SIZE):
    zz=brentq(lambda x:law.cdf_z(x)-p,-9.,1.,xtol=1.e-10)
    return law.mean+law.std*zz

def probability(law,x):
    return law.cdf_z((x-law.mean)/law.std)

def intersect(target,null,cuts,ip,order=48):
    n=2*np.arange(2,31)+1
    (b,t),(bt,tt),(bp,tp)=weights(target,null[ip],null)
    B=[SignedLaw(a,n,order=order) for a in b[1:]]
    T=[SignedLaw(x,np.repeat(n,2),order=order) for x in t]
    B0=SignedLaw(bp,n,order=order)
    T0=SignedLaw(tp,np.repeat(n,2),order=order)
    B1=SignedLaw(bt,n,order=order)
    T1=SignedLaw(tt,np.repeat(n,2),order=order)
    def probs(laws,v):
        return np.array([np.clip(probability(l,v),0.,1.) if abs(v-l.mean)<7*l.std else
                         (1. if v>l.mean else max(probability(l,l.mean-7*l.std),0.)) for l in laws])

    def trial(levelB,levelT,details=False):
        c=critical(B0,levelB); d=critical(T0,levelT)
        pB=probability(B1,c);pT=probability(T1,d)
        pb=np.r_[probs(B,c),1.]
        pt=probs(T,d)
        # A tiny numerical margin avoids relying on extreme tails.
        pb=np.minimum(1.,pb+1.e-9)
        pt=np.minimum(1.,pt+1.e-9)
        ib=np.argmax(pb*pt)
        ans=dict(pivot=cuts[ip],levelB=levelB,levelTE=levelT,worst_lo=cuts[ib],size_upper=max(pb*pt),B_power=pB,TE_power=pT,power=pB*pT,threshold_B=c,threshold_TE=d)
        if details:
            rows=[dict(lo=x,hi=y,pB=rb,pTE=rt,size_upper=rb*rt) for x,y,rb,rt in zip(cuts,np.r_[cuts[1:],np.inf],pb,pt)]
            j=min(ib+1,len(cuts)-1)
            return ans,rows,(bt,tt),(b[j],t[ib]),n
        return ans
    return trial

def camb_data(path,eta=1.0):
    x=np.load(path)
    s=x['gs'][:,:29,:]
    t=x['gt'][:,:29,:]
    target=s[0]+x['f'][np.argmin(abs(x['alpha']-1.e5)),:29,:]
    mask=x['knee']<=5
    return target,(eta*s+(1.-eta)*s[0]+t)[mask],x['knee'][mask]

def classic(data,s,t,step,order):
    cuts=np.unique(np.round(np.r_[0.,np.arange(0.,5.0,step),2.23,2.34,5.],10))
    endpoint=here/'inputs'/'sky'/'stress_transfer.csv'
    sk,K,s0,_,_=scalar_kernel(np.load(data/(s+'.npz')),endpoint,order)
    k,T2,Kt=amplitude_kernel(np.load(data/(t+'.npz')),endpoint,order)
    nums=[]
    for i in range(0,len(cuts),18):
        f=1/np.sqrt(1+(cuts[i:i+18,None]/sk)**6)
        nums.append((f@K.reshape(29*4,-1).T).reshape(len(f),29,4))
    gs=np.vstack(nums)
    gt=project(Kt,k,T2,cuts,'rival')[:,:29,:]
    tg=project(Kt,k,T2,[1.e5],'target')[0,:29,:]
    return s0+tg,gs+gt,cuts

def simulate(tg,env,n,cb,ct,draws):
    rng=np.random.default_rng(70861)
    count=np.zeros(2,dtype=int)
    for j in range(0,draws,5000):
        size=min(draws-j,5000)
        a=rng.chisquare(n,(size,len(n)))
        z=rng.chisquare(np.repeat(n,2),(size,2*len(n)))
        for i,(b,t) in enumerate([tg,env]):
            count[i]+=np.sum((a@b<cb)&(z@t<ct))
    return count/draws

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='CLASS npz directory. Omit to use saved score inputs.')
    p.add_argument('--camb',type=Path,default=here/'inputs'/'shared_low.npz')
    p.add_argument('--out',type=Path,default=here/'tables')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for code in ['base','fine','camb']:
        if code=='camb':
            target,null,cuts=camb_data(args.camb)
        elif args.data is None:
            inp=np.load(here/'tables'/('scores_'+code+'.npz'))
            target,null,cuts=[inp[x] for x in ['target','null','cuts']]
        else:
            settings=('scalar2','base',.02,6) if code=='base' else ('scalar3','fine',.01,8)
            target,null,cuts=classic(args.data,*settings)
        np.savez_compressed(args.out/('scores_'+code+'.npz'),target=target,null=null,cuts=cuts)
        for pivot,lvl in [(2.23,SIZE),(2.23,.02),(2.34,.022)]:
            ip=np.argmin(abs(cuts-pivot))
            analysis=intersect(target,null,cuts,ip,order=48)
            r,brackets,tg,env,n=analysis(lvl,lvl,True)
            if lvl==.022:
                write_rows(args.out/('intersection_'+code+'.csv'),brackets)
                mc_size=500000
                palt,psize=simulate(tg,env,n,r['threshold_B'],r['threshold_TE'],mc_size)
                print(code,'MC',palt,psize,flush=True)
                write_rows(args.out/('simulation_'+code+'.csv'),[dict(seed=70861,draws=mc_size,power=palt,artificial_size=psize)])
            other=intersect(target,null,cuts,ip,order=96)(lvl,lvl)
            assert max(abs(other[k]-r[k]) for k in ['power','size_upper'])<1.e-8
            assert r['size_upper']<SIZE
            print(code,lvl,r['pivot'],r['worst_lo'],r['size_upper'],r['power'],flush=True)
            rows.append(dict(code=code,**r))
    write_rows(args.out/'intersection_summary.csv',rows)
