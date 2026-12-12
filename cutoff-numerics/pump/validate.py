"""Check the archived results, background identities and one fresh mode."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import brentq
from reconstruction import construct,tensor,scalar,NI,NF,QSTAR,P,E,AS,NS,R,QGRID
d=Path(__file__).resolve().parent

def require(ok,label):
    if not ok:raise ValueError(label)

for tag in ('reference','fine'):
    j=json.loads((d/(tag+'.json')).read_text())
    with open(d/(tag+'.csv')) as f:
        data=list(csv.DictReader(f))
    require(len(data)==len(QGRID)*7,'mode count')
    for key in ['r','n_s','A_s']:
        require(np.isclose(j[key],dict(r=R,n_s=NS,A_s=AS)[key],rtol=1.e-11,atol=0.),key)
    for name in ['scalar']+['tensor_%d_%d'%(n,w) for n in [8,12,16] for w in [1,3]]:
        group=[x for x in data if x['sector']=='scalar'] if name=='scalar' else [
            x for x in data if x['sector']=='tensor' and 'tensor_%d_%d'%(float(x['ln_x_start']),float(x['width']))==name]
        require(len(group)==len(QGRID),name)
        err=max(abs(float(x['error'])) for x in group)
        attr='max_scalar_error' if name=='scalar' else 'max_tensor_error'+name[6:]
        require(err==j[attr],attr)
    require(j['max_tensor_error_12_1']<1e-8 and j['max_scalar_error']<1e-8,tag)
qt=j['qt']; Q=QSTAR/qt
bg,env=construct(Q)
n=np.linspace(NI+.02,NF-.02,501)
step=1.e-5
h,w,e,X,u,c=env(n)
hm,wm,em,Xm,um,cm=env(n-step)
hp,wp,ep,Xp,up,cp=env(n+step)
y=n+np.log(h/(Q*w))
require(np.max(abs(np.log(e/E)/2+n-np.log(Q)-P*y))<1.e-11,'scalar pump')
require(np.max(abs((np.log(hp)-np.log(hm))/(2*step)+e))<1.e-8,'Hubble derivative')
require(np.max(abs((wp-wm)/(2*step)-(1-e)*w+1))<1.e-8,'conformal-time derivative')
require(np.max(abs((Xp-Xm)/(2*step)-u))<1.e-8,'inverse tensor pump')
require(np.min(c)>0. and np.max(c)<1.,'speed')
start=brentq(lambda z:env(z)[3]-12,NI,NF)
a,_=tensor(510/qt,env,start,1.,2.e-12)
b,_=scalar(510,qt,bg,2.e-12)
require(abs(a-1)<7.e-9 and abs(b-1)<1.e-10,'direct propagation')
print('Passed both archives, finite-difference checks and q=510. Errors',a-1,b-1)
