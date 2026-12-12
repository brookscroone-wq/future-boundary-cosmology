"""Freeze the refined CAMB decision rule and apply to four sky calculations.
The standardized score threshold, whitening matrices and all cuts are held
fixed before changing the transfer tables. CLASS is converted to raw muK^2.
"""
from staircase import argparse,Path,np,Fourier,SIZE,write
p=argparse.ArgumentParser()
p.add_argument('--core',type=Path,default=Path('../core'))
p.add_argument('--tables',type=Path,default=Path('moments'))
p.add_argument('--out',type=Path,default=Path('.'))
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
rows=[]
from staircase import ch,whiten
n=np.arange(5,63,2);nt=np.repeat(n,2)
def tol(model,window):
 if model in ['shared','refined']:
  if window=='wide':
   d=np.load(args.tables/('moments_'+model+'.npz'))
   return d['target'][:29],d['low_null'],d['knees']
  d=np.load(args.core/(model+'.npz'))
  s=d['gs']; t=d['gt'];f=d['f'][np.flatnonzero(d['alpha']==1.e5)[0]]
  return (s[0]+f)[:29],(.5*s[0]+.5*s+t)[:,:29],d['knee']
 d=np.load(args.tables/('moments_class_'+model+'.npz'))
 return d['target'][:29]*2.7255e6**2,d['null_'+window]*2.7255e6**2,d['knees']
def cross(ref,window):
 t,q,k=tol(ref,window);p=np.argmin(abs(k-3.45))
 beta=np.maximum(1/t[:,2]-1/q[p,:,2],0)
 ratios,W=whiten(t,q[p]); W*=np.sqrt(np.maximum(1.-1./ratios,0.))[:,:,None]
 def coeffs(c):
  b=c[...,2]*beta
  te=np.maximum(np.linalg.eigvalsh(W@ch(c)@W.swapaxes(-2,-1)),0.)
  return b,-te.reshape(*b.shape[:-1],-1)
 def laws(t):
  b,w=coeffs(t)
  return Fourier(b,n),Fourier(w,nt)
 F,G=laws(t)
 x=-2+np.arange(211)/40.;y=np.maximum(-.70,-.09+.37*x)
 u=F.mean+F.sd*x;v=G.mean-G.sd*y
 def rate(f,g,alt=False):
  bx=np.ones_like(x) if f is None else np.maximum.accumulate(f.cumulative(u,not alt))
  ty=np.minimum.accumulate(g.cumulative(v,not alt))
  return float(np.diff(bx,prepend=0.)@ty)
 for model in ['shared','refined','base','fine']:
  t,q,k=tol(model,window)
  power=rate(*laws(t),True)
  b,c=coeffs(q)
  sizes=np.array([rate(Fourier(b[j+1],n) if j<len(k)-1 else None,Fourier(c[j],nt)) for j in range(len(k))])
  rows.append(dict(freeze=ref,window=window,evaluate=model,power=power,size_bound=sizes.max(),b_left=k[sizes.argmax()]))
  print(rows[-1],flush=True)
  assert power>.50 and sizes.max()<SIZE
for z in ['wide','all']:cross('refined',z)

write(args.out/'staircase_frozen.csv',rows)
