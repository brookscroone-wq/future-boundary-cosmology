"""Exercise the reported probability and mode calculations without downloads."""
from pathlib import Path
import hashlib,csv,tempfile,subprocess,shutil,os,sys,math
root=Path(__file__).resolve().parent
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
def run(path,script,*args):
    print("Running",script,*args,flush=True)
    out=subprocess.run([sys.executable,script,*map(str,args)],cwd=path,env=env,capture_output=True,text=True)
    if out.returncode:raise RuntimeError(out.stdout[-600:]+out.stderr[-900:])
def rows(file):
    with file.open() as stream:return list(csv.DictReader(stream))
def compare(ref,gen,names,eps=1.e-8):
    a,b=rows(ref),rows(gen)
    assert a and len(a)==len(b),ref
    for u,v in zip(a,b):
        for name in names:
            if not u[name] and not v[name]:continue
            assert abs(float(u[name])-float(v[name]))<eps,(ref,name,u[name],v[name])
if '--hash' in sys.argv:
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        digest,path=line.split('  ',1)
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
    print('Distribution checksums passed.')
with tempfile.TemporaryDirectory() as temp:
    tmp=Path(temp);s=root/'statcheck'
    run(root,'primary_benchmarks.py','--out',tmp/'primary_benchmarks.csv')
    compare(root/'primary_benchmarks.csv',tmp/'primary_benchmarks.csv',['alpha','b','kl_nats','power'])
    run(root,'tail_envelope.py','--out',tmp/'tail_envelope.csv')
    compare(root/'tail_envelope.csv',tmp/'tail_envelope.csv',['q_cut','ceiling','base'])
    run(root,'tail_class_check.py')
    run(s,'grid_check.py')
    run(s,'staircase.py','--core','../core','--out',tmp)
    run(s,'staircase_band.py','--tables','moments','--out',tmp)
    run(s,'staircase_class.py','--tables','moments','--out',tmp)
    run(s,'staircase_frozen.py','--core','../core','--tables','moments','--out',tmp)
    for name in ['pair','pair_band','staircase','staircase_band','staircase_class','staircase_frozen']:
        cols=(['pair_upper'] if 'pair' in name or name=='staircase_class' else [])+([] if 'pair' in name else ['size_bound','power'])
        compare(s/(name+'.csv'),tmp/(name+'.csv'),cols)
    for row in rows(tmp/'staircase_frozen.csv'):
        assert float(row['size_bound'])<.5*math.erfc(3/math.sqrt(2)) and float(row['power'])>.51
    if '--mc' in sys.argv:
        run(s,'staircase_mc.py','--core','../core','--out',tmp)
        for x in rows(tmp/'staircase_mc.csv'):assert abs(float(x['mc'])-float(x['analytic']))<5*float(x['se'])
    t=root/'tauchallenge'
    for tag,args in [('base',[]),('fine',['--fine'])]:
        shutil.copy(t/(tag+'_cov.npz'),tmp)
        run(t,'tau.py',*args,'--out',tmp)
        name=tag+'_summary.csv'
        compare(t/name,tmp/name,['power','six_size'])
    shutil.copytree(root/'pump',tmp/'pump')
    run(tmp/'pump','validate.py')
    run(tmp/'pump','uniform_exit.py')
    if '--planck' in sys.argv:
        shutil.copytree(root/'core',tmp/'core')
        run(tmp/'core','planck_test.py','--tag','refined','--path',root/'work'/'planck')
        for x,y in zip(rows(root/'core/refined_planck.csv'),rows(tmp/'core/refined_planck.csv'),strict=True):
            if math.isfinite(float(x['dlogL_sum'])):assert abs(float(x['dlogL_sum'])-float(y['dlogL_sum']))<1.e-6
print('PASS. The selected calculations reproduce from the supplied tables.')

