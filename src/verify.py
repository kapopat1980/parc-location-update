# Verify schemes_rev reproduces v1.4 hybrid_results (PARC, PARC-H) for seed 0 exactly
import json, numpy as np, sys
from engine import HexGrid, RandomWalk, GaussMarkov, ActivityMobility, rw_kernel
import schemes as S, schemes_rev as V
grid=HexGrid(6); kern=rw_kernel(grid,20)
H=json.load(open(sys.argv[1])); h={(r['seed'],r['cmr'],r['user']):r for r in H}
KINDS=['RandomWalk','GaussMarkov','Activity']; MIXW=[0.34,0.33,0.33]
def arr(tr): return (np.array([x[0] for x in tr]), np.array([x[1] for x in tr]))
def make(k,rng): return RandomWalk(grid,rng,1.0) if k=='RandomWalk' else GaussMarkov(grid,rng,1.0,alpha=0.75) if k=='GaussMarkov' else ActivityMobility(grid,rng,1.0,day_len=24.0)
seed=0; rng=np.random.default_rng(2000+seed); users=[]
for _ in range(20):
    k=KINDS[rng.choice(3,p=MIXW)]; m=make(k,rng); tr=arr(m.trace(960.)); te=arr(m.trace(240.,start=int(tr[1][-1])))
    users.append((k,te,S.build_profile(grid,tr),S.build_user_kernel(grid,tr,20)))
mx=0
for cmr in [0.1,0.25,0.5,1.0,2.0,4.0,8.0]:
    calls=[np.sort(rng.uniform(0,240.,max(rng.poisson(cmr*240.),1))) for _ in range(20)]
    if cmr not in (0.1,2.0,8.0): continue
    for u in range(0,20,4):
        k,te,pr,ku=users[u]
        p=V.run_PARC(grid,te,calls[u],ku,pr,1.0,cmr,mode='learned',rw_kernels=kern)
        q=V.run_PARC(grid,te,calls[u],ku,pr,1.0,cmr,mode='hybrid',rw_kernels=kern)
        r=h[(seed,cmr,u)]
        e=max(abs(V.total_cost(p)-r['PARC']),abs(V.total_cost(q)-r['PARCH']))
        mx=max(mx,e)
print('max abs diff vs published hybrid_results:',mx)
