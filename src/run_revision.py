"""run_revision.py -- unified, fully paired re-run for the revision.

One RNG stream per seed generates the population (identical draw order to
run_full.py / run_hybrid.py) and the call traces for ALL CMR points in order,
so every scheme -- baselines, PARC, PARC-RW, PARC-H, and every sweep variant --
is evaluated on identical mobility AND call traces.
Usage: python run_revision.py <seed> <out.json>
"""
import json, sys, time
import numpy as np
from engine import HexGrid, RandomWalk, GaussMarkov, ActivityMobility, rw_kernel
import schemes_rev as V

GRID_R, KMAX, MEAN_RES = 6, 20, 1.0
SIM_T, TRAIN_T, DAY = 240.0, 960.0, 24.0
CMR_LIST = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
GRIDS = dict(TB=[0.5, 1, 2, 3, 5, 8, 12, 20, 30], DB=[1, 2, 3, 4, 5, 6],
             MB=[1, 2, 3, 4, 6, 8, 12], PB=[0.80, 0.90, 0.95, 0.99])
KINDS = ['RandomWalk', 'GaussMarkov', 'Activity']
MIXW = [0.34, 0.33, 0.33]
CU_SWEEP = [2.0, 5.0, 20.0, 50.0]


def arr(tr):
    return (np.array([x[0] for x in tr]), np.array([x[1] for x in tr]))


def make(grid, rng, kind):
    if kind == 'RandomWalk':
        return RandomWalk(grid, rng, MEAN_RES)
    if kind == 'GaussMarkov':
        return GaussMarkov(grid, rng, MEAN_RES, alpha=0.75)
    return ActivityMobility(grid, rng, MEAN_RES, day_len=DAY)


def comp(r):
    return dict(upd=r['updates'], pol=r['polled'], miss=r['misses'],
                compl=r['compl'], rnd=r['rounds'])


def main(seed, out, n_users=20):
    grid = HexGrid(GRID_R)
    kern = rw_kernel(grid, KMAX)
    rng = np.random.default_rng(2000 + seed)
    users = []
    for _ in range(n_users):
        kind = KINDS[rng.choice(3, p=MIXW)]
        mob = make(grid, rng, kind)
        train = arr(mob.trace(TRAIN_T))
        test = arr(mob.trace(SIM_T, start=int(train[1][-1])))
        half = (train[0][train[0] <= TRAIN_T / 2], train[1][train[0] <= TRAIN_T / 2])
        users.append(dict(kind=kind, test=test,
                          prof=V.build_profile(grid, train, day_len=DAY),
                          ku=V.build_user_kernel(grid, train, KMAX),
                          prof_h=V.build_profile(grid, half, day_len=DAY),
                          ku_h=V.build_user_kernel(grid, half, KMAX)))
    rows, t0 = [], time.time()
    for cmr in CMR_LIST:
        lam = cmr / MEAN_RES
        calls = [np.sort(rng.uniform(0, SIM_T, max(rng.poisson(lam * SIM_T), 1)))
                 for _ in range(n_users)]
        for u, U in enumerate(users):
            tr, c = U['test'], calls[u]
            rec = dict(seed=seed, cmr=cmr, user=u, sid=f'{seed}-{u}', kind=U['kind'],
                       n_calls=len(c), n_moves=len(tr[0]), T=float(tr[0][-1]))
            for pv in GRIDS['TB']:
                rec[f'TB@{pv}'] = comp(V.run_TB(grid, tr, c, pv, kern, MEAN_RES))
            for pv in GRIDS['DB']:
                rec[f'DB@{pv}'] = comp(V.run_DB(grid, tr, c, pv, kern, MEAN_RES))
            for pv in GRIDS['MB']:
                rec[f'MB@{pv}'] = comp(V.run_MB(grid, tr, c, pv, kern, MEAN_RES))
            for pv in GRIDS['PB']:
                rec[f'PB@{pv}'] = comp(V.run_PB(grid, tr, c, U['prof'], pv, kern, MEAN_RES, day_len=DAY))
            for mode, key in (('learned', 'PARC'), ('rw', 'PARCRW'), ('hybrid', 'PARCH')):
                r = V.run_PARC(grid, tr, c, U['ku'], U['prof'], MEAN_RES, lam, mode=mode,
                               rw_kernels=kern)
                d = comp(r); d.update(sync=r['sync'], loc=r['loc_updates'], R=r['mean_R'],
                                      fl=r['frac_learned'], cycles=r['cycles'])
                rec[key] = d
            for cu in CU_SWEEP:
                for mode, key in (('learned', 'PARC'), ('hybrid', 'PARCH')):
                    r = V.run_PARC(grid, tr, c, U['ku'], U['prof'], MEAN_RES, lam, mode=mode,
                                   rw_kernels=kern, C_U=cu)
                    rec[f'{key}_CU{int(cu)}'] = comp(r)
            r = V.run_PARC(grid, tr, c, U['ku'], U['prof'], MEAN_RES, lam, mode='hybrid',
                           rw_kernels=kern, net_kernels=U['ku_h'], net_profile=U['prof_h'])
            rec['PARCH_desync'] = comp(r)
            rows.append(rec)
        print(f'seed={seed} cmr={cmr} done ({time.time()-t0:.0f}s)', flush=True)
    json.dump(rows, open(out, 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
