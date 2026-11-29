"""run_sensitivity.py -- one-at-a-time hyperparameter sensitivity for PARC-H.

Same population and call traces as run_revision.py (identical RNG stream);
PARC-H only, at CMR in {0.1, 0.5, 2, 8}. Usage: python run_sensitivity.py <seed> <out>
"""
import json, sys, time
import numpy as np
from engine import HexGrid, rw_kernel
import schemes_rev as V
from run_revision import (GRID_R, MEAN_RES, SIM_T, TRAIN_T, DAY, CMR_LIST, KINDS,
                          MIXW, arr, make)

SUB = [0.1, 0.5, 2.0, 8.0]
CONFIGS = [('alpha', 1.0), ('alpha', 10.0), ('w_profile', 0.0), ('w_profile', 0.2),
           ('w_profile', 0.5), ('n_slots', 6), ('n_slots', 24), ('kmax', 12), ('kmax', 30),
           ('mass', 0.99), ('mass', 0.999), ('R_max', 4), ('R_max', 8), ('T_max', 30.0),
           ('T_max', 120.0), ('resync_period', 12.0), ('resync_period', 48.0),
           ('resync_cost', 2.0), ('resync_cost', 5.0), ('lam_factor', 0.5),
           ('lam_factor', 2.0)]


def main(seed, out, n_users=20):
    grid = HexGrid(GRID_R)
    rng = np.random.default_rng(2000 + seed)
    users = []
    for _ in range(n_users):
        kind = KINDS[rng.choice(3, p=MIXW)]
        mob = make(grid, rng, kind)
        train = arr(mob.trace(TRAIN_T))
        test = arr(mob.trace(SIM_T, start=int(train[1][-1])))
        users.append((kind, train, test))
    calls = {}
    for cmr in CMR_LIST:
        calls[cmr] = [np.sort(rng.uniform(0, SIM_T, max(rng.poisson(cmr * SIM_T), 1)))
                      for _ in range(n_users)]
    cache = {}

    def models(kmax, alpha, n_slots):
        key = (kmax, alpha, n_slots)
        if key not in cache:
            cache[key] = ([(V.build_user_kernel(grid, tr, kmax, alpha=alpha),
                            V.build_profile(grid, tr, n_slots=n_slots, day_len=DAY))
                           for _, tr, _ in users], rw_kernel(grid, kmax))
        return cache[key]

    rows, t0 = [], time.time()
    for name, val in CONFIGS:
        kmax = val if name == 'kmax' else 20
        alpha = val if name == 'alpha' else 3.0
        ns = val if name == 'n_slots' else 12
        mdl, kern = models(kmax, alpha, ns)
        kw = dict(n_slots=ns)
        if name in ('w_profile', 'mass', 'R_max', 'T_max', 'resync_period', 'resync_cost',
                    'lam_factor'):
            kw[name] = val
        for cmr in SUB:
            for u, (kind, _, te) in enumerate(users):
                ku, pf = mdl[u]
                r = V.run_PARC(grid, te, calls[cmr][u], ku, pf, MEAN_RES, cmr,
                               mode='hybrid', rw_kernels=kern, **kw)
                rows.append(dict(seed=seed, cmr=cmr, user=u, kind=kind, param=name,
                                 value=val, cost=V.total_cost(r), miss=r['misses'],
                                 compl=r['compl'], fl=r['frac_learned'], R=r['mean_R']))
        print(f'seed={seed} {name}={val} done ({time.time()-t0:.0f}s)', flush=True)
    json.dump(rows, open(out, 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
