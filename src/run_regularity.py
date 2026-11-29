"""run_regularity.py -- (i) how PARC-H's routine-mobility advantage decays as the
Activity model's excursion noise rises, and (ii) behaviour drift: the shared
model is trained on one commute, then the subscriber's work anchor moves before
the evaluation window (the model is stale; it is not re-estimated).

Activity-only populations, seeds 0-1 (RNG 5000+seed), 20 subscribers each,
CMR in {0.1, 0.5, 2, 8}. Usage: python run_regularity.py <seed> <out>
"""
import json, sys, time
import numpy as np
from engine import HexGrid, ActivityMobility, rw_kernel
import schemes_rev as V
from run_revision import GRID_R, KMAX, MEAN_RES, SIM_T, TRAIN_T, DAY, arr

SUB = [0.1, 0.5, 2.0, 8.0]
SCEN = [('noise', 0.15), ('noise', 0.30), ('noise', 0.45), ('drift', 0.15)]


def main(seed, out, n_users=20):
    grid = HexGrid(GRID_R)
    kern = rw_kernel(grid, KMAX)
    rows, t0 = [], time.time()
    for scen, noise in SCEN:
        rng = np.random.default_rng(5000 + seed)
        rng_d = np.random.default_rng(9000 + seed)
        users = []
        for _ in range(n_users):
            mob = ActivityMobility(grid, rng, MEAN_RES, day_len=DAY, noise=noise)
            train = arr(mob.trace(TRAIN_T))
            if scen == 'drift':
                far = np.where((grid.dist[mob.home] >= 3) & (np.arange(grid.n) != mob.work)
                               & (grid.dist[mob.work] >= 2))[0]
                mob.work = int(far[rng_d.integers(len(far))])
                mob.path_hw = mob._path(mob.home, mob.work)
                mob.path_wh = mob.path_hw[::-1]
            test = arr(mob.trace(SIM_T, start=int(train[1][-1])))
            users.append((test, V.build_profile(grid, train, day_len=DAY),
                          V.build_user_kernel(grid, train, KMAX)))
        for cmr in SUB:
            calls = [np.sort(rng.uniform(0, SIM_T, max(rng.poisson(cmr * SIM_T), 1)))
                     for _ in range(n_users)]
            for u, (te, pf, ku) in enumerate(users):
                rec = dict(seed=seed, cmr=cmr, user=u, scen=scen, noise=noise)
                for D in [1, 2, 3, 4, 5, 6]:
                    rec[f'DB@{D}'] = V.total_cost(V.run_DB(grid, te, calls[u], D, kern, MEAN_RES))
                for mode, key in (('learned', 'PARC'), ('rw', 'PARCRW'), ('hybrid', 'PARCH')):
                    r = V.run_PARC(grid, te, calls[u], ku, pf, MEAN_RES, cmr, mode=mode,
                                   rw_kernels=kern)
                    rec[key] = V.total_cost(r)
                    rec[key + '_miss'] = r['misses']
                    rec[key + '_compl'] = r['compl']
                    rec[key + '_fl'] = r['frac_learned']
                rows.append(rec)
        print(f'seed={seed} {scen}/{noise} done ({time.time()-t0:.0f}s)', flush=True)
    json.dump(rows, open(out, 'w'))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
