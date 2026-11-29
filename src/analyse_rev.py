"""analyse_rev.py -- statistics, tables and figures for the revision.

Unit of analysis: the subscriber (n = 80 = 4 seeds x 20). Each subscriber is
observed at 7 CMR points on the same mobility trace, so the 560 observations
are repeated measures, not independent. Effects are computed on the per-
observation log cost ratio r = ln(cost_X / cost_Y):
  * primary:   subscriber-level mean of r over CMR points (n = 80); paired t
               and Wilcoxon signed-rank on it; reduction = 100*(1-exp(mean));
               the 95% CI is the t-interval of the same quantity, so effect,
               CI, t, d_z and the tests share one sign convention;
  * secondary: aggregate (ratio-of-totals) reduction with a subscriber-level
               cluster bootstrap CI;
  * sensitivity: linear mixed model r ~ 1 + (1 | subscriber);
  * per-CMR and per-class x CMR Wilcoxon tests with Holm correction.
Positive reduction always means the proposed scheme is cheaper.
"""
import json, glob, sys
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
CMRS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
GRIDS = dict(TB=[0.5, 1, 2, 3, 5, 8, 12, 20, 30], DB=[1, 2, 3, 4, 5, 6],
             MB=[1, 2, 3, 4, 6, 8, 12], PB=[0.80, 0.90, 0.95, 0.99])
BASE = ['TB', 'DB', 'MB', 'PB']
KINDS = ['RandomWalk', 'GaussMarkov', 'Activity']
rows = []
for f in sorted(glob.glob(f'{OUT}/main_*.json')):
    rows += json.load(open(f))
rows.sort(key=lambda r: (r['seed'], r['user'], r['cmr']))
SIDS = sorted({r['sid'] for r in rows})
N = len(rows)
rng = np.random.default_rng(12345)
R = {}   # everything reported goes here


def cost(rec, key, cu=10.0):
    c = rec[key]
    return cu * c['upd'] + c['pol']


def pcost(rec, key, cu=10.0):
    if cu == 10.0:
        return cost(rec, key, cu)
    return cost(rec, f'{key}_CU{int(cu)}', cu)


def global_param(s, cu=10.0, sub=None):
    sub = sub or rows
    tot = {pv: sum(cost(r, f'{s}@{pv}', cu) for r in sub) for pv in GRIDS[s]}
    return min(tot, key=tot.get)


def oracle_param(s, cmr, cu=10.0, sub=None):
    sub = [r for r in (sub or rows) if r['cmr'] == cmr]
    tot = {pv: sum(cost(r, f'{s}@{pv}', cu) for r in sub) for pv in GRIDS[s]}
    return min(tot, key=tot.get)


GP = {s: global_param(s) for s in BASE}
OP = {s: {c: oracle_param(s, c) for c in CMRS} for s in BASE}
R['global_param'] = GP
R['oracle_param'] = {s: {str(c): OP[s][c] for c in CMRS} for s in BASE}


def base_cost(r, s, framing, cu=10.0, gp=None, op=None):
    gp = gp or GP; op = op or OP
    pv = gp[s] if framing == 'B' else op[s][r['cmr']]
    return cost(r, f'{s}@{pv}', cu)


# ---------------------------------------------------------------- stats core
def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def compare(x, y, sids):
    """x = proposed costs, y = comparator costs, sids = subscriber id per obs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.log(x / y)
    us = sorted(set(sids)); sids = np.asarray(sids)
    rs = np.array([r[sids == s].mean() for s in us])
    n = len(rs); m = rs.mean(); sd = rs.std(ddof=1)
    t, pt = stats.ttest_1samp(rs, 0.0)
    pw = stats.wilcoxon(rs).pvalue if np.any(rs != 0) else 1.0
    ci = stats.t.interval(0.95, n - 1, loc=m, scale=sd / np.sqrt(n))
    # aggregate ratio-of-totals with cluster bootstrap
    xs = np.array([x[sids == s].sum() for s in us]); ys = np.array([y[sids == s].sum() for s in us])
    agg = 100 * (1 - xs.sum() / ys.sum())
    bs = []
    for _ in range(4000):
        k = rng.integers(0, n, n)
        bs.append(100 * (1 - xs[k].sum() / ys[k].sum()))
    # sign convention: reduction > 0  <=>  proposed cheaper  <=>  mean log-ratio < 0
    return dict(n=n, red=100 * (1 - np.exp(m)), ci=[100 * (1 - np.exp(ci[1])), 100 * (1 - np.exp(ci[0]))],
                t=float(-t), p_t=float(pt), p_w=float(pw), dz=float(-m / sd),
                agg=agg, agg_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                wins=float(np.mean(rs < 0)))


def lmm(x, y, sids):
    import pandas as pd, statsmodels.formula.api as smf
    d = pd.DataFrame(dict(r=np.log(np.asarray(x) / np.asarray(y)), g=sids))
    f = smf.mixedlm('r ~ 1', d, groups=d['g']).fit(reml=True)
    b = f.params['Intercept']; lo, hi = f.conf_int().loc['Intercept']
    return dict(red=100 * (1 - np.exp(b)), ci=[100 * (1 - np.exp(hi)), 100 * (1 - np.exp(lo))],
                p=float(f.pvalues['Intercept']))


def subset_tests(xf, yf, label):
    """per-CMR (Holm over 7) and per-class x CMR (Holm over 21) Wilcoxon."""
    out = dict(cmr={}, cls={})
    ps, keys = [], []
    for c in CMRS:
        sub = [r for r in rows if r['cmr'] == c]
        rr = np.log(np.array([xf(r) for r in sub]) / np.array([yf(r) for r in sub]))
        p = stats.wilcoxon(rr).pvalue if np.any(rr != 0) else 1.0
        out['cmr'][str(c)] = dict(n=len(rr), gm=100 * (1 - np.exp(rr.mean())),
                                  med=100 * (1 - np.exp(np.median(rr))), p=float(p))
        ps.append(p); keys.append(str(c))
    for k, a in zip(keys, holm(ps)):
        out['cmr'][k]['p_holm'] = float(a)
    ps, keys = [], []
    for kd in KINDS:
        for c in CMRS:
            sub = [r for r in rows if r['cmr'] == c and r['kind'] == kd]
            rr = np.log(np.array([xf(r) for r in sub]) / np.array([yf(r) for r in sub]))
            p = stats.wilcoxon(rr).pvalue if np.any(rr != 0) else 1.0
            out['cls'][f'{kd}|{c}'] = dict(n=len(rr), gm=100 * (1 - np.exp(rr.mean())), p=float(p))
            ps.append(p); keys.append(f'{kd}|{c}')
    for k, a in zip(keys, holm(ps)):
        out['cls'][k]['p_holm'] = float(a)
    return out


sid = [r['sid'] for r in rows]
P = lambda r: cost(r, 'PARC')
H = lambda r: cost(r, 'PARCH')
RW = lambda r: cost(r, 'PARCRW')

# --------------------------------------------------------- aggregate tables
tabA, tabB = {}, {}
for c in CMRS:
    sub = [r for r in rows if r['cmr'] == c]; n = len(sub)
    tabA[str(c)] = {s: float(np.mean([base_cost(r, s, 'A') for r in sub])) for s in BASE}
    tabB[str(c)] = {s: float(np.mean([base_cost(r, s, 'B') for r in sub])) for s in BASE}
    for t in (tabA, tabB):
        t[str(c)]['PARC'] = float(np.mean([P(r) for r in sub]))
        t[str(c)]['PARCH'] = float(np.mean([H(r) for r in sub]))
        t[str(c)]['PARCRW'] = float(np.mean([RW(r) for r in sub]))
R['tableA'], R['tableB'] = tabA, tabB

# ------------------------------------------------------------- main tests
comps = {}
for s in BASE:
    comps[f'PARC_vs_{s}_B'] = (P, lambda r, s=s: base_cost(r, s, 'B'))
comps['PARC_vs_DB_A'] = (P, lambda r: base_cost(r, 'DB', 'A'))
comps['PARCH_vs_PARC'] = (H, P)
for s in BASE:
    comps[f'PARCH_vs_{s}_B'] = (H, lambda r, s=s: base_cost(r, s, 'B'))
comps['PARCH_vs_DB_A'] = (H, lambda r: base_cost(r, 'DB', 'A'))
best_A = lambda r: min(base_cost(r, s, 'A') for s in BASE)   # per-obs not used for tables
R['tests'] = {}
for k, (xf, yf) in comps.items():
    x = [xf(r) for r in rows]; y = [yf(r) for r in rows]
    d = compare(x, y, sid); d['lmm'] = lmm(x, y, sid)
    d['pooled_naive_w'] = float(stats.wilcoxon(np.log(np.array(x) / np.array(y))).pvalue)
    R['tests'][k] = d
fam = list(R['tests'])
for kind in ('p_w', 'p_t'):
    for k, a in zip(fam, holm([R['tests'][k][kind] for k in fam])):
        R['tests'][k][kind + '_holm'] = float(a)
R['subset'] = {}
for k in ('PARC_vs_DB_B', 'PARC_vs_DB_A', 'PARCH_vs_DB_B', 'PARCH_vs_DB_A', 'PARCH_vs_PARC'):
    R['subset'][k] = subset_tests(*comps[k], k)

# ------------------------------------------------------------- per class (vs per-class oracle best)
def cls_best(kd, c, cu=10.0):
    sub = [r for r in rows if r['cmr'] == c and r['kind'] == kd]
    return min(min(sum(cost(r, f'{s}@{pv}', cu) for r in sub) for pv in GRIDS[s]) for s in BASE) / len(sub), sub
R['class'] = {}
for kd in KINDS:
    R['class'][kd] = {}
    for c in CMRS:
        bb, sub = cls_best(kd, c)
        R['class'][kd][str(c)] = dict(n=len(sub), best=bb,
            PARC=100 * (bb - np.mean([P(r) for r in sub])) / bb,
            PARCH=100 * (bb - np.mean([H(r) for r in sub])) / bb,
            fl=float(np.mean([r['PARCH']['fl'] for r in sub])))
    # per-observation test vs the per-class oracle-best (scheme, parameter)
    for c in CMRS:
        sub = [r for r in rows if r['cmr'] == c and r['kind'] == kd]
        best = min(((s, pv) for s in BASE for pv in GRIDS[s]),
                   key=lambda sp: sum(cost(r, f'{sp[0]}@{sp[1]}') for r in sub))
        R['class'][kd][str(c)]['best_scheme'] = f'{best[0]}@{best[1]}'
        for key, fn in (('PARC', P), ('PARCH', H)):
            rr = np.log(np.array([fn(r) for r in sub]) / np.array([cost(r, f'{best[0]}@{best[1]}') for r in sub]))
            R['class'][kd][str(c)][key + '_p'] = float(stats.wilcoxon(rr).pvalue) if np.any(rr != 0) else 1.0
    R['class'][kd]['fl_all'] = float(np.mean([r['PARCH']['fl'] for r in rows if r['kind'] == kd]))
for key in ('PARC', 'PARCH'):
    ks = [(kd, str(c)) for kd in KINDS for c in CMRS]
    for (kd, c), a in zip(ks, holm([R['class'][kd][c][key + '_p'] for kd, c in ks])):
        R['class'][kd][c][key + '_ph'] = float(a)
R['n_by_class'] = {kd: len({r['sid'] for r in rows if r['kind'] == kd}) for kd in KINDS}

# ------------------------------------------------------------- components (Framing B)
ncalls = sum(r['n_calls'] for r in rows)
comp = {}
for s in BASE + ['PARC', 'PARCH']:
    key = (lambda r, s=s: r[f'{s}@{GP[s]}']) if s in BASE else (lambda r, s=s: r[s])
    comp[s] = dict(upd=float(np.mean([key(r)['upd'] for r in rows])),
                   pol=float(sum(key(r)['pol'] for r in rows) / ncalls),
                   miss=float(sum(key(r)['miss'] for r in rows) / ncalls),
                   miss_n=int(sum(key(r)['miss'] for r in rows)),
                   compl_n=int(sum(key(r)['compl'] for r in rows)),
                   rnd=float(sum(key(r)['rnd'] for r in rows) / ncalls))
for s in ('PARC', 'PARCH'):
    comp[s]['sync'] = float(np.mean([r[s]['sync'] for r in rows]))
    comp[s]['loc'] = float(np.mean([r[s]['loc'] for r in rows]))
    comp[s]['R'] = float(np.mean([r[s]['R'] for r in rows]))
comp['DB_all_D_misses'] = {D: int(sum(r[f'DB@{D}']['miss'] for r in rows)) for D in GRIDS['DB']}
comp['DB_all_D_compl'] = {D: int(sum(r[f'DB@{D}']['compl'] for r in rows)) for D in GRIDS['DB']}
comp['PARC_any_compl'] = int(sum(r['PARC']['compl'] + r['PARCH']['compl'] + r['PARCRW']['compl'] for r in rows))
comp['PARC_any_miss'] = int(sum(r['PARC']['miss'] + r['PARCH']['miss'] + r['PARCRW']['miss'] for r in rows))
comp['ncalls'] = ncalls
R['components'] = comp

# ------------------------------------------------------------- regret & calibration
reg = {}
for kd in KINDS + ['All']:
    sub = [r for r in rows if kd == 'All' or r['kind'] == kd]
    h = np.array([H(r) for r in sub]); l = np.array([P(r) for r in sub]); w = np.array([RW(r) for r in sub])
    mn = np.minimum(l, w); mx = np.maximum(l, w)
    regret = 100 * (h - mn) / mn
    better_fixed_learned = l < w
    maj_learned = np.array([r['PARCH']['fl'] > 0.5 for r in sub])
    # subscriber-level: total cost over CMRs
    us = sorted({r['sid'] for r in sub})
    hs = np.array([sum(H(r) for r in sub if r['sid'] == s) for s in us])
    ms = np.array([min(sum(P(r) for r in sub if r['sid'] == s), sum(RW(r) for r in sub if r['sid'] == s)) for s in us])
    reg[kd] = dict(n_obs=len(sub), mean_regret=float(regret.mean()), median_regret=float(np.median(regret)),
                   p90_regret=float(np.percentile(regret, 90)),
                   agg_regret=float(100 * (h.sum() - mn.sum()) / mn.sum()),
                   agg_vs_worse=float(100 * (mx.sum() - h.sum()) / mx.sum()),
                   frac_within1=float(np.mean(regret <= 1.0)), frac_beats_both=float(np.mean(h < mn)),
                   choice_acc=float(np.mean(maj_learned == better_fixed_learned)),
                   frac_learned_better=float(np.mean(better_fixed_learned)),
                   subs_regret=float(100 * (hs.sum() - ms.sum()) / ms.sum()))
    # calibration over closed cycles of PARC-H, by branch
    for br, name in ((True, 'learned'), (False, 'rw')):
        pr, rr, pl, dl = [], [], [], []
        obs_pred, obs_real = [], []
        for r in sub:
            cy = [c for c in r['PARCH']['cycles'] if c[5] == br]
            if not cy:
                continue
            dur = np.array([c[0] for c in cy]); pol = np.array([c[2] for c in cy])
            pL = np.array([c[3] for c in cy]); prate = np.array([c[4] for c in cy])
            pl += list(pL); dl += list(dur)
            if dur.sum() > 0:
                obs_real.append((10.0 * len(cy) + pol.sum()) / dur.sum())
                obs_pred.append(float((prate * dur).sum() / dur.sum()))
        obs_pred, obs_real = np.array(obs_pred), np.array(obs_real)
        if len(obs_pred) > 3:
            sl, ic, rv, _, _ = stats.linregress(np.log(obs_pred), np.log(obs_real))
            reg[kd][f'cal_{name}'] = dict(n_obs=int(len(obs_pred)), n_cycles=len(dl),
                ratio_rate=float(obs_real.sum() / obs_pred.sum()),
                median_ratio=float(np.median(obs_real / obs_pred)),
                spearman=float(stats.spearmanr(obs_pred, obs_real).correlation),
                slope=float(sl), ratio_L=float(np.sum(dl) / np.sum(pl)))
R['regret'] = reg

# ------------------------------------------------------------- cost-ratio sweep
sweep = {}
for cu in [2.0, 5.0, 10.0, 20.0, 50.0]:
    gp = {s: global_param(s, cu) for s in BASE}
    op = {s: {c: oracle_param(s, c, cu) for c in CMRS} for s in BASE}
    hx = [pcost(r, 'PARCH', cu) for r in rows]; px = [pcost(r, 'PARC', cu) for r in rows]
    dbB = [base_cost(r, 'DB', 'B', cu, gp, op) for r in rows]
    dbA = [base_cost(r, 'DB', 'A', cu, gp, op) for r in rows]
    bestB = []
    for r in rows:
        bestB.append(min(base_cost(r, s, 'B', cu, gp, op) for s in BASE))
    # best baseline per CMR in Framing B (scheme chosen on totals at that CMR)
    bsB = []
    for r in rows:
        c = r['cmr']
        sub = [q for q in rows if q['cmr'] == c]
        bsB.append(None)
    sweep[str(cu)] = dict(DB_global=gp['DB'], DB_oracle={str(c): op['DB'][c] for c in CMRS},
                          H_vs_DBB=compare(hx, dbB, sid), H_vs_DBA=compare(hx, dbA, sid),
                          P_vs_DBB=compare(px, dbB, sid), P_vs_DBA=compare(px, dbA, sid),
                          H_vs_P=compare(hx, px, sid),
                          meanH=float(np.mean(hx)), meanDBB=float(np.mean(dbB)), meanDBA=float(np.mean(dbA)),
                          H_R=None)
    for k in ('H_vs_DBB', 'H_vs_DBA', 'P_vs_DBB', 'P_vs_DBA', 'H_vs_P'):
        sweep[str(cu)][k].pop('agg_ci', None)
fam = [(cu, k) for cu in sweep for k in ('H_vs_DBB', 'H_vs_DBA')]
for (cu, k), a in zip(fam, holm([sweep[cu][k]['p_w'] for cu, k in fam])):
    sweep[cu][k]['p_w_holm'] = float(a)
R['cu_sweep'] = sweep

# ------------------------------------------------------------- desync
dx = [cost(r, 'PARCH_desync') for r in rows]
R['desync'] = dict(misses=int(sum(r['PARCH_desync']['miss'] for r in rows)),
                   compl=int(sum(r['PARCH_desync']['compl'] for r in rows)),
                   compl_base=int(sum(r['PARCH']['compl'] for r in rows)),
                   vs_sync=compare(dx, [H(r) for r in rows], sid),
                   vs_DBA=compare(dx, [base_cost(r, 'DB', 'A') for r in rows], sid),
                   calls=ncalls)

# ------------------------------------------------------------- sensitivity
sens = []
for f in sorted(glob.glob(f'{OUT}/sens_*.json')):
    sens += json.load(open(f))
if sens:
    idx = {(r['seed'], r['cmr'], r['user']): r for r in rows}
    out = {}
    SUB = [0.1, 0.5, 2.0, 8.0]
    base_sub = [r for r in rows if r['cmr'] in SUB]
    out['base'] = dict(vs_DBA=compare([H(r) for r in base_sub], [base_cost(r, 'DB', 'A') for r in base_sub],
                                      [r['sid'] for r in base_sub]),
                       vs_DBB=compare([H(r) for r in base_sub], [base_cost(r, 'DB', 'B') for r in base_sub],
                                      [r['sid'] for r in base_sub]), miss=0)
    for key in sorted({(s['param'], s['value']) for s in sens}, key=str):
        ss = [s for s in sens if (s['param'], s['value']) == key]
        ref = [idx[(s['seed'], s['cmr'], s['user'])] for s in ss]
        x = [s['cost'] for s in ss]; ids = [r['sid'] for r in ref]
        out[f'{key[0]}={key[1]}'] = dict(
            vs_DBA=compare(x, [base_cost(r, 'DB', 'A') for r in ref], ids),
            vs_DBB=compare(x, [base_cost(r, 'DB', 'B') for r in ref], ids),
            vs_base=compare(x, [H(r) for r in ref], ids),
            miss=int(sum(s['miss'] for s in ss)), compl=int(sum(s['compl'] for s in ss)),
            fl=float(np.mean([s['fl'] for s in ss])), R=float(np.mean([s['R'] for s in ss])),
            by_cmr={str(c): float(100 * (1 - np.exp(np.mean([np.log(s['cost'] / base_cost(idx[(s['seed'], s['cmr'], s['user'])], 'DB', 'A')) for s in ss if s['cmr'] == c])))) for c in SUB})
    R['sensitivity'] = out

# ------------------------------------------------------------- regularity / drift
reg_rows = []
for f in sorted(glob.glob(f'{OUT}/reg_*.json')):
    reg_rows += json.load(open(f))
if reg_rows:
    out = {}
    for scen in sorted({(r['scen'], r['noise']) for r in reg_rows}):
        ss = [r for r in reg_rows if (r['scen'], r['noise']) == scen]
        o = {}
        for c in sorted({r['cmr'] for r in ss}):
            sc = [r for r in ss if r['cmr'] == c]
            tot = {D: sum(r[f'DB@{D}'] for r in sc) for D in range(1, 7)}
            Dst = min(tot, key=tot.get)
            db = np.array([r[f'DB@{Dst}'] for r in sc]); h = np.array([r['PARCH'] for r in sc])
            p = np.array([r['PARC'] for r in sc])
            rr = np.log(h / db)
            o[str(c)] = dict(D=Dst, H_gm=float(100 * (1 - np.exp(rr.mean()))),
                             H_agg=float(100 * (1 - h.sum() / db.sum())),
                             P_agg=float(100 * (1 - p.sum() / db.sum())),
                             p=float(stats.wilcoxon(rr).pvalue), fl=float(np.mean([r['PARCH_fl'] for r in sc])))
        o['miss'] = int(sum(r['PARCH_miss'] + r['PARC_miss'] for r in ss))
        o['compl'] = int(sum(r['PARCH_compl'] + r['PARC_compl'] for r in ss))
        out[f'{scen[0]}={scen[1]}'] = o
    R['regularity'] = out

json.dump(R, open(f'{OUT}/revision_stats.json', 'w'), indent=1, default=float)
print(json.dumps({k: R[k] for k in ('global_param',)}, indent=1))
print('done')
