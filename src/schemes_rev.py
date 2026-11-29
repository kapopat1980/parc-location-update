"""
schemes_rev.py -- revision-stage implementations (PARC v2.0 code line).

Changes relative to schemes.py (v1.4), all made in response to review:

 1. Disc-completion paging. For schemes that define a registration disc
    (DB: radius D-1; MB: radius M; PARC/PARC-H: radius R), if the terminal is
    not found in the probability-ordered rounds, the residual cells of the
    disc are paged before a location-area-wide blanket page. TB and PB define
    no disc and fall straight to the blanket page, as before. The number of
    completion rounds is recorded separately from paging misses.
 2. C_U is a parameter (cost-ratio sweep).
 3. run_PARC takes mode in {'learned','rw','hybrid'}; 'rw' is the random-walk
    branch alone (no model synchronisation charged), needed for regret.
 4. Optional network-side model (net_kernels, net_profile) to model a
    desynchronised / stale network copy: the terminal triggers with its own
    model, the network pages with its own model inside the signalled disc.
 5. Per-cycle logging of predicted cost rate and predicted cycle length for
    calibration; lam_factor to misspecify the call rate seen by the selector.

With no paging miss in the probability-ordered rounds, results are identical
to schemes.py for the same traces (verified in run_revision.py).
"""
import numpy as np
from engine import belief_row
from schemes import _truncate, _epc, _cell_at, build_profile, build_user_kernel

C_P = 1.0
MAX_ROUNDS = 3


def page(idx, p, true_c, n_total, disc=None, max_rounds=MAX_ROUNDS):
    """Returns (polled, rounds, miss, completion)."""
    if len(idx) > 0:
        order = np.argsort(-p)
        cells = idx[order]
        hit = np.where(cells == true_c)[0]
        if len(hit):
            rank = hit[0] + 1
            grp = int(np.ceil(rank / max(1, len(cells) / max_rounds)))
            return int(rank), min(grp, max_rounds), 0, 0
    else:
        cells = idx
    if disc is not None and disc[true_c]:
        resid = int(disc.sum()) - int(disc[cells].sum()) if len(cells) else int(disc.sum())
        return len(cells) + resid, max_rounds + 1, 0, 1
    return len(cells) + n_total, max_rounds + 1, 1, 0


def _eval_calls(grid, trace, calls, upd_t, belief_fn, disc_fn, mass=0.995):
    polled = rounds = 0.0
    misses = compl = 0
    per = []
    for t in calls:
        j = max(np.searchsorted(upd_t, t, side='right') - 1, 0)
        b = belief_fn(j, t)
        idx, p = _truncate(b, mass=mass)
        true_c, _ = _cell_at(trace, t)
        pc, rd, ms, cp = page(idx, p, true_c, grid.n, disc_fn(j) if disc_fn else None)
        polled += pc; rounds += rd; misses += ms; compl += cp
        per.append(pc)
    _eval_calls.last = np.array(per, float)
    return polled, rounds, misses, compl


def run_TB(grid, trace, calls, T, kernels, mean_res):
    ts, cs = trace
    upd_t = np.arange(0.0, ts[-1], T)
    km = len(kernels) - 1
    c0s = [_cell_at(trace, u)[0] for u in upd_t]
    bf = lambda j, t: belief_row(kernels, c0s[j], (t - upd_t[j]) / mean_res, km)
    pol, rd, ms, cp = _eval_calls(grid, trace, calls, upd_t, bf, None)
    return dict(updates=len(upd_t), polled=pol, rounds=rd, misses=ms, compl=cp)


def _masked(kernels, grid, c0, lam, mask):
    b = belief_row(kernels, c0, lam, len(kernels) - 1).copy()
    b[~mask] = 0.0
    s = b.sum()
    return b / s if s > 0 else b


def run_DB(grid, trace, calls, D, kernels, mean_res):
    ts, cs = trace
    upd_t, upd_c, ref = [0.0], [cs[0]], cs[0]
    for t, c in zip(ts[1:], cs[1:]):
        if grid.dist[ref, c] >= D:
            upd_t.append(t); upd_c.append(c); ref = c
    upd_t = np.array(upd_t)
    disc = lambda j: grid.dist[upd_c[j]] < D
    bf = lambda j, t: _masked(kernels, grid, upd_c[j], (t - upd_t[j]) / mean_res, disc(j))
    pol, rd, ms, cp = _eval_calls(grid, trace, calls, upd_t, bf, disc)
    return dict(updates=len(upd_t), polled=pol, rounds=rd, misses=ms, compl=cp)


def run_MB(grid, trace, calls, M, kernels, mean_res):
    ts, cs = trace
    upd_t, upd_c, cnt = [0.0], [cs[0]], 0
    for t, c in zip(ts[1:], cs[1:]):
        cnt += 1
        if cnt >= M:
            upd_t.append(t); upd_c.append(c); cnt = 0
    upd_t = np.array(upd_t)
    disc = lambda j: grid.dist[upd_c[j]] <= M
    bf = lambda j, t: _masked(kernels, grid, upd_c[j], (t - upd_t[j]) / mean_res, disc(j))
    pol, rd, ms, cp = _eval_calls(grid, trace, calls, upd_t, bf, disc)
    return dict(updates=len(upd_t), polled=pol, rounds=rd, misses=ms, compl=cp)


def run_PB(grid, trace, calls, profile, mass, kernels, mean_res, n_slots=12, day_len=24.0):
    ts, cs = trace
    sets = [set(_truncate(profile[s], mass=mass)[0].tolist()) for s in range(n_slots)]
    upd_t, upd_c = [0.0], [cs[0]]
    for t, c in zip(ts[1:], cs[1:]):
        if c not in sets[int((t % day_len) / (day_len / n_slots))]:
            upd_t.append(t); upd_c.append(c)
    upd_t = np.array(upd_t)
    km = len(kernels) - 1

    def bf(j, t):
        lam = max((t - upd_t[j]) / mean_res, 1e-6)
        b0 = belief_row(kernels, upd_c[j], lam, km)
        b = b0 * profile[int((t % day_len) / (day_len / n_slots))]
        s = b.sum()
        return b / s if s > 0 else b0
    pol, rd, ms, cp = _eval_calls(grid, trace, calls, upd_t, bf, None)
    return dict(updates=len(upd_t), polled=pol, rounds=rd, misses=ms, compl=cp)


def run_PARC(grid, trace, calls, user_kernels, profile, mean_res, lam_call,
             mode='learned', rw_kernels=None, C_U=10.0, n_slots=12, day_len=24.0,
             resync_period=24.0, resync_cost=1.0, w_profile=0.35, R_max=6,
             T_max=60.0, mass=0.995, lam_factor=1.0,
             net_kernels=None, net_profile=None):
    ts, cs = trace
    kmax = len(user_kernels) - 1
    lam_sel = lam_call * lam_factor
    nk = net_kernels if net_kernels is not None else user_kernels
    npf = net_profile if net_profile is not None else profile

    def raw_belief(c0, t, lam, learned, K, P):
        if learned:
            b = belief_row(K, c0, lam, kmax)
            sl = int((t % day_len) / (day_len / n_slots))
            return (1.0 - w_profile) * b + w_profile * P[sl]
        return belief_row(rw_kernels, c0, lam, kmax)

    def masked_belief(c0, t, lam, R, learned, K, P):
        b = raw_belief(c0, t, lam, learned, K, P).copy()
        b[grid.dist[c0] > R] = 0.0
        tot = b.sum()
        if tot <= 0:
            b = np.zeros(grid.n); b[c0] = 1.0
            return b
        return b / tot

    def expected_paging(b):
        idx, p = _truncate(b, mass=mass)
        covered = float(b[idx].sum())
        return _epc(np.sort(p)[::-1]) + (1.0 - covered) * (len(idx) + grid.n)

    def surv_epc(c0, R, t, learned):
        kern = user_kernels if learned else rw_kernels
        inside = grid.dist[c0] <= R
        idx_in = np.where(inside)[0]
        Q = kern[1][np.ix_(idx_in, idx_in)]
        v = np.zeros(len(idx_in)); v[np.searchsorted(idx_in, c0)] = 1.0
        surv, es, ws = [], 0.0, 0.0
        for k in range(kmax + 1):
            pin = float(v.sum()); surv.append(pin)
            if pin > 1e-6:
                b = np.zeros(grid.n); b[idx_in] = v / pin
                sl = int(((t + k * mean_res) % day_len) / (day_len / n_slots))
                if learned:
                    b = (1.0 - w_profile) * b + w_profile * profile[sl] * inside
                    tt = b.sum()
                    if tt > 0: b = b / tt
                es += pin * expected_paging(b); ws += pin
            v = v @ Q
        L = float(np.sum(surv))
        if len(surv) >= 2 and surv[-2] > 1e-9:
            r = min(surv[-1] / surv[-2], 0.999)
            if 0.0 < r < 1.0:
                L += surv[-1] * r / (1.0 - r)
        return L * mean_res, (es / ws if ws > 0 else np.inf)

    def best_R(c0, t, learned):
        bR, brate, bL = 1, np.inf, np.nan
        for R in range(1, R_max + 1):
            L, e = surv_epc(c0, R, t, learned)
            if L <= 0 or not np.isfinite(e):
                continue
            rate = (C_U + lam_sel * C_P * e * L) / L
            if rate < brate:
                bR, brate, bL = R, rate, L
        return bR, brate, bL

    sync_pen = C_U * resync_cost * mean_res / resync_period if resync_period else 0.0

    def choose(c0, t):
        if mode == 'learned':
            R, rate, L = best_R(c0, t, True)
            return R, True, rate, L, np.nan
        if mode == 'rw':
            R, rate, L = best_R(c0, t, False)
            return R, False, rate, L, np.nan
        Rl, rl, Ll = best_R(c0, t, True)
        Rr, rr, Lr = best_R(c0, t, False)
        if rl + sync_pen < rr:
            return Rl, True, rl, Ll, rr
        return Rr, False, rr, Lr, rl + sync_pen

    upd_t, upd_c, upd_R, upd_M, pred_rate, pred_L, alt_rate = [0.0], [cs[0]], [], [], [], [], []
    t0, c0 = 0.0, cs[0]

    def push(c0, t):
        R, m, rate, L, alt = choose(c0, t)
        upd_R.append(R); upd_M.append(m); pred_rate.append(rate); pred_L.append(L); alt_rate.append(alt)
        return R, m
    R, m = push(c0, 0.0)
    for t, c in zip(ts[1:], cs[1:]):
        lam = max((t - t0) / mean_res, 1e-6)
        if grid.dist[c0, c] > R:
            trig = True
        else:
            b = masked_belief(c0, t, lam, R, m, user_kernels, profile)
            idx_now, _ = _truncate(b, mass=mass)
            trig = (c not in set(idx_now.tolist())) or ((t - t0) > T_max)
        if trig:
            upd_t.append(t); upd_c.append(c); t0, c0 = t, c
            R, m = push(c0, t)
    upd_t = np.array(upd_t)
    n_loc = len(upd_t)
    frac_learned = float(np.mean(upd_M))
    if mode == 'rw':
        sync = 0.0
    elif mode == 'learned':
        sync = resync_cost * ts[-1] / resync_period if resync_period else 0.0
    else:
        sync = resync_cost * ts[-1] / resync_period * frac_learned if resync_period else 0.0

    # network-side paging: network uses ITS copy of the model, inside the
    # disc (c0, R) and with the branch flag carried in the update message
    def bf(j, t):
        lam = max((t - upd_t[j]) / mean_res, 1e-6)
        return masked_belief(upd_c[j], t, lam, upd_R[j], upd_M[j], nk, npf)
    disc = lambda j: grid.dist[upd_c[j]] <= upd_R[j]
    pol, rd, ms, cp = _eval_calls(grid, trace, calls, upd_t, bf, disc, mass=mass)
    per_call = _eval_calls.last

    # per-cycle realised cost (closed cycles only) for calibration
    j_of_call = np.maximum(np.searchsorted(upd_t, calls, side='right') - 1, 0)
    cyc = []
    for j in range(len(upd_t) - 1):
        dur = upd_t[j + 1] - upd_t[j]
        sel = j_of_call == j
        cyc.append((float(dur), int(sel.sum()), float(per_call[sel].sum()),
                    float(pred_L[j]), float(pred_rate[j]), bool(upd_M[j])))
    return dict(updates=n_loc + sync, loc_updates=n_loc, sync=sync, polled=pol,
                rounds=rd, misses=ms, compl=cp, mean_R=float(np.mean(upd_R)),
                frac_learned=frac_learned, cycles=cyc,
                upd_t=upd_t, upd_c=np.array(upd_c), upd_R=np.array(upd_R))


def total_cost(res, C_U=10.0):
    return C_U * res['updates'] + C_P * res['polled']
