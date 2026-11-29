"""figures_rev.py -- regenerate Figures 2-4 and new Figures 5-6 from revision_stats.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = sys.argv[1]
R = json.load(open(f'{OUT}/revision_stats.json'))
CMRS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
plt.rcParams.update({'font.size': 9, 'figure.dpi': 200, 'font.family': 'DejaVu Sans'})
COL = dict(TB='#8c8c8c', DB='#1f77b4', MB='#2ca02c', PB='#d62728', PARC='#0f766e', PARCH='#b8860b')
MK = dict(TB='o', DB='s', MB='^', PB='v', PARC='D', PARCH='*')
LAB = dict(TB='Time-based', DB='Distance-based', MB='Movement-based', PB='Profile-based',
           PARC='PARC', PARCH='PARC-H')

# Fig 2: cost vs CMR, both framings
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
for ax, key, title in ((axes[0], 'tableA', '(a) Framing A: baselines re-tuned at every CMR (oracle)'),
                       (axes[1], 'tableB', '(b) Framing B: one global parameter per baseline')):
    T = R[key]
    for s in ['TB', 'DB', 'MB', 'PB', 'PARC', 'PARCH']:
        ax.plot(CMRS, [T[str(c)][s] for c in CMRS], marker=MK[s], color=COL[s], label=LAB[s],
                lw=2.0 if s.startswith('PARC') else 1.2, ms=6 if s == 'PARCH' else 4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title, fontsize=8.5)
    ax.set_xlabel('Call-to-mobility ratio (CMR)'); ax.grid(alpha=.3, which='both')
axes[0].set_ylabel('Mean signalling cost per subscriber\n(cost units, $C_U$=10, $C_P$=1)')
axes[1].legend(fontsize=7.5, loc='upper left')
plt.tight_layout(); plt.savefig(f'{OUT}/fig2_cost.png'); plt.close()

# Fig 3: decomposition (Framing B)
C = R['components']
names = ['TB', 'DB', 'MB', 'PB', 'PARC', 'PARCH']
fig, ax = plt.subplots(figsize=(6.4, 3.4))
upd_loc, upd_sync, pag = [], [], []
calls_per_sub = C['ncalls'] / 560.0
for s in names:
    if s.startswith('PARC'):
        upd_loc.append(10 * C[s]['loc']); upd_sync.append(10 * C[s]['sync'])
    else:
        upd_loc.append(10 * C[s]['upd']); upd_sync.append(0.0)
    pag.append(C[s]['pol'] * calls_per_sub)
x = np.arange(len(names))
ax.bar(x, upd_loc, .55, label='Location-update cost', color='#0f766e')
ax.bar(x, upd_sync, .55, bottom=upd_loc, label='Model-synchronisation cost', color='#7fb8b0')
ax.bar(x, pag, .55, bottom=np.array(upd_loc) + np.array(upd_sync), label='Paging cost', color='#c9a227')
ax.set_xticks(x); ax.set_xticklabels([LAB[s] for s in names], fontsize=7.5)
ref = max(u + s_ + g for u, s_, g, nm in zip(upd_loc, upd_sync, pag, names) if nm != 'PB')
ax.set_ylim(0, ref * 1.35)
k = names.index('PB'); tot = upd_loc[k] + upd_sync[k] + pag[k]
ax.text(k, ref * 1.28, f'total {tot:,.0f}\n(axis truncated)', ha='center', va='top', fontsize=7)
ax.set_ylabel('Mean cost per subscriber (cost units)'); ax.grid(alpha=.3, axis='y'); ax.legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(f'{OUT}/fig3_decomp.png'); plt.close()

# Fig 4: per-class reduction vs best oracle-tuned baseline, PARC and PARC-H
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
KL = {'RandomWalk': 'Random walk', 'GaussMarkov': 'Gauss-Markov', 'Activity': 'Activity (routine)'}
KC = {'RandomWalk': '#2ca02c', 'GaussMarkov': '#ff7f0e', 'Activity': '#1f77b4'}
for ax, s, title in ((axes[0], 'PARC', '(a) PARC'), (axes[1], 'PARCH', '(b) PARC-H')):
    for k in ['Activity', 'GaussMarkov', 'RandomWalk']:
        ax.plot(CMRS, [R['class'][k][str(c)][s] for c in CMRS], marker='o', lw=1.6, ms=4,
                color=KC[k], label=KL[k])
    ax.axhline(0, color='k', lw=.8, ls='--'); ax.set_xscale('log'); ax.set_title(title, fontsize=9)
    ax.set_xlabel('Call-to-mobility ratio (CMR)'); ax.grid(alpha=.3)
axes[0].set_ylabel('Cost reduction vs best oracle-tuned\nbaseline (%; >0 = proposed cheaper)')
axes[0].legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(f'{OUT}/fig4_class.png'); plt.close()

# Fig 5: cost-ratio sweep
S = R['cu_sweep']; cus = sorted(S, key=float)
fig, ax = plt.subplots(figsize=(5.6, 3.3))
for key, lab, col, mk in (('H_vs_DBB', 'PARC-H vs DB (global)', COL['PARCH'], '*'),
                          ('H_vs_DBA', 'PARC-H vs DB* (oracle)', COL['PARCH'], 'o'),
                          ('P_vs_DBB', 'PARC vs DB (global)', COL['PARC'], 'D'),
                          ('P_vs_DBA', 'PARC vs DB* (oracle)', COL['PARC'], 's')):
    y = [S[c][key]['red'] for c in cus]
    lo = [S[c][key]['red'] - S[c][key]['ci'][0] for c in cus]
    hi = [S[c][key]['ci'][1] - S[c][key]['red'] for c in cus]
    ax.errorbar([float(c) for c in cus], y, yerr=[lo, hi], marker=mk, color=col, capsize=2.5, lw=1.3,
                ls='-' if 'global' in lab else '--', label=lab, ms=5)
ax.axhline(0, color='k', lw=.8); ax.set_xscale('log')
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50])); ax.xaxis.set_major_formatter(FixedFormatter(['2', '5', '10', '20', '50']))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('Cost ratio $C_U/C_P$'); ax.set_ylabel('Geometric-mean cost reduction (%)\nwith 95% CI, n = 80 subscribers')
ax.grid(alpha=.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/fig5_costratio.png'); plt.close()
print('figures written')
