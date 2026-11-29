"""Figure 1 (revised): PARC / PARC-H system architecture."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
fig = plt.figure(figsize=(10.4, 6.4), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 104); ax.set_ylim(0, 64); ax.axis('off')
TEAL, INK, GREY, FILL = '#0f766e', '#111111', '#555555', '#eef5f4'


def box(x, y, w, h, title, lines, lw=1.3, fill='white', tsz=10.5, lsz=8.6, tcol=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=0.9',
                                fc=fill, ec=INK, lw=lw))
    ax.text(x + w / 2, y + h - 1.9, title, ha='center', va='center', fontsize=tsz, weight='bold', color=tcol)
    for k, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 4.4 - 2.3 * k, l, ha='center', va='center', fontsize=lsz, color=INK)


def arrow(x0, y0, x1, y1, style='-|>', ls='-', lw=1.6, col=INK, both=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=('<|-|>' if both else style), mutation_scale=12,
                                 lw=lw, ls=ls, color=col, shrinkA=0, shrinkB=0))

# outer panels
for x, t in ((1.5, 'MOBILE TERMINAL'), (63, 'NETWORK')):
    ax.add_patch(FancyBboxPatch((x, 13.5), 39.5, 49, boxstyle='round,pad=0.3,rounding_size=1.2', fc='none', ec=INK, lw=2))
    ax.text(x + 19.75, 60.2, t, ha='center', va='center', fontsize=13.5, weight='bold')

# terminal column
TX, TW = 3.5, 35.5
box(TX, 48.0, TW, 9.6, 'Shared predictive model (version v)',
    [r'learned kernel $M_v$ and time-of-day prior $\pi_v$', r'random-walk kernel $M_{rw}$ (PARC-H)'])
box(TX, 37.2, TW, 8.8, '①  Adaptive radius selection',
    [r'$R^* = \arg\min_R\; C_U/L(R) + \bar\lambda\, C_P\, \bar E(R)$', 'first-exit cycle length, eqs. (3)-(5)'])
box(TX, 26.4, TW, 8.8, '②  Branch selection (PARC-H)',
    [r'learned if $J_l + C_U\,c_s/P_s < J_{rw}$, else random walk', 'eq. (6); choice b sent with the update'])
box(TX, 15.6, TW, 8.8, '③  Update triggers',
    [r'leave disc $D_R(c_0)$  (containment)', r'leave paging set $P(\beta)$  ·  $t-t_0>T_{max}$'])
for y0, y1 in ((48.0, 46.0), (37.2, 35.2), (26.4, 24.4)):
    arrow(TX + TW / 2, y0 - 0.25, TX + TW / 2, y1 + 0.25)

# network column
NX, NW = 65, 35.5
box(NX, 48.0, NW, 9.6, 'Shared predictive model (version v)',
    [r'acknowledged copy of $M_v$, $\pi_v$', r'last report $(c_0,\ t_0,\ R,\ b,\ v)$'])
box(NX, 37.2, NW, 8.8, 'Belief reconstruction',
    [r'propagate branch-b model from $(c_0, t_0)$;', r'blend $\pi_v$ if learned; mask to $D_R(c_0)$'])
box(NX, 26.4, NW, 8.8, 'Paging on an incoming call',
    [r'≤ 3 probability-ordered rounds over $P(\beta)$', r'then disc completion $D_R(c_0)\setminus P(\beta)$'])
box(NX, 15.6, NW, 8.8, 'Blanket page of location area',
    ['recorded as a paging miss', 'never reached under (A1)-(A3)'], fill='#f4f4f4', tcol=GREY)
for y0, y1 in ((48.0, 46.0), (37.2, 35.2)):
    arrow(NX + NW / 2, y0 - 0.25, NX + NW / 2, y1 + 0.25)
arrow(NX + NW / 2, 26.15, NX + NW / 2, 24.65, ls=(0, (3, 2)), col=GREY)

# links between columns
arrow(39.3, 53.6, 64.7, 53.6, ls=(0, (4, 3)), both=True, col=TEAL, lw=1.6)
ax.text(52, 55.6, 'model resync', ha='center', fontsize=9.5, weight='bold', color=TEAL)
ax.text(52, 51.3, 'versioned, acknowledged;', ha='center', fontsize=7.8, color=INK)
ax.text(52, 49.4, r'$c_s$ update-equivalents per $P_s$', ha='center', fontsize=7.8, color=INK)

arrow(64.7, 30.8, 39.3, 30.8)
ax.text(52, 32.7, 'PAGING', ha='center', fontsize=9.5, weight='bold')
ax.text(52, 28.9, r'downlink · cost $C_P$ per polled cell', ha='center', fontsize=7.8)

arrow(39.3, 20.0, 64.7, 20.0)
ax.text(52, 22.0, 'LOCATION UPDATE', ha='center', fontsize=9.5, weight='bold')
ax.text(52, 18.1, r'$(id,\ c,\ R,\ b,\ v)$ · uplink · cost $C_U$', ha='center', fontsize=7.8)

# key property
ax.add_patch(FancyBboxPatch((1.5, 1.2), 101, 10.2, boxstyle='round,pad=0.3,rounding_size=1.2', fc=FILL, ec=INK, lw=1.4))
ax.text(52, 9.4, 'KEY PROPERTIES', ha='center', fontsize=11, weight='bold')
ax.text(52, 6.4, 'Containment (Proposition 1): the terminal always lies in the disc $D_R(c_0)$ it last signalled, so the network finds it by the disc-completion',
        ha='center', fontsize=8.3)
ax.text(52, 4.4, 'round at the latest, whatever the accuracy or version of the model. The shared model sets R and orders the paging rounds, which makes',
        ha='center', fontsize=8.3)
ax.text(52, 2.4, 'each update an economic decision: update when the predicted cost of uncertainty exceeds the cost of an update.',
        ha='center', fontsize=8.3)
fig.savefig(OUT, dpi=220)
print('ok')
