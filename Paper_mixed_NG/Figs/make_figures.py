import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cmap = matplotlib.colormaps['afmhot']

plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 9.5, 'axes.titlesize': 9.5,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'lines.linewidth': 1.4, 'lines.markersize': 4, 'figure.dpi': 200,
    'legend.frameon': False, 'axes.linewidth': 0.7})
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "Helvetica"
})
CW = 3.40  # PRL column width (inches)
cols = {0.0: '#4477AA', 0.5: '#66CCEE', 1.0: '#EE6677', 2.0: '#AA3377'}

# ================================================================ FIG 1
d = np.load('fig1_data.npz'); Ts = d['Ts']
ds = np.load('fig3a_data.npz')
fig, ax = plt.subplots(1, 2, figsize=(2*CW, 2.5), constrained_layout=True)

a = ax[0]
a.loglog(Ts, d['faf_0.0'], 'k--', label=r'$\mathrm{FAF}_1(\rho)$, single copy, $V{=}0$')
for V in [0.5, 1.0, 2.0]:
    a.loglog(Ts, d[f'scorr_{V}'], '-', color=cols[V], label=rf'$S_{{\rm corr}}[R]$, $V{{=}}{V}$')
sc0 = np.abs(d['scorr_0.0']); sc0 = np.maximum(sc0, 1e-16)
a.loglog(Ts, sc0, 'o-', color=cols[0.0], ms=2.5, lw=0.9, label=r'$S_{\rm corr}[R]$, $V{=}0$')
a.axhspan(1e-16, 1e-12, color='0.92', zorder=0)
a.text(0.13, 3e-13, 'Gaussian: exact zero\n(machine precision)', fontsize=7, color=cols[0.0])
a.set_xlabel(r'$T$'); a.set_ylabel('non-Gaussianity signal')
a.set_ylim(1e-16, 30); a.legend(loc='center left', bbox_to_anchor=(0.02, 0.66))
a.set_title(r'(a) thermal $t$-$V$ chain, $L=8$', loc='left')

b = ax[1]
for V in [0.0, 0.5, 1.0, 2.0]:
    dev = ds[f'd_{V}'][::2]          # unique nu pairs (each doubled)
    dev = np.maximum(dev, 1e-17)
    b.semilogy(np.arange(1, len(dev)+1), dev, 'o-', color=cols[V], ms=3, label=rf'$V={V}$')
b.set_xlabel(r'super-orbital index $\alpha$')
b.set_ylabel(r'$\min(n_\alpha,\,1-n_\alpha)$')
b.set_ylim(1e-17, 1); b.legend()
b.set_title(r'(b) OBDMO spectrum, $T=1$', loc='left')
fig.savefig('Fig1/fig1_thermal.pdf')

# ================================================================ FIG 2
d2 = np.load('fig2_data.npz'); db = np.load('blind_data.npz')
fig, ax = plt.subplots(1, 2, figsize=(2*CW, 2.5), constrained_layout=True)

a = ax[0]
ells = d2['ells']
a.semilogy(ells, d2['faf_0'], 'k--o', ms=3, label=r'$\mathrm{FAF}_1(\rho_A)$, $V{=}0$')
a.semilogy(ells, np.maximum(d2['sc_0'], 1e-16), 'o-', color=cols[0.0], ms=3, label=r'$S_{\rm corr}[R]$, $V{=}0$')
a.semilogy(ells, np.maximum(d2['sc_1'], 1e-16), 'o-', color=cols[1.0], ms=3, label=r'$S_{\rm corr}[R]$, $V{=}1$')
a.axhspan(1e-16, 1e-12, color='0.92', zorder=0)
a.set_xlabel(r'subsystem size $\ell$'); a.set_ylabel('non-Gaussianity signal')
a.set_ylim(1e-16, 30); a.legend(loc='center right')
a.set_title(r'(c) ground-state RDM, $L=12$', loc='left')

b = ax[1]
b.semilogy(db['p'], db['scorr'], 'o-', color=cols[2.0], ms=3, label=r'$S_{\rm corr}[R]$ (faithful)')
b.semilogy(db['p'], np.maximum(db['W'], 1e-16), 'ks--', ms=3, lw=1.1, label=r'witness $W_{\rm FAF}$')
i0 = np.argmax(db['scorr'])
b.annotate('noise-enhanced\nnon-Gaussianity', xy=(db['p'][i0], db['scorr'][i0]),
           xytext=(0.30, 0.12), textcoords='axes fraction', fontsize=7,
           arrowprops=dict(arrowstyle='->', lw=0.7))
b.set_xlabel(r'depolarization $p$'); b.set_ylabel('non-Gaussianity signal')
b.set_ylim(3e-3, 20); b.legend(loc='lower left')
b.set_title(r'(d) depolarized g.s., $V=2$, $L=8$', loc='left')
fig.savefig('Fig2/fig2_rdm_noise.pdf')

# ================================================================ FIG 3 (identity, SM)
d3 = np.load('fig3b_data.npz')
fig, a = plt.subplots(figsize=(CW, 2.6), constrained_layout=True)
x = np.linspace(0.5*d3['rhs'].min(), 2*d3['rhs'].max(), 10)
a.loglog(x, x, 'k-', lw=0.8)
a.loglog(d3['rhs'], d3['lhs'], 'o', color=cols[1.0], ms=5, mfc='none')
rel = np.abs(d3['lhs']-d3['rhs'])/np.maximum(d3['lhs'], 1e-30)
a.text(0.05, 0.9, rf'max rel. dev. $= {rel.max():.1e}$', transform=a.transAxes, fontsize=8)
a.set_xlabel(r'$4\,(\mathrm{Tr}\rho^2)^2\, S_{\rm lin}[\rho]$')
a.set_ylabel(r'$\|[\Lambda,\rho\otimes\rho]\|_{\rm HS}^2$')
a.set_title(r'identity check, $L=4$ (random even, $t$-$V$, Kitaev$+V$)', fontsize=8, loc='left')
fig.savefig('Fig3/fig3_identity.pdf')

print("figures written")
