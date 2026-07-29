import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
import figures_module

cmap = mpl.colormaps["Blues"]
cmap2 = mpl.colormaps["Oranges"]
cmap3 = mpl.colormaps["Greens"]
fig, ax = figures_module.prepare_standard_figure()

data = np.load('blindstate_data.npz')

x = data['eps']
y = data['viol']
figures_module.plot1d(ax, x, y, color=cmap2(0.4), marker='o', markersize=2, lw=1, label=r"Wick violation $\delta_{\mathrm{Wick}}$")
y = data['delta']
figures_module.plot1d(ax, x, y, color=cmap2(0.8), marker='o', markersize=2, lw=1, label=r"$S(\rho |\!| \rho_G)$")
y = data['scorr']
figures_module.plot1d(ax, x, y, color=cmap(0.7), marker='o', markersize=2, lw=1, label=r"$S_{\rm corr}(\rho)$")
y = data['W']
figures_module.plot1d(ax, x, y, color="Black", marker='D', markersize=2, lw=1, label=r"$W_{\rm FAF}$")

ax.set_xlabel(r'perturbation strength $\varepsilon$')
ax.set_ylabel('non-Gaussianity signal')
ax.legend()
ax.hlines(0,0,0.03, lw=0.7, ls='--')
ax.set_xlim(0,0.03)
#figures_module.plot1d(ax, x, y, color=cmap(0.6), marker='o', markersize=2, lw=1, label=r"$S_{\mathrm{corr}}$")
namefile = 'fig3_blindstate.pdf'
fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
