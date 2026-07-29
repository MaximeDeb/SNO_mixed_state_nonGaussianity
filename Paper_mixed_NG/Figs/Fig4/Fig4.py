import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
import figures_module

cmap = mpl.colormaps["Blues"]
cmap2 = mpl.colormaps["Oranges"]
fig, ax = figures_module.prepare_standard_figure()

data = np.load('fig3b_data.npz')

x = np.linspace(0.5*data['rhs'].min(), 2*data['rhs'].max(), 10)
figures_module.plot1d(ax, x, x, color=mpl.colormaps["Greys"](0.5), ls='--', markersize=0, lw=0.75)
x = data['rhs']
y = data['lhs_rand']
figures_module.plot1d(ax, x[2:], y, color="Black", marker='o', mew=0.75, fillstyle='none', markersize=4, lw=0, label=r"random even mixed states")
y = data['lhs_tV']
figures_module.plot1d(ax, x[0], y, color=cmap(0.7), marker='o', mew=0.75, fillstyle='none', markersize=4, lw=0, label=r"t-V chain")
y = data['lhs_Kit']
figures_module.plot1d(ax, x[1], y, color=cmap2(0.7), marker='o', mew=0.75, fillstyle='none', markersize=4, lw=0, label=r"Kitaev chain")
rel = np.abs(data['lhs']-data['rhs'])/np.maximum(data['lhs'], 1e-30)
print("Max rel. dev: ", rel)
ax.set_xlabel(r'$4\mathrm{Tr}(\rho^2)^2\, S_{\rm lin}[\rho]$')
ax.set_ylabel(r'$\|[\Lambda,\rho\otimes\rho]\|_{\rm HS}^2$')
ax.legend(loc='upper left')
ax.set_yscale('log')
ax.set_xscale('log')

namefile = 'fig4_identity.pdf'
fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
