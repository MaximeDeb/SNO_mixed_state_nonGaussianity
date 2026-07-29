import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
import figures_module

cmap = mpl.colormaps["Blues"]
fig, ax = figures_module.prepare_standard_figure(ncols=2)

data_a = np.load('fig2_data.npz')
data_b = np.load('blind_data.npz')

x = data_a['ells']
y = np.abs(data_a['sc_1']+2e-15)
figures_module.plot1d(ax[0], x, y, color=cmap(0.7), marker='o', markersize=2, lw=1, label=r"$V/t = 1.0$")
y = np.abs(data_a['sc_0']+2e-15) ## log scale doesn't work if exactly 0 or slightly negative
figures_module.plot1d(ax[0], x, y, color=cmap(0.9), marker='o', markersize=2, lw=1, label=r"$V/t = 0.0$")
y = data_a['faf_0']
figures_module.plot1d(ax[0], x, y, color="Black", marker='D', markersize=2, lw=1, label=r"$\mathrm{FAF}_1:$")

ax[0].set_yscale("log")
ax[0].set_xlabel(r'subsystem size $\ell$')
ax[0].set_ylabel(r'$S_{\mathrm{corr}}(\rho)$')
ax[0].set_ylim(1e-15, 20)
ax[0].legend()
ax[0].set_xticks([1,4,7,10])

ax[0].text(5, 8e-12, r'$V/t=0.0$', fontsize=8.5)


x = data_b['p']
y = data_b['scorr']
figures_module.plot1d(ax[1], x, y, color=cmap(0.7), marker='o', markersize=2, lw=1, label=r"$S_{\mathrm{corr}}$")
y = data_b['W']
figures_module.plot1d(ax[1], x, y, color="Black", marker='D', markersize=2, lw=1, label=r"$W_{\mathrm{FAF}}$")

ax[1].set_xlabel(r'depolarization $p$')
ax[1].legend()

ax[1].set_xticks([0.0,0.5,1.0])

ax[1].text(0.07, 6.5, r'$V/t=2.0$', fontsize=8.5)

namefile = 'fig2_rdm_noise.pdf'
fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)