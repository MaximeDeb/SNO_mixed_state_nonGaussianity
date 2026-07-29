import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
import figures_module

cmap = mpl.colormaps["Blues"]
fig, ax = figures_module.prepare_standard_figure()

data = np.load('fig1_data.npz')

x = data['Ts']
y = np.abs(data['scorr_0.0'])
for n, V in enumerate([2.0, 1.0, 0.5, 0.0]):
    y = data[f'scorr_{V}']
    figures_module.plot1d(ax, x, y, color=cmap(0.3+0.2*n), marker='o', markersize=2, lw=1, label=rf'$V/t = {V}$')


y = data['faf_0.0']
figures_module.plot1d(ax, x, y, color="Black", marker='D', markersize=2, lw=1, label=r"$\mathrm{FAF}_1: V/t=0.0$")

ax.set_xlabel(r'$T/t$')
ax.set_ylabel(r'$S_\mathrm{corr}(\rho)$')
ax.legend()

ax.set_yscale("log")
ax.set_xscale("log")

ax.set_yticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2, 10])

namefile = 'fig1_thermal.pdf'
fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)