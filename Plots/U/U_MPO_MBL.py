import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

L = 30

nruns = 500
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

## Import the data
y_t = np.zeros((2*L, 40))
Nreal_runs = 0
W = 8.0
for run in range(nruns):
	try:
		filename = "../../data/MPO/MBL/W%s/run%s_U_Heis_nn_L30_dt0.005_alpha-1_Truncationglobal_chi1024_Sect30_TrottOrder4_Nsteps2020_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W, float(run),W)

		with h5.File(filename, 'r') as f:
			y_t += np.array(f['Rev_t']) 
			t_list = np.array(f['t'])
		Nreal_runs += 1
	except:
		continue
print("Number of runs: ", Nreal_runs)

y_t = y_t / Nreal_runs

ymax = 0.4
x = np.arange(2*L)
shade = 0.4

gap = np.zeros(len(t_list))
t_list = [1, 2, 4, 6, 8]
for i, t in enumerate(t_list):
	shade += 0.1

	y = y_t[:,i]

	## Plot 
	figures_module.plot1d(ax, x, y, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5, label='$t=%s$'%t)


## Add vline
ax.vlines(L-1/2, 0,0.5, lw=0.5)
ax.text(2,  0.75 * ymax, r"$\lambda_n$")
ax.text(L+10, 0.75 * ymax, r"$1 - \lambda_n$")

## Properties of the plot

ax.set_xlabel(r"$n$")
ax.set_ylabel(r"$\lambda_n$ or $1-\lambda_n$")

namefile='%s_Gap.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
