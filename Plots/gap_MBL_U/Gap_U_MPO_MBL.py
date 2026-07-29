import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

L = 30

nruns = 500
nsteps = 4020 ## depends on the simulation's final time 
ncomp = 100
W_list = [8.0, 10.0]
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

shade = 0.5
for W in W_list:
	print("W=", W)
	## Import the data
	y_t = np.zeros((2*L, ncomp))
	Nreal_runs = 0
	for run in range(nruns):
		try:
			filename="../../data/MPO/MBL/W%s/run%s_U_Heis_nn_L30_dt0.005_alpha-1_Truncationglobal_chi1024_Sect30_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W,float(run),nsteps,W)

			with h5.File(filename, 'r') as f:
				y_t += np.array(f['Rev_t']) 
				t_list = np.array(f['t'])
			Nreal_runs += 1
		except:
			continue

	y_t = y_t / Nreal_runs

	y_t = y_t[:,t_list!=0]
	t_list = t_list[(t_list != 0)]

	ymax = 0.4
	x = np.arange(2*L)

	gap = np.zeros(len(t_list))
	for i, t in enumerate(t_list):
		y = y_t[:,i]
		gap[i] = y[L] - y[L-1]

	figures_module.plot1d(ax, t_list, gap, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5, label=r"$W=%s$"%W)

	shade += 0.3

## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\Delta$")

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
