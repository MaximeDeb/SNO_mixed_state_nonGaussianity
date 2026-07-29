import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

L = 40

nruns = 500
nsteps = 3010 ## depends on the simulation's final time 
ncomp = 70
W_list = [20.0]
dt = 0.01

ev = np.arange(0,L,2)

## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

shade = 0.3
for W in W_list:
	print("W=", W)
	## Import the data
	y_t = np.zeros((2*L, ncomp))
	Nreal_runs = 0
	for run in range(nruns):
		try:
			filename="../../data/MPO/MBL/W%s/run%s_Sz_Heis_nn_L%s_dt%s_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W,float(run),L,dt,L,nsteps,W)

			with h5.File(filename, 'r') as f:
				y_t += np.array(f['Rev_t']) 
				t_list = np.array(f['t'])
			Nreal_runs += 1
		except:
			continue

	y_t = y_t / Nreal_runs

	y_t = y_t[:,t_list!=0]
	t_list = t_list[(t_list != 0)]


	for i in ev:
		y = 1-y_t[L+i,:]

		figures_module.plot1d(ax, t_list, y, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5)#, label=r"$W=%s$"%W)
		shade += 0.1


## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\Delta$")

#ax.set_xscale('log')
#ax.set_yscale('log')

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
