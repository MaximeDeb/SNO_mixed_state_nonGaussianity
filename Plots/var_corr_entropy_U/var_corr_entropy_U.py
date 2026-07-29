import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module


L = 30

nruns = 200
nstep = 4020
ncomp = 100
W_list = [8.0,10.0,20.0]
L_list = [30,40]
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

color = "Blues"
mk = "o"
for L in L_list:
	if L == 40:
		nstep = 1019
		ncomp = 29
		color = "Reds"
		mk = "+"
	shade = 0.5
	for W in W_list:
		print("W=", W)
		## Import the data
		Nreal_runs = 0
		all_S_t = []
		S_max = -np.sum([0.5]*2*L*np.log([0.5]*2*L))
		for run in range(nruns):
			try:
				filename="../../data/MPO/MBL/W%s/run%s_U_Heis_nn_L%s_dt0.005_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W,float(run),L,L,nstep,W)
				with h5.File(filename, 'r') as f:
					Rev_t = np.array(f['Rev_t'])
					t_list = np.array(f['t'])

				Rev_t = Rev_t[:,t_list!=0]
				t_list = t_list[(t_list != 0)]

				Nreal_runs += 1
				S = np.zeros(len(t_list))
				for i, t in enumerate(t_list):
					S[i] = - np.sum(np.abs(Rev_t[:,i])*np.log(np.abs(Rev_t[:,i]))) / S_max
				all_S_t.append(S)
			except:
				continue
		if Nreal_runs == 0:
			continue

		all_S_t = np.array(all_S_t) ## shape: (Nreal_runs, n_time_steps)

		var_S_t = np.std(all_S_t, axis=0)
	
		figures_module.plot1d(ax, t_list, var_S_t, color=mpl.colormaps[color](shade), marker=mk, markersize=2, lw=0.5, label=r"$L=%s, \; W=%s$"%(L,W))
	
		#ax.hlines(S_max, 0, t_list[-1], ls='--', color=mpl.colormaps["Greys"](0.8), lw=0.5)
	
		shade += 0.3

## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$S_{\mathrm{corr}} / S_{\mathrm{max}}$")

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
