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
dt = 0.005
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

color = "Blues"
mk = "o"
for L in L_list:
	if L == 40:
		nstep = 3010
		ncomp = 70
		dt = 0.01
		color = "Reds"
		mk = "+"
	shade = 0.5
	for W in W_list:
		print("W=", W)
		## Import the data
		y_t = np.zeros((2*L, ncomp))
		Nreal_runs = 0
		for run in range(nruns):
			try:
				filename="../../data/MPO/MBL/W%s/run%s_Sz_Heis_nn_L%s_dt%s_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W,float(run),L,dt,L,nstep,W)
				with h5.File(filename, 'r') as f:
					y_t += np.array(f['Rev_t']) 
					t_list = np.array(f['t'])
				Nreal_runs += 1
			except:
				continue
		if Nreal_runs == 0:
			continue
	
		y_t = y_t / Nreal_runs
	
		y_t = y_t[:,t_list!=0]
		t_list = t_list[(t_list != 0)]

		Smax = - np.sum([0.5]*2*L*np.log([0.5]*2*L))
	
		ymax = 0.4
		x = np.arange(2*L)
	
		S = np.zeros(len(t_list))
		for i, t in enumerate(t_list):
			y = y_t[:,i]
			S[i] = - np.sum(np.abs(y)*np.log(np.abs(y)))
	
		figures_module.plot1d(ax, t_list, S/Smax, color=mpl.colormaps[color](shade), marker=mk, markersize=2, lw=0.5, label=r"$L=%s, \; W=%s$"%(L,W))
	
		#S_max = -np.sum([0.5]*2*L*np.log([0.5]*2*L))
		#ax.hlines(S_max, 0, t_list[-1], ls='--', color=mpl.colormaps["Greys"](0.8), lw=0.5)
	
		shade += 0.3

## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$S_{\mathrm{corr}} / S_{\mathrm{max}}$")

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
