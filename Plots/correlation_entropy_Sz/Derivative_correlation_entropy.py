import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module


model = "IRLM"
L = 100

V_list = [0.1, 0.2]
U_list = [0.01, -0.05, -0.1, 0.05, 0.1, 0.2, 0.3]
nsteps = 6020
ncomp = 80
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

for V in V_list:
	if V == 0.2:
		color = "Reds"
	else:
		color = "Blues"
	shade = 0.3
	for U in U_list:
		if U == 0.2:
			nsteps = 6020
			ncomp = 80
			dt = 0.005
		else:
			nsteps = 5010
			ncomp = 60
			dt = 0.01
		print("U=", U)
		## Import the data
		y_t = np.zeros((2*L, ncomp))
		Nreal_runs = 0
		if model == "IRLM":
			filename="../../data/MPO/%s/Sz_%s_L%s_dt%s_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_Uint%s_V%s_gamma0.5_ed0.h5"%(model, model, L, dt,	L, nsteps, U, V)
		elif model == "Heis_nn":
			filename="../../data/MPO/Heisenberg/Sz_%s_L%s_dt0.005_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps2020_phys_dims1_d2_J1_Jz1_periodT0_hmean0_hdrive0.h5"%(model, L, L)

		try:
			with h5.File(filename, 'r') as f:
				y_t = np.array(f['Rev_t']) 
				t_list = np.array(f['t'])
				error = np.array(f['CumErr_t'])
		except:
			print("File not found: %s" % filename)
			continue
		print(filename)
		Nreal_runs += 1

		y_t = y_t / Nreal_runs

		y_t = y_t[:,t_list!=0]
		err = np.sum(error, axis=0)[t_list != 0]
		t_list = t_list[(t_list != 0)]

		ymax = 0.4
		x = np.arange(2*L)

		S = np.zeros(len(t_list))
		for i, t in enumerate(t_list):
			y = y_t[:,i] + 1e-17
			S[i] = - np.sum(np.abs(y)*np.log(np.abs(y)))

		deriv = S[1:] - S[:-1]

		S_max = -np.sum([0.5]*2*L*np.log([0.5]*2*L))
		figures_module.plot1d(ax, t_list[1:], deriv, color=mpl.colormaps[color](shade), marker='o', markersize=2, lw=0.5, label=r"$V=%s, U=%s$"%(V,U))

		# Plot the error
		#ax2 = ax.twinx()
		#ax2.set_ylabel('Error')
		#ax2.set_yscale('log')
		#figures_module.plot1d(ax2, t_list, err, color=mpl.colormaps["Reds"](shade), marker='o', markersize=2, lw=0.5, label="Error")

		#ax.hlines(S_max, 0, t_list[-1], ls='--', color=mpl.colormaps["Greys"](0.8), lw=0.5)

		shade += 0.15

#ax.set_xscale('log')
#ax.set_yscale('log')

ax.legend()
#ax2.legend(loc='lower center')

## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$S_{\mathrm{corr}}$")

namefile='%s_%s.pdf'%(sys.argv[0][:-3], model)

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
