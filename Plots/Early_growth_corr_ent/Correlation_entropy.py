import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import h5py as h5
sys.path.append("..")
import figures_module


mod_list = ["Heis_nn", "IRLM"]
color_list = ["Blues", "Reds"]
L = 50

nruns = 500
U_list = [[0.75, 1.0, 1.25], [0.01,0.1,0.2]]
nsteps = 509
        
## LateX properties of the plot
fig, ax = figures_module.prepare_standard_figure(ncols=1)

legend_lines = [
    Line2D([], [], color='black', linestyle='-', label='$S^{z}$', lw=0.5),
    Line2D([], [], color='black', linestyle='--', label='$U$', lw=0.5),
]

ls = "solid"
V = 0.2
for op in ["Sz", "U"]:
	if op == "U":
		ls = "dashed"
		V = 0.1
	for i, model in enumerate(mod_list):
		shade = 0.3
		color = color_list[i]
		for U in U_list[i]:
			print("U=", U)
			## Import the data
			Nreal_runs = 0
			if model == "IRLM":
				filename="../../data/MPO/%s/%s_%s_L%s_dt0.01_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_Uint%s_V%s_gamma0.5_ed0.h5"%(model,op,
				model, L, L, nsteps, U, V)
			elif model == "Heis_nn":
				filename="../../data/MPO/Heisenberg/%s_%s_L%s_dt0.01_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz%s_periodT0_hmean0_hdrive0.h5"%(op, model,
				L, L, nsteps, U)

			with h5.File(filename, 'r') as f:
				y_t = np.array(f['Rev_t']) 
				t_list = np.array(f['t'])
				error = np.array(f['CumErr_t'])
			Nreal_runs += 1

			y_t = y_t / Nreal_runs

			y_t = y_t[:,t_list!=0]
			err = np.sum(error, axis=0)[t_list != 0]
			t_list = t_list[(t_list != 0)]

			ymax = 0.4
			x = np.arange(2*L)

			S_max = -np.sum([0.5]*2*L*np.log([0.5]*2*L))

			S = np.zeros(len(t_list))
			for i, t in enumerate(t_list):
				y = y_t[:,i]
				y[y==0] = 1e-15
				S[i] = - np.sum(np.abs(y)*np.log(np.abs(y)))

			figures_module.plot1d(ax, t_list, S/S_max, color=mpl.colormaps[color](shade), ls=ls, marker='o', markersize=0, lw=0.5, label=r"$%s, U=%s$"%(op,U))

			if (op == "Sz"):
				if model == "Heis_nn":
					legend_lines.append( Line2D([], [], color=mpl.colormaps[color](shade), linestyle='-', label=r'$J_z=%s$'%U, lw=0.5))
				elif model == "IRLM":
					legend_lines.append( Line2D([], [], color=mpl.colormaps[color](shade), linestyle='-', label=r'$U=%s$'%U, lw=0.5))


			#figures_module.plot1d(ax, t_list, S_max - S, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5, label=r"$U=%s$"%U)

			# Plot the error
			#ax2 = ax.twinx()
			#ax2.set_ylabel('Error')
			#ax2.set_yscale('log')
			#figures_module.plot1d(ax2, t_list, err, color=mpl.colormaps["Reds"](shade), marker='o', markersize=2, lw=0.5, label="Error")

			#ax.hlines(S_max, 0, t_list[-1], ls='--', color=mpl.colormaps["Greys"](0.8), lw=0.5)

			shade += 0.3

figures_module.plot1d(ax, t_list, 7e-6*t_list**(2), color=mpl.colormaps["Greys"](0.6), marker='+', markersize=0, ls='dashed', lw=.5, label=r"$t^{2}$")
figures_module.plot1d(ax, t_list, 4e-1*t_list**(4), color=mpl.colormaps["Greys"](0.6), marker='+', markersize=0, ls='dashed', lw=.5, label=r"$t^{2}$")
figures_module.plot1d(ax, t_list, 2e-5*t_list**(6), color=mpl.colormaps["Greys"](0.6), marker='+', markersize=0, ls='dashed', lw=.5, label=r"$t^{2}$")

ax.set_yscale('log')
ax.set_xscale('log')

ax.legend(handles=legend_lines, loc = "lower right", ncol=2)
#ax2.legend(loc='lower center')

## Properties of the plot
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$S_{\mathrm{corr}}/S_{\mathrm{max}}$")

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
