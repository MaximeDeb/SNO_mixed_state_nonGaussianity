import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

model_list = ["IRLM"]

L = 100
dt = 0.01
nsteps = 5010
U = -0.05

ev = np.arange(0,L,4)
        
for model in model_list:
	## LateX properties of the plot
	fig, ax = figures_module.prepare_standard_figure(ncols=1)

	print(model)

	## Import the data
	if model == "IRLM":
		filename = "../../data/MPO/IRLM/Sz_IRLM_L%s_dt%s_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_Uint%s_V0.1_gamma0.5_ed0.h5"%(L,dt,L,nsteps,U)
	elif model == "Heisenberg":
		filename = "../../data/MPO/Heisenberg/U_Heis_nn_L50_dt0.005_alpha-1_Truncationglobal_chi1024_Sect50_TrottOrder4_Nsteps2020_phys_dims1_d2_J1_Jz1_periodT0_hmean0_hdrive0.h5"
	elif model == "XX":
		filename = "../../data/XX/R_spectrum_XX_L8_dt0.1.h5"
	elif model == "nnn_Heisenberg":
		filename = "../../data/nnn_Heisenberg/R_spectrum_nnn_Heisenberg_J1_J21_Jz1_Jz21_L8_dt0.1.h5"
	elif model == "Diagonal":
		filename = "../../data/Diagonal/R_spectrum_Diagonal_L8_dt0.1.h5"

	with h5.File(filename, 'r') as f:
		y_t = np.array(f['Rev_t'])
		t_list = np.array(f['t'])
		Err_t = np.array(f['CumErr_t'])

	y_t = y_t[:,t_list>0]
	t_list = t_list[t_list>0]

	shade = 0.3

	for i in ev:
		shade += 0.1

		y = 1-y_t[L+i,:]
		## Plot 
		figures_module.plot1d(ax, t_list, y, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5)#, label='$n=%s$'%i)

	## Properties of the plot
	ax.set_xlabel(r"$t$")
	ax.set_ylabel(r"$\lambda_n(t)$")

	#ax.set_ylim(1e-16,1e-1)

	ax.set_yscale('log') if model == "IRLM" else None

	namefile='%s_%s.pdf'%(sys.argv[0][:-3], model)

	fig.tight_layout()
	plt.savefig(namefile,bbox_inches='tight', dpi=300)
	plt.draw()
