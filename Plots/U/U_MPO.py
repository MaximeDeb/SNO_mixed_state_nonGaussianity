import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

model_list = ["IRLM"]

L = 50
dt = 0.01
        
for model in model_list:
	## LateX properties of the plot
	fig, ax = figures_module.prepare_standard_figure(ncols=1)

	print(model)

	## Import the data
	if model == "IRLM":
		filename = "../../data/MPO/IRLM/U_IRLM_L50_dt0.005_alpha-1_Truncationglobal_chi1024_Sect50_TrottOrder4_Nsteps2020_phys_dims1_d2_Uint0.2_V0.1_gamma0.5_ed0.h5"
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

	ymax = 0.4
	x = np.arange(2*L)
	shade = 0.4

	for t in [1,2,5,10]:
		shade += 0.1
		cpt = np.where(t==np.round(t_list,4))[0][0]

		y = y_t[:,cpt]

		y2 = y.copy()
		y2[L:] = 1 - y2[L:] if model == "IRLM" else y2[L:]

		## Plot 
		figures_module.plot1d(ax, x, y2, color=mpl.colormaps["Blues"](shade), marker='o', markersize=2, lw=0.5, label='$t=%s$'%t)

	## Add vline
	if model == "IRLM":
		ax.vlines(L-1/2, 0,0.5, lw=0.5)
		ax.text(2,  0.75 * ymax, r"$\lambda_n$")
		ax.text(L+10, 0.75 * ymax, r"$1 - \lambda_n$")

	## Properties of the plot

	ax.set_xlabel(r"$n$")
	ax.set_ylabel(r"$\lambda_n$ or $1-\lambda_n$")

	ax.set_yscale('log') if model == "IRLM" else None

	namefile='%s_%s.pdf'%(sys.argv[0][:-3], model)

	fig.tight_layout()
	plt.savefig(namefile,bbox_inches='tight', dpi=300)
	plt.draw()
