import numpy as np
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import h5py as h5
sys.path.append("..")
import figures_module

model_list = ["XX", "Heisenberg", "nnn_Heisenberg", "IRLM", "Diagonal"]

L = 8
dt = 0.1
        
for model in model_list:
	## LateX properties of the plot
	fig, ax = figures_module.prepare_standard_figure(ncols=2)

	print(model)

	## Import the data
	if model == "IRLM":
		filename = "../../data/ED/IRLM/R_spectrum_IRLM_U-0.2_V0.1_t0.5_L8_dt0.1.h5"
	elif model == "Heisenberg":
		filename = "../../data/ED/Heisenberg/R_spectrum_Heisenberg_J1_Jz1_L8_dt0.1.h5"
	elif model == "XX":
		filename = "../../data/ED/XX/R_spectrum_XX_L8_dt0.1.h5"
	elif model == "nnn_Heisenberg":
		filename = "../../data/ED/nnn_Heisenberg/R_spectrum_nnn_Heisenberg_J1_J21_Jz1_Jz21_L8_dt0.1.h5"
	elif model == "Diagonal":
		filename = "../../data/ED/Diagonal/R_spectrum_Diagonal_L8_dt0.1.h5"

	with h5.File(filename, 'r') as f:
		y_t = np.array(f['U_t'])
		t_list = np.array(f['t'])

	ymax = 0.4
	x = np.arange(2*L)
	shade=0.1
	for t in [0.1,1,4]:
		shade += 0.2

		cpt = np.where(t==t_list)[0][0]

		y = y_t[cpt]

		y2 = y.copy()
		y2[L:] = 1-y2[L:]

		## Plot 
		figures_module.plot1d(ax[0], x, y, color=mpl.colormaps["Blues"](shade), marker='o', markersize=3, lw=0.5, label='$t=%s$'%t)
		figures_module.plot1d(ax[1], x, y2, color=mpl.colormaps["Blues"](shade), marker='o', markersize=3, lw=0.5, label='$t=%s$'%t)

	## Add vline
	ax[1].vlines(L-1/2, 0,0.5, lw=0.5)
	ax[1].text(2,  0.75 * ymax, r"$\lambda_n$")
	ax[1].text(10, 0.75 * ymax, r"$1 - \lambda_n$")

	## Properties of the plot

	ax[0].set_xlabel(r"$n$")
	ax[0].set_ylabel(r"Spectrum $\lambda_n$ of $R[U(t)]$")

	ax[1].set_xlabel(r"$n$")
	ax[1].set_ylabel(r"$\lambda_n$ or $1-\lambda_n$")

	ax[1].set_yscale('log')
	#ax[1].set_ylim([0,ymax])

	namefile='%s_%s.pdf'%(sys.argv[0][:-3], model)

	fig.tight_layout()
	plt.savefig(namefile,bbox_inches='tight', dpi=300)
	plt.draw()
