import numpy as np
import scipy as sp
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
W_list = [10.0]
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
		color = "Reds"
		mk = "+"
		dt = 0.01
	shade = 0.5
	for W in W_list:
		print("W=", W)
		## Import the data
		y_t = np.zeros((2*L, ncomp))
		Nreal_runs = 0
		for run in range(nruns):
			try:
				filename="../../data/MPO/MBL/W%s/run%s_U_Heis_nn_L%s_dt%s_alpha-1_Truncationglobal_chi1024_Sect%s_TrottOrder4_Nsteps%s_phys_dims1_d2_J1_Jz1_W%s_periodT0_hmean0_hdrive0.h5"%(W,float(run),L,dt,L,nstep,W)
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

		Smax = - np.sum([0.5]*2*L*np.log([0.5]*2*L))
	
		ymax = 0.4
		t_list = t_list[(t_list != 0)]
		S = np.zeros(len(t_list))
		for i, t in enumerate(t_list):
			y = y_t[:,i]
			S[i] = - np.sum(np.abs(y)*np.log(np.abs(y)))
		
		y_t = S/Smax
		t   = t_list

		## Interpolate the data
		f = sp.interpolate.interp1d(t, y_t, kind='quadratic')
		t = np.arange(t[0], t[-1], 0.05)
		y_t = f(t)

		## FFT
		dt = t[1]-t[0]
		y_w = np.fft.fft(y_t) * dt
		w   = np.fft.fftfreq(len(t),dt)* 2*np.pi

		a = np.argsort(w)
		w = w[a]
		y_w = y_w[a]

		## Plot
		figures_module.plot1d(ax, w, y_w, color=mpl.colormaps[color](shade), marker=mk, markersize=2, lw=0.5, label=r"$L=%s, \; W=%s$"%(L,W))
	
		shade += 0.3

ax.set_xlim(-2,2)

## Properties of the plot
ax.set_xlabel(r"$\omega$")
ax.set_ylabel(r"$S_{\mathrm{corr}}(\omega)$")

namefile='%s.pdf'%(sys.argv[0][:-3])

fig.tight_layout()
plt.savefig(namefile,bbox_inches='tight', dpi=300)
plt.draw()
