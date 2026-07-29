import numpy as np
from numpy.linalg import eigvalsh, norm
from obdmo_ed import (H_tV, majoranas, super_majoranas, obdmo, s_lin, s_corr_full,
                      faf_state, w_faf, covariance)
from relative_entropy import rel_ent_nG
from scipy.linalg import eigh

L = 4
d = 2**L
beta = 2.0
gs = majoranas(L)
ms = super_majoranas(L)

H0 = H_tV(L,V=0.0)
E, U = eigh(H0)

w = np.exp(-beta*(E-E.min())) ## Boltzmann weight
w /= w.sum()
rhoG = (U*w) @ U.conj().T ## Gibbs state

M = gs[0] @ gs[1] @ gs[2] @ gs[5] ## Majorana string
O4 = 0.5*(M+M.conj().T)
if norm(O4)<1e-10:
    O4 = 0.5j*(M-M.conj().T)

## We want to make the perturbation orthogonal to Id, all \gamma_a \gamma_b, and |\rho_G>
basis = [np.eye(d,dtype=complex)] + [gs[a] @ gs[b] for a in range(2*L) for b in range(a+1,2*L)] + [rhoG]
Xi = O4.astype(complex)
for _ in range(3):
    for B in basis: Delta = Xi - (np.trace(B.conj().T @ Xi) / np.trace(B.conj().T @ B)) * B
Xi = Xi / norm(Xi)
print("orthogonality residual:", max(abs(np.trace(B.conj().T @ Xi)) for B in basis))

def pf4(G,idx):
    a,b,c,e = idx
    return G[a,b]*G[c,e] - G[a,c]*G[b,e] + G[a,e]*G[b,c]

Gam_rhoG = covariance(rhoG, gs)
obdmo_rhoG, n = obdmo(rhoG, ms=ms)

eps_list = np.linspace(0,0.028,20)
rows=[]
print(f"{'eps':>7} {'minEig':>11} {'W_FAF':>10} {'S_corr':>11} {'delta_relent':>13} {'Wick':>10}")
for eps in eps_list:
    rho = rhoG + eps*Xi
    lmin = eigvalsh(rho).min().real
    W = w_faf(rho,gs)

    obdmo_rho, n = obdmo(rho, ms=ms)
    Gam_rho = covariance(rho,gs)

    sc = s_corr_full(n)
    delta,_ = rel_ent_nG(rho,gs,covariance) if lmin>0 else (np.nan,None)

    print("|Gam_eps - Gam_G|: ", np.sum(np.abs(Gam_rho - Gam_rhoG)))
    print("|Gam(s)_eps - Gam(s)_G|: ", np.sum(np.abs(obdmo_rho - obdmo_rhoG)))
    print("|Tr(rho) - Tr(rho_G)|/eps^2: ", (np.abs(np.trace(rhoG@rhoG) - np.trace(rho@rho)))/eps**2)

    idx = (0,1,2,5)

    four = np.trace(rho @ gs[0] @ gs[1] @ gs[2] @ gs[5])
    viol = abs(abs(four) - abs(-pf4(1j*Gam_rho,idx)))
    rows.append((eps, lmin, W, sc, delta, viol))
    print(f"{eps:7.4f} {lmin:+11.3e} {W:+10.5f} {sc:11.4e} {delta:13.5e} {viol:10.3e}")
r = np.array(rows)
np.savez("blindstate_data.npz", eps=r[:,0], lmin=r[:,1], W=r[:,2], scorr=r[:,3], delta=r[:,4], viol=r[:,5])