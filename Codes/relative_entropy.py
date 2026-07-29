"""Relative entropy of non-Gaussianity from the DEFINITION.
   S(rho||rho_G) = Tr(rho log rho) - Tr(rho log rho_G),
   rho_G = Gaussian state with the SAME covariance matrix as rho.
   rho_G is built explicitly: log rho_G = (i/4) sum_ab W_ab gamma_a gamma_b - log Z,
   with W real antisymmetric sharing Schur vectors of Gamma and blocks
   w_j = log((1+nu_j)/(1-nu_j)) = 2 artanh(nu_j).
"""
import numpy as np
from scipy.linalg import schur, expm, logm

def gaussianize(Gamma, gs, tol=1e-12):
    """Return (log_rhoG_matrix, rhoG) for the Gaussian state with covariance Gamma."""
    T, O = schur(np.real(Gamma), output="real")       # Gamma = O T O^T, T block-antisym
    n2 = Gamma.shape[0]
    W = np.zeros_like(T)
    for j in range(0, n2, 2):
        nu = T[j, j+1]                        # signed block value
        nu = np.clip(nu, -1+1e-12, 1-1e-12)
        w = np.log((1-nu)/(1+nu))             # = -2 artanh(nu); sign fixed by single-mode check
        W[j, j+1] = w; W[j+1, j] = -w
    Wor = O @ W @ O.T                         # back to original Majorana basis
    d = gs[0].shape[0]
    A = np.zeros((d, d), dtype=complex)
    for a in range(n2):
        for b in range(n2):
            if abs(Wor[a, b]) > tol:
                A = A + (1j/4)*Wor[a, b]*(gs[a] @ gs[b])
    # normalize: log rhoG = A - log Z
    ev = np.linalg.eigvalsh(0.5*(A+A.conj().T))
    logZ = np.log(np.exp(ev - ev.max()).sum()) + ev.max()
    log_rhoG = A - logZ*np.eye(d)
    rhoG = expm(A); rhoG = rhoG/np.trace(rhoG).real
    return log_rhoG, rhoG

def rel_ent_nG(rho, gs, covariance):
    """S(rho || rho_G) computed from the definition."""
    G = covariance(rho, gs)
    log_rhoG, rhoG = gaussianize(G, gs)
    w, V = np.linalg.eigh(rho)
    w = np.clip(w, 1e-16, None)
    log_rho = (V * np.log(w)) @ V.conj().T
    S = np.trace(rho @ log_rho).real - np.trace(rho @ log_rhoG).real
    return S, rhoG