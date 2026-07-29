import numpy as np
from obdmo_ed import (H_tV, H_kitaev, thermal, majoranas, super_majoranas, obdmo,
                      s_lin, s_corr_full, faf_state, w_faf, ground_state,
                      rdm_first_sites, lambda_commutator_norm2, parity_op)
import scipy.sparse as sp
import time

rng = np.random.default_rng(3)

# ---------------------------------------------------------------- Fig 1: thermal, L=8
if False: ## We don't compute fig 1
    L = 12
    print(f"building super-majoranas L={L} ...", flush=True)
    t0 = time.time()
    ms8 = super_majoranas(L)
    gs8 = majoranas(L)
    print(f"  done in {time.time() - t0:.1f}s", flush=True)

    Ts = np.logspace(-1.3, 1.7, 25)
    Vs = [0.0, 0.5, 1.0, 2.0]
    res = {V: {"faf": [], "scorr": [], "slin": [], "wfaf": []} for V in Vs}
    from scipy.linalg import eigh
    for V in Vs:
        H = H_tV(L, V=V)
        E, U = eigh(H); E -= E.min()
        for T in Ts:
            w = np.exp(-E / T)
            rho = (U * w) @ U.conj().T
            rho /= np.trace(rho).real
            _, n = obdmo(rho, ms=ms8)
            res[V]["scorr"].append(s_corr_full(n))
            res[V]["slin"].append(s_lin(n))
            res[V]["faf"].append(faf_state(rho, gs8))
            res[V]["wfaf"].append(w_faf(rho, gs8))
            print(f"V={V} T={T:.3f}  FAF1={res[V]['faf'][-1]:.4f}  W={res[V]['wfaf'][-1]:+.4f}  "
                  f"S_corr={res[V]['scorr'][-1]:.4e}", flush=True)

    np.savez("fig1_data.npz", Ts=Ts, Vs=Vs,
             **{f"faf_{V}": np.array(res[V]["faf"]) for V in Vs},
             **{f"scorr_{V}": np.array(res[V]["scorr"]) for V in Vs},
             **{f"slin_{V}": np.array(res[V]["slin"]) for V in Vs},
             **{f"wfaf_{V}": np.array(res[V]["wfaf"]) for V in Vs})

    # spectra at fixed T for Fig 3a
    Tfix = 1.0
    spec = {}
    for V in [0.0, 0.5, 1.0, 2.0]:
        H = H_tV(L, V=V)
        rho = thermal(H, 1.0 / Tfix)
        _, n = obdmo(rho, ms=ms8)
        d = np.sort(np.minimum(n, 1 - n))[::-1]      # distance of occupations from {0,1}
        spec[V] = d
    np.savez("fig3a_data.npz", **{f"d_{V}": spec[V] for V in spec}, Tfix=Tfix)

# ---------------------------------------------------------------- Fig 2: RDM, L=12
if False:
    L12 = 12
    ells = list(range(1, L12))
    out2 = {}
    for V in [0.0, 1.0]:
        Hs = H_tV(L12, V=V, dense=False)
        E0, psi = ground_state(Hs)
        print(f"L=12 V={V}: E0={E0:.6f}", flush=True)
        fafs, scs, slins = [], [], []
        for ell in ells:
            rho_A = rdm_first_sites(psi, L12, ell)
            gsA = majoranas(ell)
            msA = super_majoranas(ell)
            _, n = obdmo(rho_A, ms=msA)
            fafs.append(faf_state(rho_A, gsA))
            scs.append(s_corr_full(n))
            slins.append(s_lin(n))
            print(f"  ell={ell}: FAF1={fafs[-1]:.4f}  S_corr={scs[-1]:.4e}", flush=True)
        out2[V] = (np.array(fafs), np.array(scs), np.array(slins))
    np.savez("fig2_data.npz", ells=np.array(ells),
             faf_0=out2[0.0][0], sc_0=out2[0.0][1], sl_0=out2[0.0][2],
             faf_1=out2[1.0][0], sc_1=out2[1.0][1], sl_1=out2[1.0][2])

# ---------------------------------------------------------------- Fig 3b: identity check
L5 = 4
gs4 = majoranas(L5)
ms4 = super_majoranas(L5)
P4 = parity_op(L5)
rows = []

for name, rho in [("tV", thermal(H_tV(L5, V=1.2), 1.0)),
                  ("kitV", thermal(H_kitaev(L5, V=0.8), 0.9))]:
    N = np.trace(rho @ rho).real
    lhs = lambda_commutator_norm2(rho, gs4)
    _, n = obdmo(rho, ms=ms4)
    rows.append((lhs, 4 * N**2 * s_lin(n)))


for trial in range(12):
    A = rng.normal(size=(2**L5, 2**L5)) + 1j * rng.normal(size=(2**L5, 2**L5))
    rho = A @ A.conj().T; rho /= np.trace(rho).real
    rho = (rho + P4 @ rho @ P4) / 2
    N = np.trace(rho @ rho).real
    lhs = lambda_commutator_norm2(rho, gs4)
    _, n = obdmo(rho, ms=ms4)
    rhs = 4 * N**2 * s_lin(n)
    rows.append((lhs, rhs))

rows = np.array(rows)
np.savez("fig3b_data.npz", lhs=rows[:,0], lhs_tV=rows[0, 0], lhs_Kit=rows[1,0], lhs_rand=rows[2:,0], rhs=rows[:, 1])
rel = np.abs(rows[:, 0] - rows[:, 1]) / np.maximum(rows[:, 0], 1e-30)
print("identity rel errors:", rel)
print("ALL DONE")
