import numpy as np, time
from obdmo_ed import (H_tV, majoranas, super_majoranas, obdmo, s_lin, s_corr_full,
                      faf_state, w_faf, ground_state)
from scipy.linalg import eigh

L = 10
t0 = time.time()
ms = super_majoranas(L); gs = majoranas(L)
print(f"super-majoranas built in {time.time()-t0:.1f}s", flush=True)
H = H_tV(L, V=2.0)
E, U = eigh(H); psi = U[:, 0]
P = np.outer(psi, psi.conj())
d = 2**L
ps = np.concatenate([np.linspace(0, 0.9, 19), np.linspace(0.92, 0.995, 6)])
rows = []
for p in ps:
    rho = (1-p)*P + p*np.eye(d)/d
    faf = faf_state(rho, gs)
    W = w_faf(rho, gs)
    _, n = obdmo(rho, ms=ms)
    rows.append((p, faf, W, s_lin(n), s_corr_full(n)))
    print(f"p={p:5.3f}  FAF1={faf:8.4f}  W={W:+.5f}  S_lin={rows[-1][3]:.4e}  S_corr={rows[-1][4]:.4e}", flush=True)
rows = np.array(rows)
np.savez("blind_data.npz", p=rows[:,0], faf=rows[:,1], W=rows[:,2], slin=rows[:,3], scorr=rows[:,4])
blind = (rows[:,2] <= 0) & (rows[:,4] > 1e-8)
print("blind window p:", rows[blind][:,0] if blind.any() else "NONE")
