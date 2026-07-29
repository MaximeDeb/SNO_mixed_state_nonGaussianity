"""
ED toolkit for the OBDMO (one-body density matrix of the vectorized operator)
=============================================================================
Conventions:
  - L fermionic modes, Jordan-Wigner on 2^L dim Hilbert space.
  - Majoranas: g[2j] = c_j + c_j^dag, g[2j+1] = -i(c_j - c_j^dag), {g_a,g_b} = 2 delta_ab.
  - Vectorization: column-stacking vec(A X B) = kron(B^T, A) vec(X).
  - Super-Majoranas on operator space (4^L dim):
      m_a          = kron(I, g_a)                      (left multiplication),  a=0..2L-1
      m_{2L+a}     = i * kron(g_a^T, I) @ Pi           (parity-dressed right mult)
    with Pi = kron(P, P), P = fermion parity = prod_j Z_j.
  - OBDMO occupation matrix: M_AB = <<rho| m_A m_B |rho>> / (2 N), N = Tr(rho^dag rho).
    Hermitian, Tr M = 2L, eigenvalues n_alpha in [0,1].
  - S_lin  = sum n(1-n);  S_corr = -sum n ln n  (natural log).
  - Single-copy covariance: Gamma_ab = -(i/2) Tr(rho [g_a,g_b]) / Tr(rho);
    FAF_k(rho) = L - Tr[(-Gamma^2)^k]/2.
  - Block formula check: FAF1(|rho>>) = 2L + Tr(G2^2) - Tr(G G^T) with
    G2 = covariance of rho^2/N, G_ab = Tr(rho g_a rho g_b)/N (for hermitian rho).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh, logm

# ---------------------------------------------------------------- JW operators
def jw_ops(L, sparse=True):
    """Return list of annihilation ops c_j (sparse CSR, dim 2^L) with JW strings."""
    I2 = sp.identity(2, format='csr', dtype=complex)
    Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
    sm = sp.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))  # |0><1|
    cs = []
    for j in range(L):
        ops = [Z] * j + [sm] + [I2] * (L - j - 1)
        op = ops[0]
        for o in ops[1:]:
            op = sp.kron(op, o, format='csr')
        cs.append(op)
    if not sparse:
        cs = [np.asarray(c.todense()) for c in cs]
    return cs

def majoranas(L, sparse=False):
    cs = jw_ops(L, sparse=True)
    gs = []
    for c in cs:
        gs.append((c + c.conj().T))
        gs.append((-1j) * (c - c.conj().T))
    if not sparse:
        gs = [np.asarray(g.todense()) for g in gs]
    return gs

def parity_op(L):
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    P = np.array([[1.]], dtype=complex)
    for _ in range(L):
        P = np.kron(P, Z)
    return P

# ---------------------------------------------------------------- Hamiltonians
def H_tV(L, t=1.0, V=0.0, dense=True):
    """t-V chain: sum t/2 (c^dag_i c_{i+1} + hc) + V (n_i - 1/2)(n_{i+1} - 1/2)."""
    cs = jw_ops(L, sparse=True)
    dim = 2 ** L
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for i in range(L - 1):
        H = H + (t / 2) * (cs[i].conj().T @ cs[i + 1] + cs[i + 1].conj().T @ cs[i])
        ni = cs[i].conj().T @ cs[i] - 0.5 * sp.identity(dim, dtype=complex)
        nj = cs[i + 1].conj().T @ cs[i + 1] - 0.5 * sp.identity(dim, dtype=complex)
        H = H + V * (ni @ nj)
    return np.asarray(H.todense()) if dense else H.tocsr()

def H_kitaev(L, t=1.0, Delta=0.6, mu=0.4, V=0.0, dense=True):
    """Kitaev chain with optional interaction: pairing breaks charge conservation."""
    cs = jw_ops(L, sparse=True)
    dim = 2 ** L
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for i in range(L - 1):
        H = H - t * (cs[i].conj().T @ cs[i + 1] + cs[i + 1].conj().T @ cs[i])
        H = H + Delta * (cs[i] @ cs[i + 1] + cs[i + 1].conj().T @ cs[i].conj().T)
        if V != 0.0:
            ni = cs[i].conj().T @ cs[i] - 0.5 * sp.identity(dim, dtype=complex)
            nj = cs[i + 1].conj().T @ cs[i + 1] - 0.5 * sp.identity(dim, dtype=complex)
            H = H + V * (ni @ nj)
    for i in range(L):
        H = H - mu * (cs[i].conj().T @ cs[i])
    return np.asarray(H.todense()) if dense else H.tocsr()

# ---------------------------------------------------------------- states
def thermal(H, beta):
    E, U = eigh(H)
    E = E - E.min()
    w = np.exp(-beta * E)
    rho = (U * w) @ U.conj().T
    return rho / np.trace(rho).real

def ground_state(Hs, k=1):
    E, V = spla.eigsh(Hs, k=k, which='SA')
    return E[0], V[:, 0]

def rdm_first_sites(psi, L, ell):
    """RDM of the first ell sites of an L-site JW chain (contiguous, JW-consistent)."""
    M = psi.reshape(2 ** ell, 2 ** (L - ell))
    return M @ M.conj().T

# ---------------------------------------------------------------- single-copy
def covariance(rho, gs):
    """Gamma_ab = -(i/2) Tr(rho [g_a,g_b]) / Tr(rho)."""
    n2 = len(gs)
    tr = np.trace(rho).real
    G = np.zeros((n2, n2), dtype=complex)
    rg = [rho @ g for g in gs]
    for a in range(n2):
        for b in range(n2):
            if a == b:
                continue
            # Tr(rho g_a g_b) computed as Tr((rho g_a) g_b)
            tab = np.sum(rg[a].T * gs[b])
            tba = np.sum(rg[b].T * gs[a])
            G[a, b] = -0.5j * (tab - tba) / tr
    return G

def faf_state(rho, gs, k=1):
    """FAF_k of a state from its covariance matrix (Haug et al. convention)."""
    G = covariance(rho, gs)
    m2 = -G @ G                     # eigenvalues nu_j^2, doubly degenerate
    if k == 1:
        return len(gs) / 2 - np.trace(m2).real / 2
    ev = np.linalg.eigvalsh((m2 + m2.conj().T) / 2)
    return len(gs) / 2 - np.sum(np.sort(ev)[::-1] ** k) / 2

def w_faf(rho, gs):
    """Purity-corrected witness W = FAF1 - 2n(1 - (Tr rho^2)^{1/n}); >0 certifies NG."""
    n = len(gs) // 2
    pur = np.trace(rho @ rho).real
    return faf_state(rho, gs, k=1) - 2 * n * (1 - pur ** (1.0 / n))

# ---------------------------------------------------------------- super-Majoranas
def super_majoranas(L):
    """Sparse 4^L x 4^L super-Majoranas m_A, A=0..4L-1."""
    gs = majoranas(L, sparse=True)
    dim = 2 ** L
    I = sp.identity(dim, format='csr', dtype=complex)
    P = sp.csr_matrix(parity_op(L))
    Pi = sp.kron(P, P, format='csr')          # P^T = P (real diagonal)
    ms = []
    for g in gs:                               # left multiplications
        ms.append(sp.kron(I, g, format='csr'))
    for g in gs:                               # parity-dressed right multiplications
        ms.append(1j * (sp.kron(g.T, I, format='csr') @ Pi))
    return ms

def obdmo(rho, ms=None, L=None):
    """OBDMO occupation matrix M_AB = <<rho| m_A m_B |rho>>/(2N). Returns (M, n_alpha)."""
    if ms is None:
        ms = super_majoranas(L)
    v = np.asarray(rho, dtype=complex).reshape(-1, order='F')   # column-stacking
    N = np.vdot(v, v).real
    mv = [m @ v for m in ms]                                     # m Hermitian
    K = len(ms)
    Gam = np.zeros((K, K), dtype=complex)
    for A in range(K):
        for B in range(K):
            Gam[A, B] = np.vdot(mv[A], mv[B]) / (2 * N)            # <v|m_A m_B|v>/(2N)
    Gam = (Gam + Gam.conj().T) / 2
    n = np.linalg.eigvalsh(Gam)
    return Gam, np.clip(n, 0.0, 1.0)

def s_lin(n):
    return float(np.sum(n * (1 - n)))

def s_corr(n):
    x = n[(n > 1e-300) & (n < 1 - 1e-16)]
    y = 1 - x
    return float(-np.sum(x * np.log(x)) - np.sum(y * np.log(y)) / 1e300 * 0)  # placeholder

def s_corr_full(n):
    """-sum_alpha n ln n over ALL 4L occupations (0 ln 0 := 0)."""
    x = n[n > 1e-300]
    return float(-np.sum(x * np.log(x)))

# ---------------------------------------------------------------- block formula
def obdmo_blocks(rho, gs):
    """FAF1(|rho>>) from the three-block formula (hermitian rho)."""
    N = np.trace(rho @ rho).real
    rho2 = rho @ rho
    G2 = covariance(rho2, gs)                       # covariance of rho^2 / N
    n2 = len(gs)
    rg = [rho @ g for g in gs]
    G = np.zeros((n2, n2), dtype=complex)
    for a in range(n2):
        for b in range(n2):
            G[a, b] = np.sum(rg[a].T * rg[b]) / N   # Tr(rho g_a rho g_b)/N
    faf1 = n2 + np.trace(G2 @ G2).real - np.trace(G @ G.T).real
    return faf1, G2, G

# ---------------------------------------------------------------- Lambda identity
def lambda_commutator_norm2(rho, gs):
    """|| [Lambda, rho x rho] ||_HS^2 by brute force on the doubled space."""
    dim = rho.shape[0]
    Lam = np.zeros((dim * dim, dim * dim), dtype=complex)
    for g in gs:
        Lam += np.kron(g, g)
    P2 = np.kron(rho, rho)
    C = Lam @ P2 - P2 @ Lam
    return float(np.sum(np.abs(C) ** 2))

# ---------------------------------------------------------------- self tests
def self_tests():
    rng = np.random.default_rng(7)
    print("== self tests ==")
    # CAR + hermiticity of super-Majoranas (L=3, dense)
    L = 3
    ms = [np.asarray(m.todense()) for m in super_majoranas(L)]
    err_car = 0.0
    for A in range(4 * L):
        assert np.allclose(ms[A], ms[A].conj().T, atol=1e-12), f"m_{A} not hermitian"
        for B in range(4 * L):
            acom = ms[A] @ ms[B] + ms[B] @ ms[A]
            tgt = 2 * np.eye(4 ** L) if A == B else 0 * acom
            err_car = max(err_car, np.max(np.abs(acom - tgt)))
    print(f"CAR + hermiticity (L=3): max err = {err_car:.2e}")

    # parity cat (L=2): occupations all 1/2, S_lin = 2, S_corr = 4 ln 2
    L = 2
    dim = 4
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 0.5          # |00>
    rho[3, 3] = 0.5          # |11>
    _, n = obdmo(rho, L=L)
    print(f"parity cat: occupations = {np.round(n, 6)}  S_lin = {s_lin(n):.6f} "
          f"(expect 2)  S_corr = {s_corr_full(n):.6f} (expect {4 * np.log(2):.6f})")

    # thermal free fermions (L=4): S_lin, S_corr at machine precision
    L = 4
    gs = majoranas(L)
    H0 = H_tV(L, V=0.0)
    ms4 = super_majoranas(L)
    for beta in [0.3, 1.0, 4.0]:
        rho = thermal(H0, beta)
        _, n = obdmo(rho, ms=ms4)
        faf1_blocks, _, _ = obdmo_blocks(rho, gs)
        print(f"free thermal beta={beta}: S_lin={s_lin(n):.3e}  S_corr={s_corr_full(n):.3e}  "
              f"FAF1_blocks={faf1_blocks:.3e}  (all ~0)")

    # thermal Kitaev (pairing, Gaussian beyond charge conservation)
    HK = H_kitaev(L, V=0.0)
    rho = thermal(HK, 1.3)
    _, n = obdmo(rho, ms=ms4)
    print(f"kitaev thermal (paired, Gaussian): S_lin={s_lin(n):.3e}  S_corr={s_corr_full(n):.3e}")

    # interacting thermal: strictly > 0; blocks formula == 2 S_lin
    HV = H_tV(L, V=1.0)
    rho = thermal(HV, 1.0)
    _, n = obdmo(rho, ms=ms4)
    faf1_blocks, _, _ = obdmo_blocks(rho, gs)
    print(f"t-V thermal V=1: S_lin={s_lin(n):.6f}  FAF1_blocks/2={faf1_blocks / 2:.6f} (must match)")

    # Lambda identity on random hermitian rho and on thermal states (L=4)
    for name, rho in [
        ("random", None),
        ("t-V thermal", thermal(H_tV(L, V=1.3), 0.8)),
        ("kitaev+V thermal", thermal(H_kitaev(L, V=0.9), 1.1)),
        ("free thermal", thermal(H_tV(L, V=0.0), 0.7)),
    ]:
        if rho is None:
            A = rng.normal(size=(2 ** L, 2 ** L)) + 1j * rng.normal(size=(2 ** L, 2 ** L))
            rho = A @ A.conj().T
            rho = rho / np.trace(rho).real
            # project onto even-parity operators (Lambda criterion assumes even rho)
            P = parity_op(L)
            rho = (rho + P @ rho @ P) / 2
        N = np.trace(rho @ rho).real
        lhs = lambda_commutator_norm2(rho, gs)
        _, n = obdmo(rho, ms=ms4)
        rhs = 4 * N ** 2 * s_lin(n)
        rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
        print(f"identity [{name:18s}]: LHS={lhs:.6e}  RHS=4N^2 S_lin={rhs:.6e}  rel.err={rel:.2e}")

if __name__ == "__main__":
    self_tests()
