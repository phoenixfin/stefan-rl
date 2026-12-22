"""Batched solver for the one-dimensional two-phase Stefan problem (the plant that the QSS ODE approximates).

Model (non-dimensional, same constants as env_v2)
    liquid  0 < x < s(t):   rc * u_t = K1 u_xx,   u(0,t) = q(t) (controlled wall temperature)
    solid   s(t) < x < L:   rc * v_t = K2 v_xx,   v(L,t) = T_INF
    interface x = s(t):     u = v = 0 (melting temperature),   RL * sdot = -K1 u_x(s-) + K2 v_x(s+)
with rc the volumetric heat capacity (equal in both phases) and RL = rho*lambda the latent heat per volume.
The Stefan number is  Ste = rc*|T_INF| / RL.  As Ste -> 0 the profiles become linear at every instant and the
interface obeys the QSS ODE of env_v2,  RL*sdot = K1 q/s - K2|T_INF|/(L-s).

Numerics.  Front-fixing (Landau) coordinates xi = x/s in the liquid and eta = (x-s)/(L-s) in the solid map both
phases to [0,1]; second-order central differences in space (N intervals per phase); backward Euler in time for the
two temperature fields with the interface speed lagged inside the convective term; the interface position is then
advanced with the new gradients (first-order accurate).  Everything is vectorised over a batch of episodes
(arrays are laid out as [node, episode]) and each phase is a tridiagonal system solved by the Thomas algorithm.
The equilibrium of the discrete scheme is the exact QSS equilibrium s_eq(q) for every Ste (linear profiles are
reproduced exactly by the difference operators), so Ste changes the transient, not the steady state.
"""
from __future__ import annotations

import numpy as np

from .env_v2 import DT, K1, L, RL, S_HI, S_LO, T_INF


def ste_to_rc(ste):
    """Volumetric heat capacity for a given Stefan number Ste = rc*|T_INF|/RL."""
    return ste * RL / abs(T_INF)


def thomas(a, b, c, d):
    """Solve tridiagonal systems; arrays have shape [n, batch]; a[0] and c[-1] are unused."""
    n = b.shape[0]
    cp = np.empty_like(b)
    dp = np.empty_like(d)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.empty_like(d)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class TwoPhaseStefan:
    """State of a batch of two-phase Stefan problems with piecewise-constant wall temperature."""

    def __init__(self, s0, k2, ste, N=40, substeps=10, q0=1.4, k1=K1, clip=True):
        s0 = np.asarray(s0, dtype=float)
        self.B = s0.shape[0]
        self.N, self.m, self.clip = int(N), int(substeps), clip
        self.k1 = k1
        self.k2 = np.broadcast_to(np.asarray(k2, dtype=float), (self.B,)).copy()
        self.rc = ste_to_rc(ste)
        self.s = s0.copy()
        xi = np.linspace(0.0, 1.0, self.N + 1)[:, None]
        self.h = 1.0 / self.N
        self.xi_in = xi[1:-1]                                   # [N-1, 1] interior nodes (same for both phases)
        # initial profiles: quasi-steady for the wall temperature q0 (interface at rest is not assumed)
        self.u = q0 * (1.0 - self.xi_in) * np.ones((1, self.B))
        self.w = T_INF * self.xi_in * np.ones((1, self.B))
        self.q_last = np.full(self.B, float(q0))
        self.sd = self._interface_speed(self.u, self.w, self.s, self.k2)
        self.n_clipped = 0
        self.max_sd = 0.0

    # ---------------------------------------------------------------- interface speed from the gradients
    def _interface_speed(self, u, w, s, k2):
        h = self.h
        ux = (u[-2] - 4.0 * u[-1]) / (2.0 * h) * 1.0         # u_N = 0 : (3u_N - 4u_{N-1} + u_{N-2})/(2h)
        wx = (4.0 * w[0] - w[1]) / (2.0 * h)                  # w_0 = 0 : (-3w_0 + 4w_1 - w_2)/(2h)
        return (-self.k1 * ux / s + k2 * wx / (L - s)) / RL

    # ---------------------------------------------------------------- one backward-Euler substep
    def _substep(self, q, dt):
        h, n, B = self.h, self.N - 1, self.B
        s, sd, k2, rc = self.s, self.sd, self.k2, self.rc
        xi = self.xi_in
        Ls = L - s
        # liquid: u_t = A1 u_xixi + (xi*sd/s) u_xi      solid: w_t = A2 w_etaeta + (sd (1-eta)/(L-s)) w_eta
        A = np.concatenate([(self.k1 / rc) / s ** 2, (k2 / rc) / Ls ** 2])[None, :] / h ** 2        # [1, 2B]
        cc = np.concatenate([xi * (sd / s)[None, :], (1.0 - xi) * (sd / Ls)[None, :]], axis=1) / (2 * h)
        lo = -dt * (A - cc)
        up = -dt * (A + cc)
        di = 1.0 + 2.0 * dt * A * np.ones((n, 1))
        rhs = np.concatenate([self.u, self.w], axis=1)
        rhs[0, :B] -= lo[0, :B] * q                           # liquid wall value u_0 = q
        rhs[-1, B:] -= up[-1, B:] * T_INF                     # solid far value  w_N = T_INF
        x = thomas(lo, di, up, rhs)
        u_new, w_new = x[:, :B], x[:, B:]
        sd_new = self._interface_speed(u_new, w_new, s, k2)
        s_new = s + dt * sd_new
        if self.clip:
            c = (s_new < S_LO) | (s_new > S_HI)
            self.n_clipped += int(c.sum())
            s_new = np.clip(s_new, S_LO, S_HI)
        self.u, self.w, self.s, self.sd = u_new, w_new, s_new, sd_new
        self.max_sd = max(self.max_sd, float(np.abs(sd_new).max()))

    def advance(self, q, dt=DT):
        """Hold the wall temperature q (array [batch]) for a time dt and return the interface position."""
        q = np.broadcast_to(np.asarray(q, dtype=float), (self.B,))
        hs = dt / self.m
        for _ in range(self.m):
            self._substep(q, hs)
        self.q_last = q.copy()
        return self.s.copy()

    def profiles(self):
        """Full temperature fields (liquid [N+1,B] on xi, solid [N+1,B] on eta)."""
        z = np.zeros((1, self.B))
        return (np.vstack([self.q_last[None, :], self.u, z]), np.vstack([z, self.w, T_INF * np.ones((1, self.B))]))


# ---------------------------------------------------------------------------------------------- reference ODE
def qss_exact(s0, q, k2, t_end, n_out, rtol=1e-10):
    """Continuous-time QSS ODE (no velocity limiter, no explicit Euler) at n_out equally spaced times, vectorised
    through scipy's LSODA over the batch (episodes are decoupled)."""
    from scipy.integrate import solve_ivp
    s0 = np.atleast_1d(np.asarray(s0, float))
    q = np.broadcast_to(np.asarray(q, float), s0.shape)
    k2 = np.broadcast_to(np.asarray(k2, float), s0.shape)

    def f(t, s):
        return (K1 * q / s - k2 * abs(T_INF) / (L - s)) / RL

    ts = np.linspace(0.0, t_end, n_out + 1)
    sol = solve_ivp(f, (0.0, t_end), s0, t_eval=ts, rtol=rtol, atol=1e-12, method="LSODA")
    return sol.y            # [batch, n_out+1]
