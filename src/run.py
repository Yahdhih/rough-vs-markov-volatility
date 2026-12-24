"""Bergomi-type models dS/S = sqrt(V) dB, V = xi0 exp(X - Var X / 2), X_t = int K(t-s) dW_s. Only the kernel K changes between models:
rough: eta sqrt(2H) u^(H-1/2) | path-dependent: eta (u+1/52)^(H-1/2) | one-factor: eta exp(-k u) | two-factor: eta (th exp(-k u) + (1-th) exp(-0.5 u)).
X on the whole grid is a matrix product L @ Z. Prices use the conditional (mixing) estimator: S given W is lognormal."""
import sys, time, math, numpy as np, mlx.core as mx
from util import *
from scipy.optimize import least_squares, brentq
from scipy.special import ndtr
XI = .04; MAT = np.array([1 / 52, 1 / 26, 1 / 12, .25, .5, 1., 2.]); MON = np.array([-2., -1.5, -1., -.6, -.3, 0., .3, .6, 1.])      # log-moneyness in units of sqrt(xi T)
KM = MON[None] * np.sqrt(XI * MAT)[:, None]
def grid(n0=16, n1=20):
    t = [np.linspace(0, MAT[0], n0 + 1)]
    for a, b in zip(MAT[:-1], MAT[1:]): t.append(np.linspace(a, b, n1 + 1)[1:])
    return np.concatenate(t)
GL_x, GL_w = np.polynomial.legendre.leggauss(8)
KER = dict(rough=lambda u, p: p[0] * np.sqrt(2 * p[2]) * u ** (p[2] - .5), path=lambda u, p: p[0] * (u + 1 / 52) ** (p[2] - .5),
           one=lambda u, p: p[0] * np.exp(-p[2] * u), two=lambda u, p: p[0] * (p[2] * np.exp(-p[3] * u) + (1 - p[2]) * np.exp(-.5 * u)))
def matrix(name, p, t):
    """Row i: X at t[i] (left end of step i). Entry j: signed rms of the kernel on cell j, so Var X is exact; singular cell done in closed form."""
    n = len(t) - 1; L = np.zeros((n, n)); a, b = t[:-1], t[1:]
    for i in range(1, n):
        lo, hi = t[i] - b[:i], t[i] - a[:i]; lo = np.maximum(lo, 0); m, h = (lo + hi) / 2, (hi - lo) / 2
        if name == "rough": I = p[0]**2 * (hi ** (2 * p[2]) - lo ** (2 * p[2]))
        else: I = (KER[name](m[:, None] + h[:, None] * GL_x, p) ** 2 * GL_w).sum(1) * h
        L[i, :i] = np.sqrt(np.maximum(I, 0) / (hi - lo))
    return L * np.sqrt(np.diff(t))[None]
class Engine:
    def __init__(s, M=2**15, n0=16, n1=20, seed=0):
        s.t = grid(n0, n1); s.n = len(s.t) - 1; Z = mx.random.normal((s.n, M // 2), key=mx.random.key(seed)); s.Z = mx.concatenate([Z, -Z], 1); s.dt = mx.array(np.diff(s.t).astype(np.float32))[:, None]
        s.idx = mx.array(np.searchsorted(s.t, MAT + 1e-9) - 2 + 0); s.k = mx.array(KM.astype(np.float32)); mx.eval(s.Z, s.dt)
    def prices(s, name, p):
        L = matrix(name, p, s.t); var = (L**2).sum(1); X = mx.array(L.astype(np.float32)) @ s.Z; V = XI * mx.exp(X - mx.array((var / 2).astype(np.float32))[:, None])
        rho = float(p[1]); A = mx.cumsum(V * s.dt, 0)[s.idx]; I = mx.cumsum(mx.sqrt(V * s.dt) * s.Z, 0)[s.idx]           # integrated variance and stochastic integral at the maturities
        x = rho * I - .5 * rho**2 * A; w = mx.maximum((1 - rho**2) * A, 1e-12); sw = mx.sqrt(w); F = mx.exp(x); F = F / mx.mean(F, 1, keepdims=True)
        d1 = (mx.log(F)[:, None] - s.k[:, :, None] + .5 * w[:, None]) / sw[:, None]; N = lambda y: .5 * (1 + mx.erf(y / 2**.5))
        C = mx.mean(F[:, None] * N(d1) - mx.exp(s.k)[:, :, None] * N(d1 - sw[:, None]), -1); mx.eval(C); return np.array(C, np.float64)
    def smile(s, name, p): return ivol(s.prices(name, p))
def bsc(v, k, T): s = v * np.sqrt(T); d = -k / s + s / 2; return ndtr(d) - np.exp(k) * ndtr(d - s)
def ivol(C):
    T = MAT[:, None]; lo, hi = np.full(C.shape, 1e-3), np.full(C.shape, 3.)
    for _ in range(50): m = (lo + hi) / 2; up = bsc(m, KM, T) < C; lo, hi = np.where(up, m, lo), np.where(up, hi, m)
    return (lo + hi) / 2
START = dict(rough=[[1.5, -.7, .15], [2.5, -.9, .05]], path=[[1., -.7, .1], [.6, -.8, -.3]], one=[[2., -.7, 3.], [1.5, -.7, 1.]], two=[[2.5, -.7, .7, 15.], [3., -.8, .5, 6.]])
BND = dict(rough=([.05, -.999, .01], [6, 0, .5]), path=([.02, -.999, -1.5], [6, 0, .5]), one=([.05, -.999, .01], [8, 0, 60]), two=([.05, -.999, 0, 1.], [10, 0, 1, 80]))
def calibrate(E, name, target):
    best = None; n = 0
    for x0 in START[name]:
        r = least_squares(lambda p: ((E.smile(name, p) - target) * 100).ravel(), x0, bounds=BND[name], x_scale=np.abs(x0), diff_step=2e-3, max_nfev=25); n += r.nfev * (len(x0) + 1)
        if best is None or r.cost < best.cost: best = r
    return best.x, float(np.sqrt(2 * best.cost / target.size)), n
TRUE = dict(rough=[1.9, -.9, .1], path=[.75, -.85, -.1], one=[2., -.75, 2.5], two=[3.2, -.8, .72, 14.])
