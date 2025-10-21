from __future__ import annotations
import numpy as np
from dataclasses import dataclass

@dataclass
class QuinticCoeffs:
    a0: float; a1: float; a2: float; a3: float; a4: float; a5: float

def solve_quintic_d(d0, v0, a0, dT, vT, aT, T):
    T2 = T*T; T3=T2*T; T4=T3*T; T5=T4*T
    A = np.array([[T3, T4, T5],
                  [3*T2, 4*T3, 5*T4],
                  [6*T, 12*T2, 20*T3]], dtype=float)
    b = np.array([dT - (d0 + v0*T + 0.5*a0*T2),
                  vT - (v0 + a0*T),
                  aT - a0], dtype=float)
    x = np.linalg.solve(A, b)
    a0_=d0; a1_=v0; a2_=0.5*a0; a3_,a4_,a5_=x
    return QuinticCoeffs(a0_, a1_, a2_, a3_, a4_, a5_)

@dataclass
class QuarticCoeffs:
    b0: float; b1: float; b2: float; b3: float; b4: float


def solve_quartic_s(s0, v0, a0, vT, aT, T):
    """
    s(t) = b0 + b1 t + b2 t^2 + b3 t^3 + b4 t^4
    Constraints:
      t=0:  s(0)=s0, s'(0)=v0, s''(0)=a0  -> b0=s0, b1=v0, b2=0.5*a0
      t=T:  s'(T)=vT, s''(T)=aT          -> solve for b3, b4 (2 unknowns)
    Returns: QuarticCoeffs(b0,b1,b2,b3,b4)
    """
    T = float(T)
    T2 = T*T
    T3 = T2*T

    b0_ = float(s0)
    b1_ = float(v0)
    b2_ = 0.5*float(a0)

    # v(T) = b1 + 2 b2 T + 3 b3 T^2 + 4 b4 T^3 = vT
    # a(T) = 2 b2 + 6 b3 T + 12 b4 T^2 = aT
    A = np.array([[3.0*T2, 4.0*T3],
                  [6.0*T,  12.0*T2]], dtype=float)
    rhs = np.array([float(vT) - (b1_ + 2.0*b2_*T),
                    float(aT) - (2.0*b2_)], dtype=float)
    try:
        b3_, b4_ = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        eps = 1e-9
        sol = np.linalg.lstsq(A + eps*np.eye(2), rhs, rcond=None)[0]
        b3_, b4_ = float(sol[0]), float(sol[1])
    return QuarticCoeffs(b0_, b1_, b2_, float(b3_), float(b4_))

def eval_quintic(c: QuinticCoeffs, t):
    t = np.asarray(t, dtype=float)
    d = c.a0 + c.a1*t + c.a2*t**2 + c.a3*t**3 + c.a4*t**4 + c.a5*t**5
    v = c.a1 + 2*c.a2*t + 3*c.a3*t**2 + 4*c.a4*t**3 + 5*c.a5*t**4
    a = 2*c.a2 + 6*c.a3*t + 12*c.a4*t**2 + 20*c.a5*t**3
    j = 6*c.a3 + 24*c.a4*t + 60*c.a5*t**2
    return d, v, a, j

def eval_quartic(c: QuarticCoeffs, t):
    t = np.asarray(t, dtype=float)
    s = c.b0 + c.b1*t + c.b2*t**2 + c.b3*t**3 + c.b4*t**4
    v = c.b1 + 2*c.b2*t + 3*c.b3*t**2 + 4*c.b4*t**3
    a = 2*c.b2 + 6*c.b3*t + 12*c.b4*t**2
    j = 6*c.b3 + 24*c.b4*t
    return s, v, a, j

def sample_lattice(s0, v0, a0, d0, T=3.0, Ns=8, Nd=7, d_max=3.5, d_center=None):
    ts = np.linspace(0.0, T, 61)
    vT_grid = np.linspace(max(0.0, v0-2.0), v0+2.0, Ns)
    center = d0 if d_center is None else d_center
    dT_grid = np.linspace(-d_max, d_max, Nd) + center
    samples = []
    for vT in vT_grid:
        s_coef = solve_quartic_s(s0, v0, a0, vT=vT, aT=0.0, T=T)
        s, sv, sa, sj = eval_quartic(s_coef, ts)
        for dT in dT_grid:
            d_coef = solve_quintic_d(d0, v0=0.0, a0=0.0, dT=dT, vT=0.0, aT=0.0, T=T)
            d, dv, da, dj = eval_quintic(d_coef, ts)
            samples.append(dict(t=ts, s=s, v=sv, a=sa, j=sj, d=d, dv=dv, da=da, dj=dj))
    return samples