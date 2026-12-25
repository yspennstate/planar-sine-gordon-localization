"""Figures for "Localization of the planar sine-Gordon field below the free fermion point".

Every curve is an evaluation of a formula stated in the paper; the assertions compare
closed forms with numerical quadrature. Needs numpy, scipy and matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.special import j0, k0, k1

HERE = Path(__file__).resolve().parent
PI = np.pi
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42})


def F(u):
    """Fourier multiplier of the free fermion covariance."""
    return 1 / u**2 - 4 * np.arcsinh(u / 2) / (u**3 * np.sqrt(4 + u**2))


def kernel(r):
    """k = -S off the origin at beta = 4 pi, mass mu = 1."""
    return (k0(r)**2 + k1(r)**2) / (2 * PI**2)


def moment(n):
    return 2 * PI * quad(lambda r: r**(n + 1) * kernel(r), 0, np.inf, limit=200)[0]


def lost_area(t):
    """Area of the unit disk minus its overlap with a shift of length t."""
    if t >= 2:
        return PI
    return PI - (2 * np.arccos(t / 2) - 0.5 * t * np.sqrt(4 - t * t))


def disk_variance(R):
    inner = quad(lambda r: R**2 * lost_area(r / R) * kernel(r) * r, 0, 2 * R, limit=400)[0]
    outer = quad(lambda r: R**2 * PI * kernel(r) * r, 2 * R, np.inf, limit=200)[0]
    return 2 * PI * (inner + outer)


def check():
    assert abs(F(1e-2) - 1 / 6) < 1e-4
    M1, M2, M3 = moment(1), moment(2), moment(3)
    assert abs(M1 - PI / 8) < 1e-8
    assert abs(M2 - 1 / PI) < 1e-8          # second moment of S is -4/c with c = 4 pi
    assert abs(M3 - 9 * PI / 64) < 1e-8
    # Fourier transform of S, off origin part, against (|p|^2 - |p|^4 K^(p)/c)/c
    for u in (0.5, 2.0, 6.0):
        lhs = -2 * PI * sum(quad(lambda r: (j0(u * r) - 1) * kernel(r) * r, a, b, limit=600)[0]
                            for a, b in ((0, 1), (1, 40)))
        lhs += 2 * PI * quad(lambda r: kernel(r) * r, 40, np.inf)[0]
        rhs = u**2 * (1 - u**2 * F(u)) / (4 * PI)
        assert abs(lhs - rhs) < 1e-6, (u, lhs, rhs)
    return M1, M3


def figure_exponent_and_multiplier():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.35))
    g = np.linspace(0, 2, 400)
    a.plot(g, (4 - g) / (8 - 3 * g), color="black")
    a.axhline(0.5, color="0.5", linestyle="--", linewidth=0.8)
    a.set_xlabel(r"$\gamma=\beta/2\pi$")
    a.set_ylabel(r"$\alpha_*(\gamma)$")
    a.set_xlim(0, 2)
    a.set_ylim(0.45, 1.02)
    u = np.linspace(0.05, 10, 500)
    b.plot(u, F(u), color="black", label=r"$F(u)$")
    v = np.linspace(2.2, 10, 200)
    b.plot(v, v**-2, color="0.5", linestyle="--", linewidth=0.8, label=r"$u^{-2}$")
    b.plot([0], [1 / 6], marker="o", color="black", markersize=3, clip_on=False)
    b.set_xlabel(r"$u$")
    b.set_xlim(0, 10)
    b.set_ylim(0, 0.2)
    b.legend(frameon=False)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(HERE / "fig_exponent.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def figure_curvature(M1, M3):
    R = np.linspace(0.6, 8, 90)
    V = np.array([disk_variance(x) for x in R])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.35))
    a.plot(R, V / R, color="black", label=r"$\mathrm{Var}\,Q(RA)/R$")
    a.axhline(2 * M1, color="0.5", linestyle="--", linewidth=0.8, label=r"$2M_1$")
    a.plot(R, 2 * M1 - M3 / (12 * R**2), color="black", linestyle=":", linewidth=1.2, label=r"$2M_1-M_3/(12R^2)$")
    a.set_xlabel(r"$R$")
    a.set_ylim(0.68, 0.80)
    a.legend(frameon=False, loc="lower right")
    b.plot(R[R >= 1], (R * (2 * M1 * R - V))[R >= 1], color="black", label=r"$R\,(2M_1R-\mathrm{Var})$")
    b.axhline(M3 / 12, color="0.5", linestyle="--", linewidth=0.8, label=r"$M_3/12$")
    b.set_xlabel(r"$R$")
    b.set_ylim(0.025, 0.045)
    b.legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(HERE / "fig_curvature.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return R, R * (2 * M1 * R - V)


if __name__ == "__main__":
    M1, M3 = check()
    figure_exponent_and_multiplier()
    R, q = figure_curvature(M1, M3)
    print("M1", M1, "M3/12", M3 / 12)
    for target in (1, 2, 4, 8):
        i = int(np.argmin(abs(R - target)))
        print("R=%.2f  R(2 M1 R - Var)=%.6f" % (R[i], q[i]))
