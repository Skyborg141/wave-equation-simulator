"""Checks the numerical solver against results derived by hand."""

import numpy as np
import pytest

from solver import WaveSolver


def square_mode(solver, m=1, n=1):
    L = solver.length
    return np.sin(m * np.pi * (solver.X + L / 2) / L) * np.sin(n * np.pi * (solver.Y + L / 2) / L)


@pytest.mark.parametrize("gamma", [0.0, 0.5])
def test_square_mode_matches_exact_solution(gamma):
    """The (1,1) mode of a square drum, released from rest, should follow
    u(t) = e^(-gamma t) * (cos(wd t) + gamma/wd * sin(wd t)) * mode(x, y),
    with w = c*pi*sqrt(2)/L and wd = sqrt(w^2 - gamma^2)."""
    s = WaveSolver(n=101, c=1.0, gamma=gamma, shape="square", courant=0.5)
    s.set_initial(square_mode(s))
    w = s.c * np.pi * np.sqrt(2) / s.length
    wd = np.sqrt(w**2 - gamma**2)

    mid = s.n // 2
    worst = 0.0
    for _ in range(800):  # about 2.8 periods
        s.step()
        exact = np.exp(-gamma * s.t) * (np.cos(wd * s.t) + gamma / wd * np.sin(wd * s.t))
        worst = max(worst, abs(s.u[mid, mid] - exact))
    assert worst < 5e-3


def test_energy_conserved_without_damping():
    s = WaveSolver(n=81, gamma=0.0, shape="circle")
    s.strike()
    s.step()
    e0 = s.energy()
    s.step(1000)
    assert abs(s.energy() - e0) / e0 < 0.02


def test_energy_decays_at_rate_two_gamma():
    """With damping, energy falls off roughly as e^(-2 gamma t)."""
    gamma = 0.4
    s = WaveSolver(n=81, gamma=gamma, shape="circle")
    s.strike()
    s.step()
    e0, t0 = s.energy(), s.t
    s.step(1500)
    rate = -np.log(s.energy() / e0) / (s.t - t0)
    assert rate == pytest.approx(2 * gamma, rel=0.1)


def test_rim_stays_clamped():
    s = WaveSolver(n=61, shape="circle")
    s.strike(x0=0.3, y0=0.0)
    s.step(300)
    assert np.all(s.u[~s.mask] == 0.0)


def test_unstable_courant_rejected():
    with pytest.raises(ValueError):
        WaveSolver(courant=0.8)
