"""Finite-difference solver for the 2D damped wave equation.

    u_tt + 2*gamma*u_t = c^2 * (u_xx + u_yy)

u(x, y, t) is the vertical displacement of a membrane clamped at its rim
(u = 0 on the boundary). The domain is a square grid; a circular drum is
made by masking out every point outside the rim.

Discretisation (second-order in space and time):

    (u[n+1] - 2u[n] + u[n-1]) / dt^2  +  2*gamma * (u[n+1] - u[n-1]) / (2 dt)
        = c^2 * L(u[n])

where L is the 5-point Laplacian. Solving for u[n+1]:

    u[n+1] = (2u[n] - (1 - gamma*dt) u[n-1] + (c dt)^2 L(u[n])) / (1 + gamma*dt)

The scheme is stable when the Courant number c*dt/dx <= 1/sqrt(2).
"""

import numpy as np

MAX_COURANT = 1.0 / np.sqrt(2.0)


class WaveSolver:
    def __init__(self, n=121, length=1.0, c=1.0, gamma=0.3, shape="circle", courant=0.5):
        if not 0 < courant <= MAX_COURANT:
            raise ValueError(f"courant must be in (0, {MAX_COURANT:.4f}] for stability")
        if shape not in ("circle", "square"):
            raise ValueError("shape must be 'circle' or 'square'")

        self.n, self.length, self.c, self.gamma, self.shape = n, length, c, gamma, shape
        self.dx = length / (n - 1)
        self.dt = courant * self.dx / c

        axis = np.linspace(-length / 2, length / 2, n)
        self.X, self.Y = np.meshgrid(axis, axis)

        # Interior points that are free to move; everything else is held at 0.
        if shape == "circle":
            r = length / 2
            self.mask = self.X**2 + self.Y**2 < (r - 0.5 * self.dx) ** 2
        else:
            self.mask = np.zeros((n, n), dtype=bool)
            self.mask[1:-1, 1:-1] = True

        self.u = np.zeros((n, n))
        self.u_prev = np.zeros((n, n))
        self.t = 0.0

    # ------------------------------------------------------------------ setup
    def set_initial(self, u0, v0=None):
        """Set displacement u0 and velocity v0 at t = 0.

        The fictitious level u[-1] comes from a Taylor expansion so the first
        step is also second-order accurate:
            u[-1] = u0 - dt*v0 + dt^2/2 * (c^2 L(u0) - 2*gamma*v0)
        """
        v0 = np.zeros_like(u0) if v0 is None else v0
        u0 = np.where(self.mask, u0, 0.0)
        v0 = np.where(self.mask, v0, 0.0)
        acc = self.c**2 * self.laplacian(u0) - 2 * self.gamma * v0
        self.u = u0
        self.u_prev = np.where(self.mask, u0 - self.dt * v0 + 0.5 * self.dt**2 * acc, 0.0)
        self.t = 0.0

    def strike(self, x0=0.15, y0=0.1, amplitude=1.0, width=0.05):
        """Hit the drum: a Gaussian bump at (x0, y0), released from rest."""
        bump = amplitude * np.exp(-((self.X - x0) ** 2 + (self.Y - y0) ** 2) / (2 * width**2))
        self.set_initial(bump)

    # ------------------------------------------------------------------- core
    def laplacian(self, u):
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]
        ) / self.dx**2
        return lap

    def step(self, steps=1):
        a = self.gamma * self.dt
        k = (self.c * self.dt) ** 2
        for _ in range(steps):
            u_next = (2 * self.u - (1 - a) * self.u_prev + k * self.laplacian(self.u)) / (1 + a)
            u_next[~self.mask] = 0.0
            self.u_prev, self.u = self.u, u_next
            self.t += self.dt
        return self.u

    def energy(self):
        """Total energy: kinetic 1/2 u_t^2 plus potential 1/2 c^2 |grad u|^2."""
        v = (self.u - self.u_prev) / self.dt
        um = 0.5 * (self.u + self.u_prev)
        gx = np.diff(um, axis=1) / self.dx
        gy = np.diff(um, axis=0) / self.dx
        area = self.dx**2
        return 0.5 * area * (np.sum(v**2) + self.c**2 * (np.sum(gx**2) + np.sum(gy**2)))
