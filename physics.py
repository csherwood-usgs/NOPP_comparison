# physics.py
import numpy as np

G = 9.81
RHO_W = 1025.0  # kg/m^3

def wave_energy_density(Hs, rho=RHO_W, g=G):
    """
    Wave energy per unit horizontal area, deep-water bulk (random waves):
      E = (rho*g/8) * Hs^2

    Returns: J/m^2
    """
    Hs = np.asarray(Hs)
    return rho * g * (Hs**2) / 8.0


def solve_dispersion_relation(omega, h, g=G, niter=5):
    """
    Solve: omega^2 = g k tanh(k h) for k (rad/m) using Newton iterations.
    omega and h can be arrays broadcastable to same shape.
    """
    omega = np.asarray(omega)
    h = np.asarray(h)

    # Initial guess: deep-water k0 = omega^2 / g, with a shallow-water fallback
    k = (omega**2) / g
    kh = k * h
    shallow = kh < 1e-2
    if np.any(shallow):
        # shallow: omega ~ sqrt(g h) k  => k ~ omega/sqrt(g h)
        k = np.where(shallow, omega / np.sqrt(g * np.maximum(h, 1e-6)), k)

    for _ in range(niter):
        kh = k * h
        t = np.tanh(kh)
        f = g * k * t - omega**2
        # df/dk = g*t + g*k*(1-t^2)*h
        df = g * t + g * k * (1.0 - t**2) * h
        k = k - f / df

    return k


def phase_and_group_speed(Tp, h, g=G):
    """
    Compute phase speed cp and group speed cg (m/s) from Tp (s) and depth h (m).
    Uses linear dispersion.

    Tp: peak period (s)
    h: depth (m)
    """
    Tp = np.asarray(Tp)
    h = np.asarray(h)

    omega = 2.0 * np.pi / Tp
    k = solve_dispersion_relation(omega, h, g=g)

    cp = omega / k
    kh = k * h
    # cg = 0.5*cp*(1 + 2kh/sinh(2kh))
    # handle kh ~ 0 safely
    denom = np.sinh(2.0 * kh)
    fac = np.where(np.abs(denom) > 0, (2.0 * kh) / denom, 1.0)
    cg = 0.5 * cp * (1.0 + fac)

    return cp, cg


def energy_flux_magnitude(Hs, Tp, h, rho=RHO_W, g=G):
    """
    Bulk wave energy flux magnitude:
      F = E * cg
    Units: (J/m^2)*(m/s) = W/m
    """
    E = wave_energy_density(Hs, rho=rho, g=g)
    _, cg = phase_and_group_speed(Tp, h, g=g)
    return E * cg