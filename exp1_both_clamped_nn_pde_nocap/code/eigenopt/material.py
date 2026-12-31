from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import Config
from .quadrature import Quadrature


@dataclass
class MaterialState:
    """Material state at the quadrature points.

    phi          : level-set / signed-distance values, shape (Nq,)
    chi          : inside-phase indicator H_eps(phi), shape (Nq,)
    E            : Young's modulus, shape (Nq,)
    rho_m        : mass density, shape (Nq,)
    area         : integral of chi, scalar tensor
    area_fraction: area / |Omega| for the inside phase
    R            : radius used for the initial circle (diagnostic)
    """

    phi: torch.Tensor
    chi: torch.Tensor
    E: torch.Tensor
    rho_m: torch.Tensor
    area: torch.Tensor
    area_fraction: float
    R: float


def sigmoid_heaviside(z: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sigmoid(z / eps)


def _smoothed_area(cfg: Config, quad: Quadrature, R: float) -> float:
    phi = R - torch.sqrt((quad.X - cfg.cx) ** 2 + (quad.Y - cfg.cy) ** 2)
    chi = sigmoid_heaviside(phi, cfg.eps)
    return float(torch.sum(quad.W * chi))


def radius_for_area_fraction(cfg: Config, quad: Quadrature) -> float:
    """Bisection on the circle radius to match the smoothed area fraction.

    A centered circle is used for the initial design.  The target area is
    measured with the same sigmoid Heaviside and quadrature rule that enter
    the mechanics, so the returned radius makes the *discrete* inside-phase
    area fraction equal to cfg.area_fraction (up to bisection tolerance).
    """
    target = cfg.area_fraction * cfg.Lx * cfg.Ly

    # Largest centered circle that stays inside the rectangle.
    r_max = min(cfg.cx, cfg.cy, cfg.Lx - cfg.cx, cfg.Ly - cfg.cy)
    if _smoothed_area(cfg, quad, r_max) < target:
        raise ValueError(
            f"target area {target:.6f} is not reachable by a centered circle "
            f"with r_max={r_max:.6f}"
        )

    lo, hi = 0.0, float(r_max)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _smoothed_area(cfg, quad, mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_material(
    cfg: Config,
    quad: Quadrature,
    phi: torch.Tensor,
    R: float = float("nan"),
) -> MaterialState:
    chi = sigmoid_heaviside(phi, cfg.eps)
    E = (1.0 - chi) * cfg.E_outside() + chi * cfg.E_inside()
    rho_m = (1.0 - chi) * cfg.rho_out + chi * cfg.rho_in
    area = torch.sum(quad.W * chi)
    frac = float(area) / (cfg.Lx * cfg.Ly)
    return MaterialState(
        phi=phi,
        chi=chi,
        E=E,
        rho_m=rho_m,
        area=area,
        area_fraction=frac,
        R=R,
    )


def initialize_material(cfg: Config, quad: Quadrature) -> MaterialState:
    if cfg.R is None:
        R = radius_for_area_fraction(cfg, quad)
    else:
        R = float(cfg.R)

    phi = R - torch.sqrt((quad.X - cfg.cx) ** 2 + (quad.Y - cfg.cy) ** 2)
    return make_material(cfg, quad, phi, R=R)
