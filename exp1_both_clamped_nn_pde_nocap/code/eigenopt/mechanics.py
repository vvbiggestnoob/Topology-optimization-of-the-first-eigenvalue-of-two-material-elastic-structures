from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import Config
from .networks import DisplacementNets
from .quadrature import Quadrature


@dataclass
class MechanicForms:
    """Point-wise strain/stress fields and the integrated forms.

    a      = a_chi(u, u) = sum_q W_q sigma(u):epsilon(u)
    m_self = m(u, u)     = sum_q W_q |u|^2
    """

    ux: torch.Tensor
    uy: torch.Tensor
    exx: torch.Tensor
    eyy: torch.Tensor
    gxy: torch.Tensor
    sxx: torch.Tensor
    syy: torch.Tensor
    sxy: torch.Tensor
    a: torch.Tensor
    m_self: torch.Tensor


def compute_strains(
    ux: torch.Tensor,
    uy: torch.Tensor,
    xy: torch.Tensor,
    create_graph: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ones = torch.ones_like(ux)
    gux = torch.autograd.grad(
        ux, xy, grad_outputs=ones, create_graph=create_graph, retain_graph=True
    )[0]
    guy = torch.autograd.grad(
        uy, xy, grad_outputs=ones, create_graph=create_graph, retain_graph=True
    )[0]

    exx = gux[:, 0]          # d ux / dx
    exy = gux[:, 1]          # d ux / dy
    eyx = guy[:, 0]          # d uy / dx
    eyy = guy[:, 1]          # d uy / dy
    gxy = exy + eyx          # engineering shear strain

    return exx, eyy, gxy


def compute_stress(
    E: torch.Tensor,
    exx: torch.Tensor,
    eyy: torch.Tensor,
    gxy: torch.Tensor,
    nu: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c = E / (1.0 - nu * nu)
    sxx = c * (exx + nu * eyy)
    syy = c * (nu * exx + eyy)
    sxy = E / (2.0 * (1.0 + nu)) * gxy
    return sxx, syy, sxy


def energy_and_mass(
    nets: DisplacementNets,
    quad: Quadrature,
    E: torch.Tensor,
    cfg: Config,
    create_graph: bool = True,
    rho_m: torch.Tensor | None = None,
) -> MechanicForms:
    ux, uy, xy = nets(quad.X, quad.Y)
    exx, eyy, gxy = compute_strains(ux, uy, xy, create_graph=create_graph)
    sxx, syy, sxy = compute_stress(E, exx, eyy, gxy, cfg.nu)

    energy_density = sxx * exx + syy * eyy + sxy * gxy
    a = torch.sum(quad.W * energy_density)
    if rho_m is None:
        rho_m = torch.ones_like(quad.W)
    m_self = torch.sum(
        quad.W * rho_m * (ux * ux + uy * uy)
    )

    return MechanicForms(
        ux=ux,
        uy=uy,
        exx=exx,
        eyy=eyy,
        gxy=gxy,
        sxx=sxx,
        syy=syy,
        sxy=sxy,
        a=a,
        m_self=m_self,
    )


def mass_cross(
    ux: torch.Tensor,
    uy: torch.Tensor,
    ux_prev: torch.Tensor,
    uy_prev: torch.Tensor,
    W: torch.Tensor,
    rho_m: torch.Tensor | None = None,
) -> torch.Tensor:
    if rho_m is None:
        rho_m = torch.ones_like(W)
    return torch.sum(
        W * rho_m * (ux * ux_prev + uy * uy_prev)
    )


def strain_energy_unit_E(
    nets: DisplacementNets,
    quad: Quadrature,
    cfg: Config,
) -> torch.Tensor:
    """S(u) = sigma_{E=1}(u):epsilon(u), used later by the HJ module."""
    ux, uy, xy = nets(quad.X, quad.Y)
    exx, eyy, gxy = compute_strains(ux, uy, xy, create_graph=False)
    sxx, syy, sxy = compute_stress(
        torch.ones_like(exx), exx, eyy, gxy, cfg.nu
    )
    return sxx * exx + syy * eyy + sxy * gxy


def curvature_ratio(
    nets: DisplacementNets,
    quad: Quadrature,
    cfg: Config,
    create_graph: bool = True,
) -> torch.Tensor:
    """Dimensionless curvature ratio for the inner regularizer.

    R = Lx^2 * sum(W |Delta u|^2) / sum(W |grad u|^2).

    A smooth physical mode has a moderate R; a high-frequency mode that
    exploits quadrature under-integration has a huge R.

    create_graph=False is used for detection only (no weight gradient).
    """
    ux, uy, xy = nets(quad.X, quad.Y)
    gux = torch.autograd.grad(
        ux.sum(), xy, create_graph=True, retain_graph=True
    )[0]
    guy = torch.autograd.grad(
        uy.sum(), xy, create_graph=True, retain_graph=True
    )[0]
    ux_xx = torch.autograd.grad(
        gux[:, 0].sum(),
        xy,
        create_graph=create_graph,
        retain_graph=True,
    )[0][:, 0]
    ux_yy = torch.autograd.grad(
        gux[:, 1].sum(),
        xy,
        create_graph=create_graph,
        retain_graph=True,
    )[0][:, 1]
    uy_xx = torch.autograd.grad(
        guy[:, 0].sum(),
        xy,
        create_graph=create_graph,
        retain_graph=True,
    )[0][:, 0]
    uy_yy = torch.autograd.grad(
        guy[:, 1].sum(),
        xy,
        create_graph=create_graph,
        retain_graph=True,
    )[0][:, 1]
    lap2 = (ux_xx + ux_yy) ** 2 + (uy_xx + uy_yy) ** 2
    grad2 = (
        gux[:, 0] ** 2
        + gux[:, 1] ** 2
        + guy[:, 0] ** 2
        + guy[:, 1] ** 2
    )
    num = torch.sum(quad.W * lap2)
    den = torch.sum(quad.W * grad2) + 1e-12
    return cfg.Lx * cfg.Lx * num / den
