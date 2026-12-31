from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import Config


@dataclass
class Quadrature:
    """Tensor-product Gauss-Legendre rule on the physical rectangle.

    All point-wise fields use the flattened arrays X, Y, W of shape (Nq,).
    X2d/Y2d are kept for plotting and have shape (Nx, Ny).
    """

    X: torch.Tensor
    Y: torch.Tensor
    W: torch.Tensor
    X2d: torch.Tensor
    Y2d: torch.Tensor
    Nx: int
    Ny: int
    Nq: int
    x1d: torch.Tensor
    y1d: torch.Tensor
    wx1d: torch.Tensor
    wy1d: torch.Tensor


def make_quadrature(cfg: Config) -> Quadrature:
    dtype = cfg.torch_dtype()
    device = cfg.torch_device()

    xi_np, wi_np = np.polynomial.legendre.leggauss(cfg.Nx)
    eta_np, wj_np = np.polynomial.legendre.leggauss(cfg.Ny)

    xi = torch.tensor(xi_np, dtype=dtype, device=device)
    wi = torch.tensor(wi_np, dtype=dtype, device=device)
    eta = torch.tensor(eta_np, dtype=dtype, device=device)
    wj = torch.tensor(wj_np, dtype=dtype, device=device)

    # map [-1, 1] to [0, L]; dx = L/2 dxi
    x = 0.5 * cfg.Lx * (xi + 1.0)
    y = 0.5 * cfg.Ly * (eta + 1.0)
    wx = 0.5 * cfg.Lx * wi
    wy = 0.5 * cfg.Ly * wj

    X2d, Y2d = torch.meshgrid(x, y, indexing="ij")
    W2d = torch.outer(wx, wy)

    return Quadrature(
        X=X2d.reshape(-1),
        Y=Y2d.reshape(-1),
        W=W2d.reshape(-1),
        X2d=X2d,
        Y2d=Y2d,
        Nx=cfg.Nx,
        Ny=cfg.Ny,
        Nq=cfg.Nx * cfg.Ny,
        x1d=x,
        y1d=y,
        wx1d=wx,
        wy1d=wy,
    )
