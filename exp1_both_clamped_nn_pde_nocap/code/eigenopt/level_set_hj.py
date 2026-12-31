from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates

from .config import Config
from .material import MaterialState, make_material
from .quadrature import Quadrature


@dataclass
class HJGrid:
    """Uniform grid for the level-set function phi.

    Convention:
        phi > 0  -> soft material (E = 0.7)
        phi < 0  -> hard material (E = 1)
        n_out = -grad(phi) / |grad(phi)|
    """

    x: np.ndarray
    y: np.ndarray
    X2d: np.ndarray
    Y2d: np.ndarray
    hx: float
    hy: float
    nx: int
    ny: int


def make_hj_grid(cfg: Config, nx: int = 100, ny: int = 64) -> HJGrid:
    x = np.linspace(0.0, cfg.Lx, nx + 1)
    y = np.linspace(0.0, cfg.Ly, ny + 1)
    X2d, Y2d = np.meshgrid(x, y, indexing="ij")
    return HJGrid(
        x=x,
        y=y,
        X2d=X2d,
        Y2d=Y2d,
        hx=cfg.Lx / nx,
        hy=cfg.Ly / ny,
        nx=nx,
        ny=ny,
    )


def initial_phi_circle(grid: HJGrid, cfg: Config) -> np.ndarray:
    return cfg.R - np.sqrt(
        (grid.X2d - cfg.cx) ** 2 + (grid.Y2d - cfg.cy) ** 2
    )


def _central_gradients(
    phi: np.ndarray, hx: float, hy: float
) -> tuple[np.ndarray, np.ndarray]:
    # phi has shape (nx+1, ny+1): axis 0 is x, axis 1 is y.
    p = np.pad(phi, 1, mode="edge")
    gx = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * hx)
    gy = (p[1:-1, 2:] - p[1:-1, :-2]) / (2.0 * hy)
    return gx, gy


def _central_grad_norm(
    phi: np.ndarray, hx: float, hy: float
) -> np.ndarray:
    """Central-difference |grad phi|; accurate for smooth level sets."""
    gx, gy = _central_gradients(phi, hx, hy)
    return np.sqrt(gx * gx + gy * gy)


def _upwind_grad_norms(
    phi: np.ndarray, hx: float, hy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Godunov upwind norms |grad phi|^+ and |grad phi|^-."""
    p = np.pad(phi, 1, mode="edge")
    center = p[1:-1, 1:-1]

    # axis 0 is x, axis 1 is y
    Dxm = (center - p[:-2, 1:-1]) / hx
    Dxp = (p[2:, 1:-1] - center) / hx
    Dym = (center - p[1:-1, :-2]) / hy
    Dyp = (p[1:-1, 2:] - center) / hy

    grad_plus = np.sqrt(
        np.maximum(Dxm, 0.0) ** 2
        + np.minimum(Dxp, 0.0) ** 2
        + np.maximum(Dym, 0.0) ** 2
        + np.minimum(Dyp, 0.0) ** 2
    )
    grad_minus = np.sqrt(
        np.maximum(Dxp, 0.0) ** 2
        + np.minimum(Dxm, 0.0) ** 2
        + np.maximum(Dyp, 0.0) ** 2
        + np.minimum(Dym, 0.0) ** 2
    )
    return grad_plus, grad_minus


def hj_step(
    phi: np.ndarray,
    Vn: float | np.ndarray,
    dt: float,
    grid: HJGrid,
    scheme: str = "upwind",
) -> np.ndarray:
    """One explicit Euler step of

        phi_t = Vn |grad phi|,

    where phi > 0 is the soft region and Vn > 0 means the soft region
    expands.

    scheme="upwind":
        Godunov upwind.  For Vn > 0 use |grad phi|^-,
        for Vn < 0 use |grad phi|^+.
    scheme="central":
        central differences.  More isotropic for smooth level sets,
        but may need smaller dt / no aggressive reinitialization.
    scheme="shift":
        exact constant-velocity shift for a signed distance:
        phi <- phi + dt*Vn.  Only valid for constant Vn.
    """
    Vn_arr = np.asarray(Vn, dtype=float)
    if Vn_arr.ndim == 0:
        Vn_arr = np.full_like(phi, float(Vn_arr))

    if scheme == "shift":
        if not np.allclose(Vn_arr, Vn_arr.flat[0]):
            raise ValueError("scheme='shift' requires constant Vn")
        return phi + dt * Vn_arr

    if scheme == "central":
        grad = _central_grad_norm(phi, grid.hx, grid.hy)
    elif scheme == "upwind":
        grad_plus, grad_minus = _upwind_grad_norms(
            phi, grid.hx, grid.hy
        )
        grad = np.where(
            Vn_arr > 0.0,
            grad_minus,
            np.where(Vn_arr < 0.0, grad_plus, 0.0),
        )
    else:
        raise ValueError(f"unknown scheme: {scheme}")
    return phi + dt * Vn_arr * grad


def hj_step_semi_lagrangian(
    phi: np.ndarray,
    Vn: float | np.ndarray,
    dt: float,
    grid: HJGrid,
    order: int = 3,
    convention: str = "outward",
) -> np.ndarray:
    """Semi-Lagrangian step for the level-set HJ equation.

    convention="outward":
        Vn is the outward normal velocity of the soft region
        (Vn > 0 expands soft).  Equation: phi_t = Vn |grad phi|.
    convention="equation":
        Vn is the coefficient in phi_t + Vn |grad phi| = 0
        (Vn > 0 shrinks soft).  Internally uses -Vn as the
        outward velocity.
    """
    Vn_arr = np.asarray(Vn, dtype=float)
    if Vn_arr.ndim == 0:
        Vn_arr = np.full_like(phi, float(Vn_arr))

    if convention == "outward":
        Vn_out = Vn_arr
    elif convention == "equation":
        Vn_out = -Vn_arr
    else:
        raise ValueError(f"unknown convention: {convention}")

    gx, gy = _central_gradients(phi, grid.hx, grid.hy)
    norm = np.sqrt(gx * gx + gy * gy)
    norm = np.maximum(norm, 1e-12)
    nx = -gx / norm
    ny = -gy / norm

    x_dep = grid.X2d - dt * Vn_out * nx
    y_dep = grid.Y2d - dt * Vn_out * ny

    coords = np.array(
        [
            np.clip(x_dep / grid.hx, 0.0, float(grid.nx)),
            np.clip(y_dep / grid.hy, 0.0, float(grid.ny)),
        ]
    )
    return map_coordinates(
        phi,
        coords,
        order=order,
        mode="nearest",
        prefilter=True,
    )


def reinitialize_pde(
    phi: np.ndarray,
    grid: HJGrid,
    n_steps: int = 10,
    dt_tau: float | None = None,
) -> np.ndarray:
    """Signed-distance reinitialization by the PDE

        phi_tau + S(phi0) (|grad phi| - 1) = 0,

    using explicit upwind steps.  This is meant to preserve the zero
    contour much better than a binary distance transform.
    """
    if dt_tau is None:
        dt_tau = 0.3 * min(grid.hx, grid.hy)

    phi0 = phi.copy()
    smooth = 0.5 * min(grid.hx, grid.hy)
    S0 = phi0 / np.sqrt(phi0 * phi0 + smooth * smooth)

    out = phi.copy()
    for _ in range(n_steps):
        grad_plus, grad_minus = _upwind_grad_norms(
            out, grid.hx, grid.hy
        )
        grad = np.where(S0 > 0.0, grad_plus, grad_minus)
        out = out - dt_tau * S0 * (grad - 1.0)
    return out


def reinitialize_signed_distance(phi: np.ndarray, grid: HJGrid) -> np.ndarray:
    """Approximate signed distance: positive inside, negative outside.

    WARNING: this uses the binary mask phi >= 0.  Sub-cell interface
    motion is quantized to the grid, and doing this every step can
    produce diamond-shaped circle interfaces.  For Stage 1 geometry
    tests, prefer no reinitialization; for long HJ runs, use a proper
    reinitialization PDE or a sub-cell-aware method.
    """
    inside = phi >= 0.0
    dist_in = distance_transform_edt(
        inside, sampling=(grid.hx, grid.hy)
    )
    dist_out = distance_transform_edt(
        ~inside, sampling=(grid.hx, grid.hy)
    )
    return dist_in - dist_out


def interp_to_gl(
    phi: np.ndarray, grid: HJGrid, quad: Quadrature
) -> np.ndarray:
    interp = RegularGridInterpolator(
        (grid.x, grid.y),
        phi,
        bounds_error=False,
        fill_value=None,
    )
    points = np.stack(
        [
            quad.X.detach().cpu().numpy(),
            quad.Y.detach().cpu().numpy(),
        ],
        axis=1,
    )
    return interp(points)


def phi_gl_to_material(
    phi_gl: np.ndarray,
    cfg: Config,
    quad: Quadrature,
    R: float = float("nan"),
) -> MaterialState:
    phi_t = torch.tensor(
        phi_gl, dtype=cfg.torch_dtype(), device=cfg.torch_device()
    )
    return make_material(cfg, quad, phi_t, R=R)


def shift_phi_to_area(
    phi: np.ndarray,
    grid: HJGrid,
    quad: Quadrature,
    cfg: Config,
    target_area: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> tuple[np.ndarray, float]:
    """Shift phi by a constant so the smoothed GL area hits target_area.

    The shift moves the interface by (approximately) the same constant
    along the normal, so it preserves the interface shape.  Used to
    remove the small area drift left by one HJ step while keeping the
    soft-area constraint fixed.
    """
    interp = RegularGridInterpolator(
        (grid.x, grid.y), phi, bounds_error=False, fill_value=None
    )
    points = np.stack(
        [
            quad.X.detach().cpu().numpy(),
            quad.Y.detach().cpu().numpy(),
        ],
        axis=1,
    )
    phi_gl = interp(points)
    W = quad.W.detach().cpu().numpy()

    def area(delta: float) -> float:
        chi = 1.0 / (1.0 + np.exp(-(phi_gl + delta) / cfg.eps))
        return float(np.sum(W * chi))

    lo, hi = -1.0, 1.0
    while area(lo) > target_area:
        lo *= 2.0
        if lo < -1e6:
            raise RuntimeError("cannot bracket area shift below")
    while area(hi) < target_area:
        hi *= 2.0
        if hi > 1e6:
            raise RuntimeError("cannot bracket area shift above")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if area(mid) < target_area:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    delta = 0.5 * (lo + hi)
    return phi + delta, delta


def chi_on_hj_grid(phi: np.ndarray, cfg: Config) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-phi / cfg.eps))


def extend_velocity(
    Vn: np.ndarray,
    phi: np.ndarray,
    grid: HJGrid,
    hmin: float,
    method: str = "pde",
    band_factor: float = 2.0,
) -> np.ndarray:
    """Extend the interface velocity Vn to the whole HJ grid.

    The shape derivative is only meaningful on the interface
    Gamma = {phi = 0}.  We evaluate Vn on the band |phi| <= band_factor *
    hmin and extend it to the far field along the level-set normals:

    - nearest: nearest band grid point (zeroth-order extension);
    - pde: characteristic solution of grad(V).grad(phi) = 0 via the
      closest-point projection x_Gamma = x - phi grad(phi)/|grad(phi)|^2
      and bilinear interpolation of the band values (nearest fallback on
      the medial axis where |grad phi| is small).
    """
    if method == "none":
        return Vn
    band = np.abs(phi) <= band_factor * hmin
    if not np.any(band):
        return np.zeros_like(Vn)
    _, inds = distance_transform_edt(~band, return_indices=True)
    Vnear = Vn[inds[0], inds[1]]
    if method == "nearest":
        return Vnear
    if method == "pde":
        gx, gy = np.gradient(phi, grid.hx, grid.hy)
        g2 = gx * gx + gy * gy
        # The closest-point map is well defined where |grad phi| ~ 1.
        # Near the medial axis of the interior |grad phi| -> 0 and the
        # projection is ambiguous; fall back to the nearest band value.
        ok = g2 > 0.2
        g2_safe = np.where(ok, g2, 1.0)
        xg = grid.X2d - phi * gx / g2_safe
        yg = grid.Y2d - phi * gy / g2_safe
        ix = np.clip(xg / grid.hx, 0.0, float(grid.nx))
        iy = np.clip(yg / grid.hy, 0.0, float(grid.ny))
        # Use the nearest extension as the interpolation source so that
        # far-field raw B values are never sampled.
        Vpde = map_coordinates(Vnear, [ix, iy], order=1, mode="nearest")
        return np.where(ok, Vpde, Vnear)
    raise ValueError(f"unknown velocity extension method: {method}")
