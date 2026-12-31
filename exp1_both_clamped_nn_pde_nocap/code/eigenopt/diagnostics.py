from __future__ import annotations

import os

import numpy as np
import torch

from .config import Config
from .inverse_power import EigenResult
from .material import MaterialState
from .networks import DisplacementNets
from .quadrature import Quadrature


def _dtype_tol(cfg: Config) -> float:
    return 1e-5 if cfg.dtype == "float32" else 1e-11


def check_quadrature(quad: Quadrature, cfg: Config) -> None:
    total = float(quad.W.sum())
    expected = cfg.Lx * cfg.Ly
    tol = _dtype_tol(cfg)
    print(
        f"[check] Nq={quad.Nq}  sum(W)={total:.12f}  "
        f"expected={expected:.12f}"
    )
    print(
        f"[check] W min={float(quad.W.min()):.3e}  "
        f"max={float(quad.W.max()):.3e}"
    )
    assert quad.Nq == quad.X.numel() == quad.Y.numel() == quad.W.numel()
    assert abs(total - expected) < tol
    assert torch.all(quad.W > 0)


def check_material(material: MaterialState, cfg: Config, quad: Quadrature) -> None:
    tol = _dtype_tol(cfg)
    print(
        f"[check] R={material.R:.8f}  "
        f"phi=[{float(material.phi.min()):.6f}, {float(material.phi.max()):.6f}]"
    )
    print(
        f"[check] chi=[{float(material.chi.min()):.6f}, "
        f"{float(material.chi.max()):.6f}]  "
        f"E=[{float(material.E.min()):.6f}, {float(material.E.max()):.6f}]"
    )
    print(
        f"[check] area={float(material.area):.8f}  "
        f"fraction={material.area_fraction:.8f}"
    )
    phase = "hard inside" if cfg.hard_inside else "soft inside"
    print(f"[check] phase: {phase}")
    print(
        f"[check] target inside fraction for future HJ = "
        f"{cfg.area_fraction:.4f}  (not enforced in initialization)"
    )
    assert material.phi.shape == material.chi.shape == material.E.shape
    assert material.phi.shape == quad.X.shape
    e_lo = min(cfg.E1, cfg.E2)
    e_hi = max(cfg.E1, cfg.E2)
    assert float(material.E.min()) >= e_lo - tol
    assert float(material.E.max()) <= e_hi + tol


def check_boundary(nets: DisplacementNets, cfg: Config) -> None:
    device = cfg.torch_device()
    dtype = cfg.torch_dtype()
    y = torch.linspace(0.0, cfg.Ly, 101, dtype=dtype, device=device)
    zeros = torch.zeros_like(y)
    x_right = torch.full_like(y, cfg.Lx)

    with torch.no_grad():
        ux0, uy0, _ = nets(zeros, y)
        uxL, uyL, _ = nets(x_right, y)

    vals = {
        "x=0  |ux|": float(torch.abs(ux0).max()),
        "x=0  |uy|": float(torch.abs(uy0).max()),
        "x=Lx |ux|": float(torch.abs(uxL).max()),
        "x=Lx |uy|": float(torch.abs(uyL).max()),
    }
    for name, val in vals.items():
        print(f"[check] boundary max {name} = {val:.3e}")

    tol = 1e-10
    assert all(v < tol for v in vals.values())


def _to_numpy_2d(t: torch.Tensor, quad: Quadrature) -> np.ndarray:
    return t.detach().cpu().numpy().reshape(quad.Nx, quad.Ny)


def _contour(
    ax,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    title: str,
    cmap: str,
    symmetric: bool = False,
):
    if symmetric:
        vmax = float(np.max(np.abs(Z)))
        vmax = max(vmax, 1e-14)
        levels = np.linspace(-vmax, vmax, 61)
    else:
        zmin, zmax = float(np.min(Z)), float(np.max(Z))
        if abs(zmax - zmin) < 1e-14:
            zmax = zmin + 1e-14
        levels = np.linspace(zmin, zmax, 61)
    cs = ax.contourf(X, Y, Z, levels=levels, cmap=cmap)
    return cs


def plot_initial_fields(
    quad: Quadrature,
    material: MaterialState,
    cfg: Config,
    path: str,
) -> None:
    if not cfg.plot:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = _to_numpy_2d(quad.X, quad)
    Y = _to_numpy_2d(quad.Y, quad)
    phi = _to_numpy_2d(material.phi, quad)
    chi = _to_numpy_2d(material.chi, quad)
    E = _to_numpy_2d(material.E, quad)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, Z, title, cmap, sym in [
        (axes[0], phi, r"$\phi_0$", "coolwarm", True),
        (axes[1], chi, r"$\rho=H_\varepsilon(\phi_0)$", "viridis", False),
        (axes[2], E, r"$E(\rho)$", "viridis", False),
    ]:
        cs = _contour(ax, X, Y, Z, title, cmap, symmetric=sym)
        fig.colorbar(cs, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[plot] saved {path}")


def plot_eigenfunction(
    quad: Quadrature,
    eigen: EigenResult,
    cfg: Config,
    path: str,
) -> None:
    if not cfg.plot:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = _to_numpy_2d(quad.X, quad)
    Y = _to_numpy_2d(quad.Y, quad)
    ux = _to_numpy_2d(eigen.ux, quad)
    uy = _to_numpy_2d(eigen.uy, quad)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, Z, title in [
        (axes[0], ux, r"$u_x$"),
        (axes[1], uy, r"$u_y$"),
    ]:
        cs = _contour(ax, X, Y, Z, title, "RdBu_r", symmetric=True)
        fig.colorbar(cs, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    ks = [h["k"] for h in eigen.history]
    lams = [h["lambda"] for h in eigen.history]
    axes[2].plot(ks, lams, "o-")
    axes[2].set_xlabel("outer iteration")
    axes[2].set_ylabel(r"$\lambda$")
    axes[2].set_title("eigenvalue convergence")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[plot] saved {path}")


def plot_uv_snapshot(
    quad: Quadrature,
    ux: torch.Tensor,
    uy: torch.Tensor,
    k: int,
    lam: float,
    loss: float,
    path: str,
) -> None:
    """Save one ux/uy snapshot for one outer inverse-power iteration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = _to_numpy_2d(quad.X, quad)
    Y = _to_numpy_2d(quad.Y, quad)
    Ux = _to_numpy_2d(ux, quad)
    Uy = _to_numpy_2d(uy, quad)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, Z, title in [
        (axes[0], Ux, r"$u_x$"),
        (axes[1], Uy, r"$u_y$"),
    ]:
        cs = _contour(ax, X, Y, Z, title, "RdBu_r", symmetric=True)
        fig.colorbar(cs, ax=ax, shrink=0.85)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        f"outer k={k}, lambda={lam:.6e}, loss={loss:.6e}"
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[snapshot] saved {path}")


def save_results(
    path: str,
    cfg: Config,
    quad: Quadrature,
    material: MaterialState,
    eigen: EigenResult,
    nets=None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "config": dict(cfg.__dict__),
        "quad": {
            "X": quad.X.detach().cpu(),
            "Y": quad.Y.detach().cpu(),
            "W": quad.W.detach().cpu(),
        },
        "material": {
            "phi": material.phi.detach().cpu(),
            "chi": material.chi.detach().cpu(),
            "E": material.E.detach().cpu(),
            "rho_m": material.rho_m.detach().cpu(),
            "area": float(material.area),
            "area_fraction": material.area_fraction,
            "R": material.R,
        },
        "eigen": {
            "lambda": eigen.lam,
            "ux": eigen.ux.detach().cpu(),
            "uy": eigen.uy.detach().cpu(),
            "history": eigen.history,
            "converged": eigen.converged,
        },
    }
    if nets is not None:
        payload["net_state"] = {
            key: value.detach().cpu()
            for key, value in nets.state_dict().items()
        }
        state_path = os.path.join(
            os.path.dirname(path) or ".", "network_state.pt"
        )
        torch.save(
            {
                "net_state": payload["net_state"],
                "config": payload["config"],
            },
            state_path,
        )
        print(f"[save] saved {state_path}")
    torch.save(payload, path)
    print(f"[save] saved {path}")
