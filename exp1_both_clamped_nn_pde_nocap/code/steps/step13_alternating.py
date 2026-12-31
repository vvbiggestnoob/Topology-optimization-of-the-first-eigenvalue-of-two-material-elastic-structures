from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label

from eigenopt.diagnostics import (
    plot_eigenfunction,
    plot_uv_snapshot,
    save_results,
)
from eigenopt.inverse_power import run_inverse_power
from eigenopt.level_set_hj import (
    chi_on_hj_grid,
    extend_velocity,
    hj_step,
    initial_phi_circle,
    interp_to_gl,
    make_hj_grid,
    phi_gl_to_material,
    reinitialize_pde,
    shift_phi_to_area,
)
from eigenopt.quadrature import make_quadrature
from eigenopt.sensitivity import (
    load_result,
    m_normalization_scale,
    unit_E_energy_density,
)


def _levels(Z, symmetric=False):
    if symmetric:
        vmax = max(float(np.max(np.abs(Z))), 1e-14)
        return np.linspace(-vmax, vmax, 61)
    zmin, zmax = float(np.min(Z)), float(np.max(Z))
    if abs(zmax - zmin) < 1e-14:
        zmax = zmin + 1e-14
    return np.linspace(zmin, zmax, 61)


def _levels_pct(Z, pct=99.0, symmetric=False):
    """Percentile-clipped levels so a singular corner cannot wash out
    the interface structure."""
    if symmetric:
        vmax = float(np.percentile(np.abs(Z), pct))
        vmax = max(vmax, 1e-12)
        return np.linspace(-vmax, vmax, 61)
    zmax = float(np.percentile(Z, pct))
    zmin = float(np.min(Z))
    if abs(zmax - zmin) < 1e-14:
        zmax = zmin + 1e-14
    return np.linspace(zmin, zmax, 61)


def _interface_window(phi, grid, cfg, pad=0.08):
    """Bounding box of the interface band, padded; full domain if the
    interface spans most of it (e.g. two edge-attached blobs)."""
    mask = np.abs(phi) <= 1.5 * min(grid.hx, grid.hy)
    if not np.any(mask):
        return (0.0, cfg.Lx), (0.0, cfg.Ly)
    x = grid.X2d[mask]
    y = grid.Y2d[mask]
    x0 = max(0.0, float(x.min()) - pad)
    x1 = min(cfg.Lx, float(x.max()) + pad)
    y0 = max(0.0, float(y.min()) - pad)
    y1 = min(cfg.Ly, float(y.max()) + pad)
    if (x1 - x0) > 0.7 * cfg.Lx or (y1 - y0) > 0.7 * cfg.Ly:
        return (0.0, cfg.Lx), (0.0, cfg.Ly)
    return (x0, x1), (y0, y1)


def _component_stats(chi, grid):
    lab, n = label(chi > 0.5)
    cell = grid.hx * grid.hy
    stats = []
    for k in range(1, n + 1):
        m = lab == k
        if not np.any(m):
            continue
        stats.append(
            {
                "area": float(m.sum()) * cell,
                "cx": float(grid.X2d[m].mean()),
                "cy": float(grid.Y2d[m].mean()),
                "chi_max": float(chi[m].max()),
            }
        )
    stats.sort(key=lambda s: s["area"], reverse=True)
    return stats


def _plot_components(ax, stats, area_total):
    if not stats:
        ax.axis("off")
        return
    idx = np.arange(1, len(stats) + 1)
    areas = np.array([s["area"] / area_total for s in stats])
    ax.bar(idx, areas, color="tab:blue", alpha=0.8)
    ax.set_xticks(idx)
    ax.set_xticklabels(
        [f"{i}\n{a:.3f}" for i, a in zip(idx, areas)],
        fontsize=8,
    )
    ax.set_xlabel("component / area fraction")
    ax.set_ylabel("area fraction")
    ax.set_title(f"components (N={len(stats)})")
    ax.grid(True, axis="y", alpha=0.3)


def _phi_gl_to_hj(phi_gl, quad, grid):
    if torch.is_tensor(phi_gl):
        phi_2d = phi_gl.detach().cpu().numpy()
    else:
        phi_2d = np.asarray(phi_gl)
    phi_2d = phi_2d.reshape(quad.Nx, quad.Ny)
    x1 = quad.X2d[:, 0].detach().cpu().numpy()
    y1 = quad.Y2d[0, :].detach().cpu().numpy()
    interp = RegularGridInterpolator(
        (x1, y1), phi_2d, bounds_error=False, fill_value=None
    )
    pts = np.stack(
        [grid.X2d.ravel(), grid.Y2d.ravel()], axis=1
    )
    return interp(pts).reshape(grid.X2d.shape)


def _interface_radius(
    phi, grid, cfg, n_theta=360, center=None, rmax=None
):
    if center is None:
        center = (cfg.cx, cfg.cy)
    cx, cy = float(center[0]), float(center[1])
    interp = RegularGridInterpolator(
        (grid.x, grid.y), phi, bounds_error=False, fill_value=None
    )
    if rmax is None:
        rmax = 0.9 * min(cx, cy, cfg.Lx - cx, cfg.Ly - cy)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    out = np.full_like(th, np.nan)
    for i, t in enumerate(th):
        lo, hi = 0.0, rmax
        p0 = float(
            interp((cx + lo * np.cos(t), cy + lo * np.sin(t)))
        )
        p1 = float(
            interp((cx + hi * np.cos(t), cy + hi * np.sin(t)))
        )
        if p0 <= 0.0 or p1 >= 0.0:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            p = float(
                interp(
                    (
                        cx + mid * np.cos(t),
                        cy + mid * np.sin(t),
                    )
                )
            )
            if p > 0.0:
                lo = mid
            else:
                hi = mid
        out[i] = 0.5 * (lo + hi)
    return th, out


def _save_design(
    path,
    grid,
    phi_prev,
    phi_new,
    S,
    U,
    B_stiff,
    B_mass,
    Vn,
    rho_hj,
    lam_before,
    lam_after,
    area,
    penalty,
    cfg,
):
    chi_prev = chi_on_hj_grid(phi_prev, cfg)
    chi_new = chi_on_hj_grid(phi_new, cfg)
    dchi = chi_new - chi_prev
    comp_stats = _component_stats(chi_new, grid)
    xlim, ylim = _interface_window(phi_new, grid, cfg)

    fig = plt.figure(figsize=(15.0, 12.0))
    gs = fig.add_gridspec(3, 3, hspace=0.32, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    cs = ax.contourf(
        grid.X2d, grid.Y2d, phi_new,
        levels=_levels(phi_new, True), cmap="RdBu_r",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, phi_prev, levels=[0.0],
        colors="k", linestyles="--", linewidths=1.0,
    )
    ax.contour(
        grid.X2d, grid.Y2d, phi_new, levels=[0.0],
        colors="r", linewidths=1.2,
    )
    ax.set_title(r"$\Phi$ (black dashed = previous)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[0, 1])
    cs = ax.contourf(
        grid.X2d, grid.Y2d, chi_new,
        levels=np.linspace(0.0, 1.0, 21), cmap="viridis",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, chi_prev, levels=[0.5],
        colors="k", linestyles="--", linewidths=1.0,
    )
    ax.contour(
        grid.X2d, grid.Y2d, chi_new, levels=[0.5],
        colors="r", linewidths=1.2,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(
        rf"$\chi$ (N={len(comp_stats)})"
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[0, 2])
    vmax = max(
        float(np.percentile(np.abs(dchi), 99.0)), 1e-12
    )
    cs = ax.contourf(
        grid.X2d, grid.Y2d, dchi,
        levels=np.linspace(-vmax, vmax, 41), cmap="RdBu_r",
        extend="both",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, chi_prev, levels=[0.5],
        colors="k", linestyles="--", linewidths=1.0,
    )
    ax.contour(
        grid.X2d, grid.Y2d, chi_new, levels=[0.5],
        colors="r", linewidths=1.0,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(r"$\Delta\chi$ (after - before, 99% clip)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[1, 0])
    cs = ax.contourf(
        grid.X2d, grid.Y2d, S,
        levels=_levels_pct(S, 99.0, symmetric=False),
        cmap="viridis", extend="max",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, phi_new, levels=[0.0],
        colors="k", linewidths=0.8,
    )
    ax.set_title(r"$A e(u):e(u)$ (99% clip)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[1, 1])
    sym = bool(B_stiff.min() < 0.0)
    cs = ax.contourf(
        grid.X2d, grid.Y2d, B_stiff,
        levels=_levels_pct(B_stiff, 99.0, symmetric=sym),
        cmap="RdBu_r" if sym else "viridis",
        extend="both" if sym else "max",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, phi_new, levels=[0.0],
        colors="k", linewidths=0.8,
    )
    ax.set_title(
        r"stiffness term (99% clip)"
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[1, 2])
    if float(np.max(np.abs(B_mass))) < 1e-12:
        ax.text(
            0.5,
            0.5,
            "mass term = 0\n(rho_in = rho_out)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_title(
            r"mass term $-\lambda(\rho_{\rm in}-\rho_{\rm out})|u|^2$"
        )
        ax.axis("off")
    else:
        vmax = max(
            float(np.max(np.abs(B_mass))),
            1e-12,
        )
        cs = ax.pcolormesh(
            grid.X2d, grid.Y2d, B_mass,
            cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto",
        )
        fig.colorbar(cs, ax=ax, shrink=0.82)
        ax.contour(
            grid.X2d, grid.Y2d, phi_new, levels=[0.0],
            colors="k", linewidths=0.8,
        )
        ax.set_title(
            r"mass term $-\lambda(\rho_{\rm in}-\rho_{\rm out})|u|^2$"
        )
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    ax = fig.add_subplot(gs[2, 0])
    Bshape = Vn - penalty
    band = np.abs(phi_new) <= 1.5 * min(grid.hx, grid.hy)
    if np.any(band):
        vmax = float(
            np.percentile(np.abs(Bshape[band]), 99.0)
        )
    else:
        vmax = float(np.max(np.abs(Bshape)))
    vmax = max(vmax, 1e-12)
    cs = ax.contourf(
        grid.X2d, grid.Y2d, Bshape,
        levels=np.linspace(-vmax, vmax, 41), cmap="RdBu_r",
        extend="both",
    )
    fig.colorbar(cs, ax=ax, shrink=0.82)
    ax.contour(
        grid.X2d, grid.Y2d, phi_new, levels=[0.0],
        colors="k", linewidths=0.8,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(
        r"shape velocity $B$ (99% clip)"
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax = fig.add_subplot(gs[2, 1])
    vmin = float(np.min(rho_hj))
    vmax = float(np.max(rho_hj))
    if vmax - vmin < 1e-9:
        ax.text(
            0.5,
            0.5,
            f"rho_m = {float(rho_hj[0, 0]):.4g}\n(uniform)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
        )
        ax.set_title(
            r"$\rho_m=(1-\chi)\rho_{\rm out}+\chi\rho_{\rm in}$"
        )
        ax.axis("off")
    else:
        cs = ax.pcolormesh(
            grid.X2d, grid.Y2d, rho_hj,
            cmap="viridis", vmin=vmin, vmax=vmax, shading="auto",
        )
        fig.colorbar(cs, ax=ax, shrink=0.82)
        ax.contour(
            grid.X2d, grid.Y2d, phi_new, levels=[0.0],
            colors="w", linewidths=0.8,
        )
        ax.set_title(
            r"$\rho_m=(1-\chi)\rho_{\rm out}+\chi\rho_{\rm in}$"
        )
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    ax = fig.add_subplot(gs[2, 2])
    if len(comp_stats) == 1:
        s = comp_stats[0]
        m = chi_new > 0.5
        rmax = float(
            np.max(
                np.sqrt(
                    (grid.X2d[m] - s["cx"]) ** 2
                    + (grid.Y2d[m] - s["cy"]) ** 2
                )
            )
        ) + 0.1
        th, r_prev = _interface_radius(
            phi_prev, grid, cfg,
            center=(s["cx"], s["cy"]), rmax=rmax,
        )
        _, r_new = _interface_radius(
            phi_new, grid, cfg,
            center=(s["cx"], s["cy"]), rmax=rmax,
        )
        deg = np.degrees(th)
        ax.plot(deg, r_prev, "k--", lw=1.2, label="previous")
        ax.plot(deg, r_new, "r-", lw=1.4, label="current")
        ax.set_xlim(0.0, 360.0)
        ax.set_xticks(np.arange(0.0, 361.0, 45.0))
        ax.set_xlabel(r"$\theta$ (deg)")
        ax.set_ylabel("interface radius")
        ax.set_title(r"$r(\theta)$ around component centroid")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        _plot_components(ax, comp_stats, cfg.Lx * cfg.Ly)

    fig.suptitle(
        f"lambda {lam_before:.6e} -> {lam_after:.6e}, "
        f"area={area:.7f}, components={len(comp_stats)}, "
        f"penalty={penalty:+.3e}, "
        f"rho_in={cfg.rho_in:.3g}, rho_out={cfg.rho_out:.3g}"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] saved {path}")


def _plot_history(path, records, lam0, target_frac):
    steps = [r["step"] for r in records]
    lams = [r["lambda_after"] for r in records]
    areas = [r["area_after"] for r in records]
    dlam_pred = [r["dlambda_pred"] for r in records]
    dlam = [r["dlambda"] for r in records]
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(8.0, 8.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1.2, 1.2]},
    )
    ax = axes[0]
    ax.axhline(lam0, color="k", ls="--", lw=1.0, label="initial")
    ax.plot(steps, lams, "o-", color="tab:red", lw=1.6, ms=4)
    ax.set_ylabel(r"$\lambda$")
    ax.set_title(f"alternating HJ, steps 1-{steps[-1]}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axhline(target_frac, color="gray", ls=":", lw=1.0, label="target")
    ax.plot(steps, areas, "o-", color="tab:blue", lw=1.4, ms=3)
    ax.set_ylabel("inside area fraction")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.axhline(0.0, color="gray", lw=0.7)
    ax.plot(
        steps, dlam_pred, "s--", color="tab:green",
        lw=1.2, ms=3, label="predicted",
    )
    ax.plot(
        steps, dlam, "o-", color="tab:orange",
        lw=1.2, ms=3, label="NN actual",
    )
    ax.set_xlabel("HJ step")
    ax.set_ylabel(r"$\Delta\lambda$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[plot] updated {os.path.basename(path)}")


def _eval_u_on_grid(nets, grid, cfg, scale):
    X = torch.tensor(
        grid.X2d.reshape(-1),
        dtype=cfg.torch_dtype(),
        device=cfg.torch_device(),
    )
    Y = torch.tensor(
        grid.Y2d.reshape(-1),
        dtype=cfg.torch_dtype(),
        device=cfg.torch_device(),
    )
    with torch.no_grad():
        ux, uy, _ = nets(X, Y)
    ux = (ux * scale).detach().cpu().numpy()
    uy = (uy * scale).detach().cpu().numpy()
    U = (ux * ux + uy * uy).reshape(grid.X2d.shape)
    return U


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Alternating u -> phi -> u optimization: hard-inside "
            "two-material HJ with Euler and area penalty"
        )
    )
    parser.add_argument(
        "--result",
        default=os.path.join(
            ROOT, "steps_output", "hard_one_step",
            "initial_resolved.pt",
        ),
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument(
        "--start-step",
        type=int,
        default=1,
        help=(
            "number of the first new step; used when resuming to "
            "overwrite an existing run from that step onward"
        ),
    )
    parser.add_argument("--target-area", type=float, default=0.20)
    parser.add_argument(
        "--area-penalty",
        type=float,
        default=0.2,
        help="kappa in Vn = B - kappa*(A - A_target)",
    )
    parser.add_argument("--dt-frac", type=float, default=0.5)
    parser.add_argument("--dt-max", type=float, default=2.0)
    parser.add_argument(
        "--corner-cap-radius",
        type=float,
        default=0.0,
        help=(
            "radius around the four support corners where the raw "
            "far-field velocity is capped/frozen; 0 disables"
        ),
    )
    parser.add_argument(
        "--corner-cap-value",
        type=float,
        default=0.0,
        help=(
            "inside the corner mask, clip |Vn| to this value; "
            "0 means freeze (Vn=0)"
        ),
    )
    parser.add_argument(
        "--velocity-extension",
        choices=["none", "nearest", "pde"],
        default="pde",
        help="interface velocity extension method (default: pde)",
    )
    parser.add_argument(
        "--extension-band",
        type=float,
        default=2.0,
        help="half-width of the interface band in units of hmin",
    )
    parser.add_argument("--reinit-steps", type=int, default=10)
    parser.add_argument(
        "--area-multiplier-gain",
        type=float,
        default=0.0,
        help=(
            "augmented-Lagrangian gain rho: mu <- mu + rho*(A-C); "
            "0 disables"
        ),
    )
    parser.add_argument(
        "--mu-init",
        type=float,
        default=None,
        help="initial area multiplier for resume",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume phi/material from the saved result",
    )
    parser.add_argument("--rho-in", type=float, default=1.0)
    parser.add_argument("--rho-out", type=float, default=1.0)
    parser.add_argument("--nx-hj", type=int, default=100)
    parser.add_argument("--ny-hj", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--inner-min-epochs", type=int, default=100
    )
    parser.add_argument(
        "--lbfgs-iters", type=int, default=200
    )
    parser.add_argument(
        "--reg-alpha",
        type=float,
        default=0.0,
        help=(
            "curvature-ratio regularization for the inner solve; "
            "0 disables, try 1e-5"
        ),
    )
    parser.add_argument(
        "--reg-retry-alpha",
        type=float,
        default=1e-5,
        help=(
            "curvature-ratio regularization used only for the "
            "per-outer rescue retry; 0 disables the rescue"
        ),
    )
    parser.add_argument(
        "--ratio-guard",
        type=float,
        default=1e5,
        help=(
            "absolute curvature-ratio guard: reject/retry an "
            "inverse-power iterate when R exceeds this; 0 disables"
        ),
    )
    parser.add_argument(
        "--ratio-jump",
        type=float,
        default=20.0,
        help=(
            "relative curvature-ratio guard: reject/retry when "
            "R_k > ratio_jump * R_{k-1}; 0 disables"
        ),
    )
    parser.add_argument(
        "--ratio-retry-rel",
        type=float,
        default=1e-2,
        help=(
            "per-outer rescue trigger: treat an inverse-power "
            "iterate as bad when its rel_change exceeds this; "
            "0 disables"
        ),
    )
    parser.add_argument("--outer", type=int, default=10)
    parser.add_argument("--no-lbfgs", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument(
        "--resolve-initial",
        action="store_true",
        help="re-solve the initial design before the loop",
    )
    parser.add_argument(
        "--final-project",
        action="store_true",
        help="project the last design exactly onto target area",
    )
    parser.add_argument(
        "--no-plot-every-outer",
        action="store_true",
        help="do not save ux/uy snapshots for every outer",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(
            ROOT, "steps_output", "alternating_hard"
        ),
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data, cfg, nets = load_result(args.result)
    cfg.hard_inside = True
    cfg.rho_in = args.rho_in
    cfg.rho_out = args.rho_out
    cfg.epochs_adam = args.epochs
    cfg.inner_min_epochs = args.inner_min_epochs
    cfg.lbfgs_max_iter = args.lbfgs_iters
    cfg.reg_alpha = args.reg_alpha
    cfg.ratio_guard = args.ratio_guard
    cfg.ratio_jump = args.ratio_jump
    cfg.ratio_retry_alpha = args.reg_retry_alpha
    cfg.ratio_retry_rel = args.ratio_retry_rel
    cfg.outer_max = args.outer
    cfg.use_lbfgs = not args.no_lbfgs
    cfg.log_every = args.log_every
    cfg.plot = True

    quad = make_quadrature(cfg)
    grid = make_hj_grid(cfg, nx=args.nx_hj, ny=args.ny_hj)

    if args.resume:
        phi = _phi_gl_to_hj(
            data["material"]["phi"], quad, grid
        )
        material = phi_gl_to_material(
            data["material"]["phi"], cfg, quad, R=cfg.R
        )
        lam = float(data["eigen"]["lambda"])
        print(
            f"resume from {args.result}: "
            f"area={material.area_fraction:.8f} "
            f"lambda={lam:.9e}"
        )
    else:
        phi = initial_phi_circle(grid, cfg)
        material = phi_gl_to_material(
            data["material"]["phi"], cfg, quad, R=cfg.R
        )
        lam = float(data["eigen"]["lambda"])

    dEdchi = cfg.dE_dchi()
    target_frac = args.target_area
    target_area = target_frac * cfg.Lx * cfg.Ly
    W_np = quad.W.detach().cpu().numpy()

    saved_cfg = data.get("config", {})
    density_changed = (
        abs(float(saved_cfg.get("rho_in", 1.0)) - cfg.rho_in) > 1e-12
        or abs(float(saved_cfg.get("rho_out", 1.0)) - cfg.rho_out) > 1e-12
    )
    need_initial = args.resolve_initial or density_changed
    if need_initial:
        print(
            "[init] re-solving initial design with the current "
            "phase and density..."
        )
        eigen0 = run_inverse_power(nets, quad, material, cfg)
        lam = float(eigen0.lam)
        print(f"lambda initial (re-solved): {lam:.12e}")
        save_results(
            os.path.join(args.out, "initial_resolved.pt"),
            cfg,
            quad,
            material,
            eigen0,
            nets=nets,
        )
    else:
        print(f"lambda initial (saved): {lam:.12e}")

    print("=" * 72)
    print("Alternating HJ: hard inside, Euler + area penalty")
    print("=" * 72)
    print(
        f"steps={args.steps}  target={target_frac:.6f}  "
        f"kappa={args.area_penalty:.4f}"
    )
    print(
        f"phase=hard inside  dE/dchi={dEdchi:+.3f}  "
        f"rho_in={cfg.rho_in:.4f}  rho_out={cfg.rho_out:.4f}"
    )
    print(
        f"inner budget: Adam>={cfg.inner_min_epochs}  "
        f"LBFGS={cfg.lbfgs_max_iter}  outer>={cfg.outer_min}"
    )
    print(
        f"area multiplier gain={args.area_multiplier_gain:.3f}"
    )
    print(
        f"velocity extension={args.velocity_extension} "
        f"(band={args.extension_band:g}h)"
    )
    if args.corner_cap_radius > 0.0:
        print(
            f"corner cap: radius={args.corner_cap_radius:.4f}  "
            f"value={args.corner_cap_value:.4e}"
        )
    if args.reg_retry_alpha > 0.0:
        print(
            "per-outer rescue: curvature regularization "
            f"alpha={args.reg_retry_alpha:.1e}"
        )
    if (
        args.ratio_guard > 0.0
        or args.ratio_jump > 0.0
        or args.ratio_retry_rel > 0.0
    ):
        print(
            "per-outer guard: retry when "
            f"R > {args.ratio_jump:.1f}*R_prev or "
            f"R > {args.ratio_guard:.1e} or "
            f"rel > {args.ratio_retry_rel:.1e}"
        )
    print(
        f"initial area={material.area_fraction:.8f}  "
        f"lambda={lam:.9e}"
    )

    mu_area = args.mu_init
    records = []
    start_step = max(1, args.start_step)
    last_step = start_step + args.steps - 1
    if start_step > 1:
        hist_path = os.path.join(args.out, "history.json")
        if os.path.exists(hist_path):
            with open(hist_path, encoding="utf-8") as fh:
                old = json.load(fh)
            records = [
                r for r in old
                if int(r.get("step", 0)) < start_step
            ]
            print(
                f"history: kept {len(records)} records "
                f"below step {start_step}"
            )
    for step in range(start_step, last_step + 1):
        print("\n" + "-" * 72)
        print(f"[HJ step {step}]")
        area_now = float(material.area_fraction)
        scale, ux_gl, uy_gl = m_normalization_scale(
            nets, quad, cfg, material.rho_m
        )
        S_gl = unit_E_energy_density(
            nets,
            quad.X.detach().cpu().numpy(),
            quad.Y.detach().cpu().numpy(),
            cfg,
        ) * (scale * scale)
        U_gl = (
            ux_gl.detach().cpu().numpy() ** 2
            + uy_gl.detach().cpu().numpy() ** 2
        )

        S_hj = unit_E_energy_density(
            nets,
            grid.X2d.reshape(-1),
            grid.Y2d.reshape(-1),
            cfg,
        ).reshape(grid.X2d.shape) * (scale * scale)
        U_hj = _eval_u_on_grid(nets, grid, cfg, scale)

        B_stiff = dEdchi * S_hj
        B_mass = -lam * (
            cfg.rho_in - cfg.rho_out
        ) * U_hj
        B = B_stiff + B_mass
        iface = np.abs(phi) <= 1.5 * min(grid.hx, grid.hy)
        if args.area_multiplier_gain > 0.0 and mu_area is None:
            mu_area = float(np.mean(B[iface]))
            print(
                f"  area multiplier init mu={mu_area:+.6e} "
                f"(interface mean B)"
            )
        mu_term = 0.0 if mu_area is None else mu_area
        penalty = -args.area_penalty * (area_now - target_frac)
        Vn = B - mu_term + penalty

        if args.velocity_extension != "none":
            Vn = extend_velocity(
                Vn,
                phi,
                grid,
                min(grid.hx, grid.hy),
                method=args.velocity_extension,
                band_factor=args.extension_band,
            )

        if args.corner_cap_radius > 0.0:
            dx = np.minimum(grid.X2d, cfg.Lx - grid.X2d)
            dy = np.minimum(grid.Y2d, cfg.Ly - grid.Y2d)
            corner = (
                np.sqrt(dx * dx + dy * dy)
                <= args.corner_cap_radius
            )
            if args.corner_cap_value > 0.0:
                Vn = np.where(
                    corner,
                    np.clip(
                        Vn,
                        -args.corner_cap_value,
                        args.corner_cap_value,
                    ),
                    Vn,
                )
            else:
                Vn = np.where(corner, 0.0, Vn)

        vmax = float(np.max(np.abs(Vn[iface])))
        dt = args.dt_frac * min(grid.hx, grid.hy) / max(vmax, 1e-14)
        if args.dt_max > 0.0:
            dt = min(dt, args.dt_max)

        print(
            f"  area {area_now:.8f} -> {target_frac:.8f}  "
            f"penalty={-args.area_penalty*(area_now-target_frac):+.4e}  "
            f"mu={mu_term:+.4e}"
        )
        print(
            f"  max|Vn|={vmax:.4e}  dt={dt:.4e}  "
            f"lambda={lam:.9e}"
        )

        phi_raw = hj_step(
            phi,
            Vn,
            dt,
            grid,
            scheme="upwind",
        )
        phi_raw = reinitialize_pde(
            phi_raw,
            grid,
            n_steps=args.reinit_steps,
            dt_tau=0.3 * min(grid.hx, grid.hy),
        )
        inside_hj = chi_on_hj_grid(phi_raw, cfg) > 0.5
        n_components = int(label(inside_hj)[1])
        if n_components > 1:
            print(
                f"  [warn] hard phase has {n_components} "
                "connected components (possible spurious island)"
            )
        project_shift = 0.0
        if step == args.steps and args.final_project:
            phi_raw, project_shift = shift_phi_to_area(
                phi_raw, grid, quad, cfg, target_area
            )

        material_new = phi_gl_to_material(
            interp_to_gl(phi_raw, grid, quad),
            cfg,
            quad,
            R=cfg.R,
        )
        chi_new = material_new.chi.detach().cpu().numpy()
        chi_old = material.chi.detach().cpu().numpy()
        dlam_pred = float(
            np.sum(
                W_np
                * (
                    dEdchi * S_gl
                    - lam * (cfg.rho_in - cfg.rho_out) * U_gl
                )
                * (chi_new - chi_old)
            )
        )
        print(
            f"  area after HJ {material_new.area_fraction:.8f}"
            f"  project={project_shift:+.3e}"
        )
        if args.area_multiplier_gain > 0.0:
            mu_area = float(mu_area) + args.area_multiplier_gain * (
                area_now - target_frac
            )
            print(
                f"  updated area multiplier mu={mu_area:+.6e}"
            )
        if (
            abs(material_new.area_fraction - target_frac)
            > abs(area_now - target_frac) + 1e-10
        ):
            print(
                "  [warn] area moved away from target; increase "
                "--area-penalty or use --final-project"
            )
        print(f"  first-order predicted dlambda={dlam_pred:+.6e}")

        callback = None
        if not args.no_plot_every_outer:
            snap_dir = os.path.join(
                args.out, "snapshots", f"step_{step:02d}"
            )

            def on_outer(
                k,
                ux,
                uy,
                lam_k,
                loss_k,
                _dir=snap_dir,
            ):
                plot_uv_snapshot(
                    quad,
                    ux,
                    uy,
                    k,
                    lam_k,
                    loss_k,
                    os.path.join(_dir, f"uv_k{k:03d}.png"),
                )

            callback = on_outer

        eigen = run_inverse_power(
            nets, quad, material_new, cfg, callback=callback
        )
        lam_new = float(eigen.lam)
        retried = any(
            bool(h.get("retried", 0.0))
            for h in eigen.history
        )
        if retried:
            print("  per-outer rescue was used in this step")

        print(
            f"  lambda {lam:.9e} -> {lam_new:.9e} "
            f"(d={lam_new-lam:+.4e})"
        )

        rec = {
            "step": step,
            "lambda_before": lam,
            "lambda_after": lam_new,
            "dlambda": lam_new - lam,
            "dlambda_pred": dlam_pred,
            "area_before": area_now,
            "area_after": material_new.area_fraction,
            "area_target": target_frac,
            "rho_in": cfg.rho_in,
            "rho_out": cfg.rho_out,
            "dt": dt,
            "vmax": vmax,
            "penalty": -args.area_penalty * (area_now - target_frac),
            "mu_area": (
                float(mu_area) if mu_area is not None else 0.0
            ),
            "area_multiplier_gain": args.area_multiplier_gain,
            "project_shift": project_shift,
            "converged": bool(eigen.converged),
            "last_rel_change": (
                float(eigen.history[-1]["rel_change"])
                if eigen.history
                else float("nan")
            ),
            "retried": retried,
            "components": n_components,
            "velocity_extension": args.velocity_extension,
            "extension_band": args.extension_band,
        }
        records.append(rec)

        save_results(
            os.path.join(args.out, f"step_{step:02d}.pt"),
            cfg,
            quad,
            material_new,
            eigen,
            nets=nets,
        )
        chi_new_hj = chi_on_hj_grid(phi_raw, cfg)
        rho_hj = (
            (1.0 - chi_new_hj) * cfg.rho_out
            + chi_new_hj * cfg.rho_in
        )
        _save_design(
            os.path.join(args.out, f"design_{step:02d}.png"),
            grid,
            phi,
            phi_raw,
            S_hj,
            U_hj,
            B_stiff,
            B_mass,
            Vn,
            rho_hj,
            lam,
            lam_new,
            material_new.area_fraction,
            penalty,
            cfg,
        )
        plot_eigenfunction(
            quad,
            eigen,
            cfg,
            os.path.join(args.out, f"eigen_{step:02d}.png"),
        )

        phi = phi_raw
        material = material_new
        lam = lam_new

        with open(
            os.path.join(args.out, "history.json"),
            "w",
            encoding="utf-8",
        ) as fh:
            json.dump(records, fh, indent=2)
        if step % 5 == 0 and step != last_step:
            _plot_history(
                os.path.join(args.out, "lambda_history.png"),
                records,
                records[0]["lambda_before"],
                target_frac,
            )

    _plot_history(
        os.path.join(args.out, "lambda_history.png"),
        records,
        records[0]["lambda_before"],
        target_frac,
    )
    print("\nAlternating HJ finished.")
    print(
        f"lambda: {records[0]['lambda_before']:.9e} -> {lam:.9e}"
    )
    print(
        f"area: {records[0]['area_before']:.8f} -> "
        f"{material.area_fraction:.8f} (target {target_frac:.8f})"
    )


if __name__ == "__main__":
    main()
