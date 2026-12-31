"""FEM-driven alternating HJ loop (no neural network).

This replaces the neural inverse-power inner solver of step13 by a
vectorized Q4 FEM eigensolve.  The outer HJ / area-penalty update is
unchanged.  The purpose is a fast reference run to see when lambda
saturates, not a replacement for the network pipeline.

Usage:
    python steps/step16_fem_loop.py --steps 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    label,
    map_coordinates,
)
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eigenopt.config import Config
from eigenopt.level_set_hj import (
    chi_on_hj_grid,
    hj_step,
    initial_phi_circle,
    make_hj_grid,
    reinitialize_pde,
)


def _q4_shape(xi: np.ndarray, eta: np.ndarray):
    """Q4 shape functions and local derivatives at point arrays."""
    N = 0.25 * np.stack(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        axis=1,
    )
    dN_dxi = 0.25 * np.stack(
        [
            -(1.0 - eta),
            (1.0 - eta),
            (1.0 + eta),
            -(1.0 + eta),
        ],
        axis=1,
    )
    dN_deta = 0.25 * np.stack(
        [
            -(1.0 - xi),
            -(1.0 + xi),
            (1.0 + xi),
            (1.0 - xi),
        ],
        axis=1,
    )
    return N, dN_dxi, dN_deta


class FEMOps:
    """Vectorized Q4 plane-stress assembly on a uniform mesh."""

    def __init__(self, cfg: Config, nx: int, ny: int, order: int = 4):
        self.cfg = cfg
        self.nx = int(nx)
        self.ny = int(ny)
        self.Lx = float(cfg.Lx)
        self.Ly = float(cfg.Ly)
        self.hx = self.Lx / self.nx
        self.hy = self.Ly / self.ny
        self.nnodes = (self.nx + 1) * (self.ny + 1)
        self.ndof = 2 * self.nnodes
        self.ne = self.nx * self.ny

        xi, w = np.polynomial.legendre.leggauss(order)
        XI, ETA = np.meshgrid(xi, xi, indexing="ij")
        WW = np.outer(w, w)
        self.xi = XI.ravel()
        self.eta = ETA.ravel()
        self.wq = (0.25 * self.hx * self.hy) * WW.ravel()

        N, dN_dxi, dN_deta = _q4_shape(self.xi, self.eta)
        dNdx = dN_dxi * (2.0 / self.hx)
        dNdy = dN_deta * (2.0 / self.hy)

        B = np.zeros((16, 3, 8))
        for k in range(4):
            B[:, 0, 2 * k] = dNdx[:, k]
            B[:, 1, 2 * k + 1] = dNdy[:, k]
            B[:, 2, 2 * k] = dNdy[:, k]
            B[:, 2, 2 * k + 1] = dNdx[:, k]

        nu = float(cfg.nu)
        D0 = np.array(
            [
                [1.0, nu, 0.0],
                [nu, 1.0, 0.0],
                [0.0, 0.0, 0.5 * (1.0 - nu)],
            ]
        ) / (1.0 - nu * nu)

        # P[q] = w_q B_q^T D0 B_q, same for every element.
        self.P = np.zeros((16, 8, 8))
        for q in range(16):
            self.P[q] = self.wq[q] * (B[q].T @ D0 @ B[q])

        Nmat = np.zeros((16, 2, 8))
        for k in range(4):
            Nmat[:, 0, 2 * k] = N[:, k]
            Nmat[:, 1, 2 * k + 1] = N[:, k]
        R = np.zeros((16, 8, 8))
        for q in range(16):
            R[q] = self.wq[q] * (Nmat[q].T @ Nmat[q])
        self.M0 = R.sum(axis=0)

        # element node and dof indices
        i = np.repeat(np.arange(self.nx), self.ny)
        j = np.tile(np.arange(self.ny), self.nx)
        self.elem_i = i
        self.elem_j = j
        n0 = j * (self.nx + 1) + i
        n1 = n0 + 1
        n2 = n0 + (self.nx + 1) + 1
        n3 = n0 + (self.nx + 1)
        nodes = np.stack([n0, n1, n2, n3], axis=1)

        dofs = np.empty((self.ne, 8), dtype=np.int64)
        dofs[:, 0::2] = 2 * nodes
        dofs[:, 1::2] = 2 * nodes + 1
        self.dofs = dofs
        self.rows = np.repeat(dofs[:, :, None], 8, axis=2).ravel()
        self.cols = np.repeat(dofs[:, None, :], 8, axis=1).ravel()

        # Gauss point coordinates for every element: (ne, 16)
        self.gx = (
            (i[:, None] + 0.5) * self.hx
            + 0.5 * self.hx * self.xi[None, :]
        )
        self.gy = (
            (j[:, None] + 0.5) * self.hy
            + 0.5 * self.hy * self.eta[None, :]
        )

        # Dirichlet: both vertical edges, all dofs.
        fixed_nodes = set()
        for jj in range(self.ny + 1):
            fixed_nodes.add(jj * (self.nx + 1))
            fixed_nodes.add(jj * (self.nx + 1) + self.nx)
        fixed_dofs = []
        for n in fixed_nodes:
            fixed_dofs.extend([2 * n, 2 * n + 1])
        self.fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=np.int64)
        self.free = np.setdiff1d(
            np.arange(self.ndof), self.fixed_dofs
        )

        # Mass matrix is constant because rho_in = rho_out = 1.
        m_vals = np.tile(self.M0.ravel(), self.ne)
        self.M = coo_matrix(
            (m_vals, (self.rows, self.cols)),
            shape=(self.ndof, self.ndof),
        ).tocsr()
        self.Mff = self.M[self.free][:, self.free]

    def interp_phi(self, phi: np.ndarray, grid, x, y):
        """Bilinear interpolation from the uniform HJ grid."""
        u = (x - grid.x[0]) / grid.hx
        v = (y - grid.y[0]) / grid.hy
        i0 = np.floor(u).astype(np.int64)
        j0 = np.floor(v).astype(np.int64)
        i0 = np.clip(i0, 0, grid.nx - 1)
        j0 = np.clip(j0, 0, grid.ny - 1)
        tx = u - i0
        ty = v - j0
        p = phi
        return (
            (1.0 - tx) * (1.0 - ty) * p[i0, j0]
            + tx * (1.0 - ty) * p[i0 + 1, j0]
            + (1.0 - tx) * ty * p[i0, j0 + 1]
            + tx * ty * p[i0 + 1, j0 + 1]
        )

    def assemble(self, phi: np.ndarray, grid):
        """Assemble K and the smooth area from phi on the HJ grid."""
        cfg = self.cfg
        phi_g = self.interp_phi(phi, grid, self.gx, self.gy)
        chi = 1.0 / (1.0 + np.exp(-phi_g / cfg.eps))
        E = (1.0 - chi) * cfg.E2 + chi * cfg.E1
        K_e = np.einsum("eq,qab->eab", E, self.P)
        K = coo_matrix(
            (K_e.ravel(), (self.rows, self.cols)),
            shape=(self.ndof, self.ndof),
        ).tocsr()
        area = float(np.sum(chi * self.wq[None, :]))
        return K, area

    def solve(self, K):
        Kff = K[self.free][:, self.free]
        vals, vecs = eigsh(
            Kff,
            k=1,
            M=self.Mff,
            sigma=0.0,
            which="LM",
        )
        lam = float(np.real(vals[0]))
        u = np.zeros(self.ndof)
        u[self.free] = np.real(vecs[:, 0])
        return lam, u

    def eval_on_hj(self, u: np.ndarray, grid):
        """Evaluate S = A e:e (unit E) and U = |u|^2 on HJ points."""
        cfg = self.cfg
        x = grid.X2d.ravel()
        y = grid.Y2d.ravel()
        i = np.clip(
            np.floor(x / self.hx).astype(np.int64), 0, self.nx - 1
        )
        j = np.clip(
            np.floor(y / self.hy).astype(np.int64), 0, self.ny - 1
        )
        xi = 2.0 * (x - i * self.hx) / self.hx - 1.0
        eta = 2.0 * (y - j * self.hy) / self.hy - 1.0

        N, dN_dxi, dN_deta = _q4_shape(xi, eta)
        dNdx = dN_dxi * (2.0 / self.hx)
        dNdy = dN_deta * (2.0 / self.hy)

        n0 = j * (self.nx + 1) + i
        n1 = n0 + 1
        n2 = n0 + (self.nx + 1) + 1
        n3 = n0 + (self.nx + 1)
        nodes = np.stack([n0, n1, n2, n3], axis=1)

        ux_n = u[2 * nodes]
        uy_n = u[2 * nodes + 1]

        ux = np.sum(N * ux_n, axis=1)
        uy = np.sum(N * uy_n, axis=1)
        ux_x = np.sum(dNdx * ux_n, axis=1)
        ux_y = np.sum(dNdy * ux_n, axis=1)
        uy_x = np.sum(dNdx * uy_n, axis=1)
        uy_y = np.sum(dNdy * uy_n, axis=1)

        exx = ux_x
        eyy = uy_y
        gxy = ux_y + uy_x
        nu = float(cfg.nu)
        S = (
            exx * exx
            + eyy * eyy
            + 2.0 * nu * exx * eyy
            + 0.5 * (1.0 - nu) * gxy * gxy
        ) / (1.0 - nu * nu)
        U = ux * ux + uy * uy

        shape = grid.X2d.shape
        return S.reshape(shape), U.reshape(shape)


def extend_velocity(
    Vn: np.ndarray,
    phi: np.ndarray,
    grid,
    hmin: float,
    method: str = "nearest",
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FEM-driven HJ loop for a fast saturation test"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--target-area", type=float, default=0.20)
    parser.add_argument("--area-penalty", type=float, default=10.0)
    parser.add_argument("--dt-frac", type=float, default=0.25)
    parser.add_argument("--dt-max", type=float, default=2.0)
    parser.add_argument("--reinit-steps", type=int, default=10)
    parser.add_argument("--nx-fem", type=int, default=80)
    parser.add_argument("--ny-fem", type=int, default=52)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--nx-hj", type=int, default=100)
    parser.add_argument("--ny-hj", type=int, default=64)
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument(
        "--velocity-extension",
        choices=["none", "nearest", "pde"],
        default="none",
        help="interface velocity extension method",
    )
    parser.add_argument(
        "--extension-band",
        type=float,
        default=2.0,
        help="half-width of the interface band in units of hmin",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="save phi/chi npz every N steps",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "steps_output", "fem_loop"),
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    cfg = Config()
    cfg.hard_inside = True
    cfg.rho_in = 1.0
    cfg.rho_out = 1.0

    grid = make_hj_grid(cfg, nx=args.nx_hj, ny=args.ny_hj)
    fem = FEMOps(cfg, args.nx_fem, args.ny_fem, order=args.order)

    dEdchi = cfg.E1 - cfg.E2
    target_frac = float(args.target_area)
    kappa = float(args.area_penalty)
    hmin = min(grid.hx, grid.hy)

    phi = initial_phi_circle(grid, cfg)
    chi_old = chi_on_hj_grid(phi, cfg)

    print("=" * 72)
    print("FEM-driven HJ loop")
    print("=" * 72)
    print(
        f"FEM {args.nx_fem}x{args.ny_fem} Q4, order {args.order}, "
        f"dofs={fem.ndof}"
    )
    print(
        f"HJ {args.nx_hj}x{args.ny_hj}, h={grid.hx:.6f}, "
        f"target={target_frac:.4f}, kappa={kappa:.3f}, "
        f"dt-frac={args.dt_frac:.3f}, "
        f"vel-ext={args.velocity_extension} "
        f"(band={args.extension_band:g}h)"
    )

    records = []
    t_start = time.time()
    for step in range(1, args.steps + 1):
        t0 = time.time()
        K, area = fem.assemble(phi, grid)
        lam, u = fem.solve(K)
        S, U = fem.eval_on_hj(u, grid)

        B = dEdchi * S - lam * (cfg.rho_in - cfg.rho_out) * U
        area_now = area / (cfg.Lx * cfg.Ly)
        penalty = -kappa * (area_now - target_frac)
        Vn = B + penalty

        Vn = extend_velocity(
            Vn,
            phi,
            grid,
            hmin,
            method=args.velocity_extension,
            band_factor=args.extension_band,
        )

        iface = np.abs(phi) <= 1.5 * hmin
        vmax = float(np.max(np.abs(Vn[iface])))
        dt = args.dt_frac * hmin / max(vmax, 1e-14)
        if args.dt_max > 0.0:
            dt = min(dt, args.dt_max)

        phi_raw = hj_step(phi, Vn, dt, grid, scheme="upwind")
        phi = reinitialize_pde(
            phi_raw,
            grid,
            n_steps=args.reinit_steps,
            dt_tau=0.3 * hmin,
        )

        chi_new = chi_on_hj_grid(phi, cfg)
        rms_dchi = float(np.sqrt(np.mean((chi_new - chi_old) ** 2)))
        chi_old = chi_new
        n_comp = int(label(chi_new > 0.5)[1])

        rec = {
            "step": step,
            "lambda": lam,
            "area": area_now,
            "penalty": penalty,
            "dt": dt,
            "vmax": vmax,
            "rms_dchi": rms_dchi,
            "components": n_comp,
            "seconds": time.time() - t0,
        }
        records.append(rec)

        if step % args.print_every == 0 or step == 1:
            print(
                f"{step:4d}  lam={lam:.10f}  area={area_now:.8f}  "
                f"dt={dt:.4f}  vmax={vmax:.4e}  "
                f"rms_dchi={rms_dchi:.2e}  comp={n_comp}  "
                f"({rec['seconds']:.2f}s)"
            )

        if step % args.save_every == 0 or step == args.steps:
            with open(
                os.path.join(args.out, "history.json"), "w",
                encoding="utf-8",
            ) as fh:
                json.dump(records, fh, indent=1)
            np.savez(
                os.path.join(args.out, f"phi_{step:04d}.npz"),
                X2d=grid.X2d,
                Y2d=grid.Y2d,
                phi=phi,
                chi=chi_new,
            )

    with open(
        os.path.join(args.out, "history.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(records, fh, indent=1)

    lams = [r["lambda"] for r in records]
    print("=" * 72)
    print(
        f"done: {args.steps} steps in {time.time()-t_start:.1f}s, "
        f"lambda {lams[0]:.8f} -> {lams[-1]:.8f}"
    )
    print(f"output: {args.out}")


if __name__ == "__main__":
    main()
