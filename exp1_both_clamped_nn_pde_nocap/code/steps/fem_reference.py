from __future__ import annotations

import argparse
import math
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
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


def gauss_rule(order: int):
    xi, w = np.polynomial.legendre.leggauss(order)
    return xi, w


def shape_q4(xi: float, eta: float):
    N = 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ]
    )
    dN_dxi = 0.25 * np.array(
        [
            -(1.0 - eta),
            (1.0 - eta),
            (1.0 + eta),
            -(1.0 + eta),
        ]
    )
    dN_deta = 0.25 * np.array(
        [
            -(1.0 - xi),
            -(1.0 + xi),
            (1.0 + xi),
            (1.0 - xi),
        ]
    )
    return N, dN_dxi, dN_deta


def element_matrices(
    xc: float,
    yc: float,
    hx: float,
    hy: float,
    cfg: dict,
    xi: np.ndarray,
    w: np.ndarray,
    phi_eval=None,
):
    Ke = np.zeros((8, 8))
    Me = np.zeros((8, 8))
    area_chi = 0.0
    detJ = 0.25 * hx * hy

    for a in range(len(xi)):
        for b in range(len(xi)):
            N, dN_dxi, dN_deta = shape_q4(xi[a], xi[b])
            dNdx = dN_dxi * (2.0 / hx)
            dNdy = dN_deta * (2.0 / hy)

            B = np.zeros((3, 8))
            for k in range(4):
                B[0, 2 * k] = dNdx[k]
                B[1, 2 * k + 1] = dNdy[k]
                B[2, 2 * k] = dNdy[k]
                B[2, 2 * k + 1] = dNdx[k]

            x = xc + 0.5 * hx * xi[a]
            y = yc + 0.5 * hy * xi[b]
            if phi_eval is None:
                phi = cfg["R"] - math.hypot(
                    x - cfg["cx"], y - cfg["cy"]
                )
            else:
                phi = float(phi_eval(x, y))
            chi = 1.0 / (1.0 + math.exp(-phi / cfg["eps"]))
            if cfg.get("hard_inside", False):
                E = (1.0 - chi) * cfg["E2"] + chi * cfg["E1"]
            else:
                E = (1.0 - chi) * cfg["E1"] + chi * cfg["E2"]
            rho_val = (
                (1.0 - chi) * cfg.get("rho_out", 1.0)
                + chi * cfg.get("rho_in", 1.0)
            )
            c = E / (1.0 - cfg["nu"] ** 2)
            D = c * np.array(
                [
                    [1.0, cfg["nu"], 0.0],
                    [cfg["nu"], 1.0, 0.0],
                    [0.0, 0.0, 0.5 * (1.0 - cfg["nu"])],
                ]
            )

            weight = detJ * w[a] * w[b]
            Ke += B.T @ D @ B * weight
            Nmat = np.zeros((2, 8))
            for k in range(4):
                Nmat[0, 2 * k] = N[k]
                Nmat[1, 2 * k + 1] = N[k]
            Me += Nmat.T @ Nmat * rho_val * weight
            area_chi += chi * weight

    return Ke, Me, area_chi


def assemble(cfg: dict, nx: int, ny: int, order: int, phi_eval=None):
    xi, w = gauss_rule(order)
    hx = cfg["Lx"] / nx
    hy = cfg["Ly"] / ny
    nnodes = (nx + 1) * (ny + 1)
    ndof = 2 * nnodes

    rows_k, cols_k, vals_k = [], [], []
    rows_m, cols_m, vals_m = [], [], []
    area_chi = 0.0

    def node_id(i: int, j: int) -> int:
        return j * (nx + 1) + i

    for j in range(ny):
        for i in range(nx):
            xc = (i + 0.5) * hx
            yc = (j + 0.5) * hy
            nodes = [
                node_id(i, j),
                node_id(i + 1, j),
                node_id(i + 1, j + 1),
                node_id(i, j + 1),
            ]
            dofs = []
            for n in nodes:
                dofs.extend([2 * n, 2 * n + 1])

            Ke, Me, ae = element_matrices(
                xc, yc, hx, hy, cfg, xi, w, phi_eval=phi_eval
            )
            area_chi += ae
            for a in range(8):
                for b in range(8):
                    rows_k.append(dofs[a])
                    cols_k.append(dofs[b])
                    vals_k.append(Ke[a, b])
                    rows_m.append(dofs[a])
                    cols_m.append(dofs[b])
                    vals_m.append(Me[a, b])

    K = coo_matrix((vals_k, (rows_k, cols_k)), shape=(ndof, ndof)).tocsr()
    M = coo_matrix((vals_m, (rows_m, cols_m)), shape=(ndof, ndof)).tocsr()
    return K, M, area_chi, nnodes, hx, hy


def solve_fem(K, M, nx: int, ny: int):
    fixed_nodes = []
    for j in range(ny + 1):
        fixed_nodes.append(j * (nx + 1))
        fixed_nodes.append(j * (nx + 1) + nx)
    fixed_nodes = sorted(set(fixed_nodes))
    fixed_dofs = []
    for n in fixed_nodes:
        fixed_dofs.extend([2 * n, 2 * n + 1])
    fixed_dofs = np.array(sorted(set(fixed_dofs)), dtype=int)
    free = np.setdiff1d(np.arange(K.shape[0]), fixed_dofs)

    Kff = K[free][:, free]
    Mff = M[free][:, free]
    try:
        vals, vecs = eigsh(
            Kff, k=1, M=Mff, sigma=0.0, which="LM"
        )
    except Exception as exc:
        print("eigsh with sigma=0 failed:", exc)
        vals, vecs = eigsh(Kff, k=1, M=Mff, which="SM")

    lam = float(np.real(vals[0]))
    u_red = np.real(vecs[:, 0])
    u = np.zeros(K.shape[0])
    u[free] = u_red
    return lam, u


def eval_fe_at_points(
    u: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    nx: int,
    ny: int,
    Lx: float,
    Ly: float,
):
    hx = Lx / nx
    hy = Ly / ny
    ux = np.zeros_like(X)
    uy = np.zeros_like(Y)

    for q, (x, y) in enumerate(zip(X, Y)):
        i = min(int(x / hx), nx - 1)
        j = min(int(y / hy), ny - 1)
        xi = 2.0 * (x - i * hx) / hx - 1.0
        eta = 2.0 * (y - j * hy) / hy - 1.0
        N, _, _ = shape_q4(xi, eta)
        nodes = [
            j * (nx + 1) + i,
            j * (nx + 1) + i + 1,
            (j + 1) * (nx + 1) + i + 1,
            (j + 1) * (nx + 1) + i,
        ]
        for k in range(4):
            ux[q] += N[k] * u[2 * nodes[k]]
            uy[q] += N[k] * u[2 * nodes[k] + 1]
    return ux, uy


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FEM reference vs saved network eigenfunction"
    )
    parser.add_argument(
        "--result",
        default=os.path.join(ROOT, "steps_output", "full", "init_result.pt"),
        help="path to init_result.pt",
    )
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny", type=int, default=52)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument(
        "--phi-npz",
        default=None,
        help="optional npz with HJ grid X2d, Y2d and a phi field",
    )
    parser.add_argument(
        "--phi-key",
        default="phi_after",
        help="key of the phi field inside --phi-npz",
    )
    parser.add_argument(
        "--hard-inside",
        action="store_true",
        help="phi>0 is hard (E1), phi<0 is soft (E2)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "steps_output", "fem_compare"),
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = torch.load(args.result, weights_only=False)
    cfg = data["config"]
    if args.hard_inside:
        cfg["hard_inside"] = True
    X = data["quad"]["X"].numpy()
    Y = data["quad"]["Y"].numpy()
    W = data["quad"]["W"].numpy()
    ux_net = data["eigen"]["ux"].numpy()
    uy_net = data["eigen"]["uy"].numpy()
    lam_net = float(data["eigen"]["lambda"])
    Nx = int(cfg["Nx"])
    Ny = int(cfg["Ny"])

    print("=" * 72)
    print("FEM reference vs saved network eigenfunction")
    print("=" * 72)
    print(f"network result: {args.result}")
    print(f"network lambda: {lam_net:.12e}")
    print(f"FEM mesh: {args.nx} x {args.ny}, Gauss order {args.order}")

    phi_eval = None
    if args.phi_npz is not None:
        phi_data = np.load(args.phi_npz)
        Xg = phi_data["X2d"]
        Yg = phi_data["Y2d"]
        phi_g = phi_data[args.phi_key]
        interp_phi = RegularGridInterpolator(
            (Xg[:, 0], Yg[0, :]),
            phi_g,
            bounds_error=False,
            fill_value=None,
        )
        phi_eval = lambda x, y: interp_phi((x, y))
        print(
            f"phi source: {args.phi_npz}['{args.phi_key}'], "
            f"range [{phi_g.min():.6e}, {phi_g.max():.6e}]"
        )

    K, M, area_chi, nnodes, hx, hy = assemble(
        cfg, args.nx, args.ny, args.order, phi_eval=phi_eval
    )
    print(f"nodes: {nnodes}, dofs: {2 * nnodes}")
    print(
        f"FEM inside area fraction: "
        f"{area_chi / (cfg['Lx'] * cfg['Ly']):.12f}"
    )

    lam_fe, u_fe = solve_fem(K, M, args.nx, args.ny)
    print(f"FEM lambda: {lam_fe:.12e}")
    print(
        f"relative eigenvalue error: "
        f"{abs(lam_fe - lam_net) / lam_fe:.6e}"
    )

    ux_fe, uy_fe = eval_fe_at_points(
        u_fe, X, Y, args.nx, args.ny, cfg["Lx"], cfg["Ly"]
    )

    denom = float(np.sum(W * (ux_net * ux_net + uy_net * uy_net)))
    numer = float(np.sum(W * (ux_fe * ux_net + uy_fe * uy_net)))
    scale = numer / denom
    ux_n = scale * ux_net
    uy_n = scale * uy_net

    err_vec = float(
        np.sqrt(np.sum(W * ((ux_fe - ux_n) ** 2 + (uy_fe - uy_n) ** 2)))
    )
    ref_vec = float(
        np.sqrt(np.sum(W * (ux_fe * ux_fe + uy_fe * uy_fe)))
    )
    rel_mode = err_vec / ref_vec

    err_x = float(
        np.sqrt(np.sum(W * (ux_fe - ux_n) ** 2))
        / np.sqrt(np.sum(W * ux_fe * ux_fe))
    )
    err_y = float(
        np.sqrt(np.sum(W * (uy_fe - uy_n) ** 2))
        / np.sqrt(np.sum(W * uy_fe * uy_fe))
    )

    print(f"optimal scale (network -> FEM): {scale:.6e}")
    print(f"relative mode error (M-norm): {rel_mode:.6e}")
    print(f"relative ux error: {err_x:.6e}")
    print(f"relative uy error: {err_y:.6e}")

    # plot fields at the saved GL points
    X2 = X.reshape(Nx, Ny)
    Y2 = Y.reshape(Nx, Ny)
    Ux_fe2 = ux_fe.reshape(Nx, Ny)
    Uy_fe2 = uy_fe.reshape(Nx, Ny)
    Ux_n2 = ux_n.reshape(Nx, Ny)
    Uy_n2 = uy_n.reshape(Nx, Ny)
    Dx2 = (ux_fe - ux_n).reshape(Nx, Ny)
    Dy2 = (uy_fe - uy_n).reshape(Nx, Ny)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    def sym_levels(*arrays):
        vmax = max(float(np.max(np.abs(a))) for a in arrays)
        vmax = max(vmax, 1e-14)
        return np.linspace(-vmax, vmax, 61)

    for row, (fe, net, diff, name) in enumerate(
        [
            (Ux_fe2, Ux_n2, Dx2, "u_x"),
            (Uy_fe2, Uy_n2, Dy2, "u_y"),
        ]
    ):
        levels = sym_levels(fe, net)
        for col, (Z, title) in enumerate(
            [
                (fe, f"FEM {name}"),
                (net, f"network {name}"),
                (diff, f"difference {name}"),
            ]
        ):
            ax = axes[row, col]
            if col < 2:
                cs = ax.contourf(X2, Y2, Z, levels=levels, cmap="RdBu_r")
            else:
                dlevels = sym_levels(diff)
                cs = ax.contourf(
                    X2, Y2, Z, levels=dlevels, cmap="RdBu_r"
                )
            fig.colorbar(cs, ax=ax, shrink=0.85)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(title)

    fig.suptitle(
        f"lambda_FEM={lam_fe:.6e}, lambda_net={lam_net:.6e}, "
        f"rel_lambda={abs(lam_fe - lam_net) / lam_fe:.3e}, "
        f"rel_mode={rel_mode:.3e}"
    )
    fig.tight_layout()
    fig_path = os.path.join(args.out, "comparison.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    report_path = os.path.join(args.out, "comparison.txt")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(f"result: {args.result}\n")
        fh.write(f"phi_npz: {args.phi_npz}\n")
        fh.write(f"phi_key: {args.phi_key}\n")
        fh.write(f"lambda_net: {lam_net:.12e}\n")
        fh.write(f"lambda_fem: {lam_fe:.12e}\n")
        fh.write(
            f"rel_lambda: {abs(lam_fe - lam_net) / lam_fe:.6e}\n"
        )
        fh.write(f"rel_mode: {rel_mode:.6e}\n")
        fh.write(f"rel_ux: {err_x:.6e}\n")
        fh.write(f"rel_uy: {err_y:.6e}\n")
        fh.write(f"scale: {scale:.6e}\n")
        fh.write(
            f"FEM area fraction: "
            f"{area_chi / (cfg['Lx'] * cfg['Ly']):.12f}\n"
        )

    print(f"saved figure: {fig_path}")
    print(f"saved report: {report_path}")


if __name__ == "__main__":
    main()
