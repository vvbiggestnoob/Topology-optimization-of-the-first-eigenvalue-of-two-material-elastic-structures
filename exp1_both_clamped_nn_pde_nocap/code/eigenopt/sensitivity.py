from __future__ import annotations

import numpy as np
import torch

from .config import Config
from .networks import DisplacementNets
from .quadrature import Quadrature


def load_result(path: str):
    data = torch.load(path, weights_only=False)
    if "net_state" not in data:
        raise ValueError(
            "init_result.pt has no 'net_state'. Re-run step6 with the "
            "updated save_results."
        )
    cfg_dict = dict(data["config"])
    # Current inner budget: 100 Adam + 200 L-BFGS.
    cfg_dict["inner_min_epochs"] = 100
    cfg_dict["outer_min"] = max(
        int(cfg_dict.get("outer_min", 5)), 5
    )
    cfg = Config(**cfg_dict)
    nets = DisplacementNets(cfg).to(
        dtype=cfg.torch_dtype(), device=cfg.torch_device()
    )
    if cfg.use_lora:
        nets.enable_lora(
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            last_n=cfg.lora_last_layers,
        )
    missing, unexpected = nets.load_state_dict(
        data["net_state"], strict=False
    )
    bad_missing = [k for k in missing if "lora_" not in k]
    bad_unexpected = [
        k for k in unexpected if "lora_" not in k
    ]
    if bad_missing or bad_unexpected:
        raise ValueError(
            "network state does not match the model: "
            f"missing={bad_missing}, unexpected={bad_unexpected}"
        )
    nets.eval()
    return data, cfg, nets


def m_normalization_scale(
    nets: DisplacementNets,
    quad: Quadrature,
    cfg: Config,
    rho_m: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Scale such that m(scale*u, scale*u) = 1 at the GL points."""
    with torch.no_grad():
        ux, uy, _ = nets(quad.X, quad.Y)
    if rho_m is None:
        rho_m = torch.ones_like(quad.W)
    m = torch.sum(quad.W * rho_m * (ux * ux + uy * uy))
    scale = 1.0 / torch.sqrt(m)
    return float(scale), ux * scale, uy * scale


def unit_E_energy_density(
    nets: DisplacementNets,
    X: np.ndarray,
    Y: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """S(u) = (A_{E=1} e(u)) : e(u) at arbitrary points."""
    xt = torch.tensor(
        X, dtype=cfg.torch_dtype(), device=cfg.torch_device()
    )
    yt = torch.tensor(
        Y, dtype=cfg.torch_dtype(), device=cfg.torch_device()
    )
    xy = torch.stack([xt, yt], dim=1).requires_grad_(True)

    x = xy[:, 0]
    h = x * (cfg.Lx - x)
    ux = h * nets.net_ux(xy).squeeze(-1)
    uy = h * nets.net_uy(xy).squeeze(-1)

    ones = torch.ones_like(ux)
    gux = torch.autograd.grad(
        ux, xy, grad_outputs=ones, create_graph=False, retain_graph=True
    )[0]
    guy = torch.autograd.grad(
        uy, xy, grad_outputs=ones, create_graph=False, retain_graph=True
    )[0]

    exx = gux[:, 0]
    exy = gux[:, 1]
    eyx = guy[:, 0]
    eyy = guy[:, 1]
    gxy = exy + eyx

    c = 1.0 / (1.0 - cfg.nu * cfg.nu)
    sxx = c * (exx + cfg.nu * eyy)
    syy = c * (cfg.nu * exx + eyy)
    sxy = gxy / (2.0 * (1.0 + cfg.nu))

    S = sxx * exx + syy * eyy + sxy * gxy
    return S.detach().cpu().numpy()


def area_preserving_mu(
    S: np.ndarray,
    phi: np.ndarray,
    grid,
    dE_dchi: float,
    interface_factor: float = 1.5,
) -> tuple[float, np.ndarray]:
    """mu so that the interface average of Vn is zero.

    With chi = H_eps(phi) the inside indicator,

        dlambda/dchi = dE_dchi * S(u),
        Vn = -dE_dchi*S + mu.

    Vn > 0 shrinks the inside phase.  The interface average of Vn is
    zero when mu = dE_dchi * mean_Gamma(S).
    """
    width = interface_factor * min(grid.hx, grid.hy)
    mask = np.abs(phi) <= width
    if not np.any(mask):
        raise RuntimeError("no interface points found for mu estimate")
    mean_S = float(np.mean(S[mask]))
    return dE_dchi * mean_S, mask


def level_set_velocity(
    S: np.ndarray, mu: float, dE_dchi: float
) -> np.ndarray:
    """Shape-derivative velocity Vn = -dE_dchi*S + mu."""
    return -dE_dchi * S + mu
