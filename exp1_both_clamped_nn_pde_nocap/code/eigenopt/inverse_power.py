from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .config import Config
from .inner_solver import solve_inner
from .material import MaterialState
from .mechanics import curvature_ratio
from .networks import DisplacementNets
from .quadrature import Quadrature


@dataclass
class EigenResult:
    lam: float
    ux: torch.Tensor
    uy: torch.Tensor
    history: List[Dict[str, float]] = field(default_factory=list)
    converged: bool = False


def initialize_target(
    nets: DisplacementNets,
    quad: Quadrature,
    cfg: Config,
    rho_m: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random network output times h(x), normalized in the M-norm."""
    with torch.no_grad():
        ux, uy, _ = nets(quad.X, quad.Y)
    if rho_m is None:
        rho_m = torch.ones_like(quad.W)
    m = torch.sum(quad.W * rho_m * (ux * ux + uy * uy))
    scale = torch.sqrt(m)
    return (ux / scale).detach(), (uy / scale).detach()


def run_inverse_power(
    nets: DisplacementNets,
    quad: Quadrature,
    material: MaterialState,
    cfg: Config,
    callback: Optional[
        Callable[[int, torch.Tensor, torch.Tensor, float, float], None]
    ] = None,
    trainable_params: Optional[
        Sequence[torch.nn.Parameter]
    ] = None,
) -> EigenResult:
    """Outer inverse power iteration.

    For a fixed material E:
      1. solve K v = M u_prev through the energy loss (inner solver);
      2. lambda = a(v,v) / m(v,v);
      3. u_new = v / sqrt(m(v,v))   (M-normalization);
      4. repeat until |Delta lambda| / lambda < tol.
    """
    rho_m = getattr(material, "rho_m", None)
    ux_prev, uy_prev = initialize_target(nets, quad, cfg, rho_m)
    history: List[Dict[str, float]] = []
    lam_prev: float | None = None
    ratio_prev: float | None = None
    result: EigenResult | None = None

    n_outer = max(cfg.outer_max, cfg.outer_min)
    for k in range(n_outer):
        state_before = {
            key: value.detach().clone()
            for key, value in nets.state_dict().items()
        }
        inner = solve_inner(
            nets,
            quad,
            material.E,
            ux_prev,
            uy_prev,
            cfg,
            tag=f"k={k}",
            rho_m=rho_m,
            trainable_params=trainable_params,
        )

        m_self = inner.m_self
        lam = float((inner.a / m_self).detach())
        rel_now = (
            abs(lam - lam_prev) / abs(lam)
            if lam_prev is not None
            else float("inf")
        )

        ratio = None
        guard_on = (
            cfg.ratio_guard > 0.0
            or cfg.ratio_jump > 0.0
            or cfg.ratio_retry_rel > 0.0
        )
        if guard_on:
            ratio = float(
                curvature_ratio(
                    nets, quad, cfg, create_graph=False
                ).detach()
            )
        retried = False
        bad = False
        if (
            ratio is not None
            and k > 0
            and ratio_prev is not None
        ):
            if (
                cfg.ratio_jump > 0.0
                and ratio > cfg.ratio_jump * ratio_prev
            ):
                bad = True
            if (
                cfg.ratio_guard > 0.0
                and ratio > cfg.ratio_guard
            ):
                bad = True
        if (
            k > 0
            and cfg.ratio_retry_rel > 0.0
            and rel_now > cfg.ratio_retry_rel
        ):
            bad = True
        if bad:
            print(
                f"[outer {k}] bad inverse-power iterate: "
                f"R={ratio:.3e} (previous {ratio_prev:.3e}), "
                f"rel={rel_now:.2e}; restoring k-1 and retrying "
                f"this iterate with "
                f"reg_alpha={cfg.ratio_retry_alpha:.1e}"
            )
            nets.load_state_dict(state_before)
            old_reg = cfg.reg_alpha
            cfg.reg_alpha = cfg.ratio_retry_alpha
            try:
                inner_retry = solve_inner(
                    nets,
                    quad,
                    material.E,
                    ux_prev,
                    uy_prev,
                    cfg,
                    tag=f"k={k}-retry",
                    rho_m=rho_m,
                    trainable_params=trainable_params,
                )
                m_retry = inner_retry.m_self
                lam_retry = float(
                    (inner_retry.a / m_retry).detach()
                )
                ratio_retry = float(
                    curvature_ratio(
                        nets, quad, cfg, create_graph=False
                    ).detach()
                )
                rel_retry = (
                    abs(lam_retry - lam_prev) / abs(lam_retry)
                    if lam_prev is not None
                    else float("inf")
                )
            finally:
                cfg.reg_alpha = old_reg
            retry_bad = False
            if cfg.ratio_jump > 0.0 and (
                ratio_retry > cfg.ratio_jump * ratio_prev
            ):
                retry_bad = True
            if cfg.ratio_guard > 0.0 and (
                ratio_retry > cfg.ratio_guard
            ):
                retry_bad = True
            if (
                k > 0
                and cfg.ratio_retry_rel > 0.0
                and rel_retry > cfg.ratio_retry_rel
            ):
                retry_bad = True
            if retry_bad:
                print(
                    f"[outer {k}] retry still bad "
                    f"(R={ratio_retry:.3e}, rel={rel_retry:.2e}); "
                    f"restoring k-1"
                )
                nets.load_state_dict(state_before)
                break
            print(
                f"[outer {k}] retry accepted: "
                f"lambda={lam_retry:.9e}  R={ratio_retry:.3e}  "
                f"rel={rel_retry:.2e}"
            )
            inner = inner_retry
            m_self = m_retry
            lam = lam_retry
            ratio = ratio_retry
            retried = True

        # Do not let a regularized rescue lower the reference ratio:
        # otherwise the next normal iterate looks like a huge jump and
        # triggers another rescue, step after step.
        if ratio is not None and not retried:
            ratio_prev = ratio

        scale = torch.sqrt(m_self)
        ux_norm = (inner.ux / scale).detach()
        uy_norm = (inner.uy / scale).detach()

        rel = (
            abs(lam - lam_prev) / abs(lam)
            if lam_prev is not None
            else float("inf")
        )
        history.append(
            {
                "k": float(k),
                "lambda": lam,
                "rel_change": rel,
                "loss": inner.final_loss,
                "epochs": float(inner.epochs_run),
                "stopped_early": float(inner.stopped_early),
                "retried": float(retried),
            }
        )
        print(
            f"[outer {k}] lambda={lam:.12e}  rel_change={rel:.3e}  "
            f"loss={inner.final_loss:.6e}  "
            f"adam_epochs={inner.epochs_run}"
        )
        if callback is not None:
            callback(k, ux_norm, uy_norm, lam, inner.final_loss)

        result = EigenResult(
            lam=lam,
            ux=ux_norm,
            uy=uy_norm,
            history=history,
            converged=False,
        )
        ux_prev, uy_prev = ux_norm, uy_norm
        lam_prev = lam

        if rel < cfg.tol and k + 1 >= cfg.outer_min:
            result.converged = True
            print(
                f"[outer {k}] converged: rel_change={rel:.3e} "
                f"< tol={cfg.tol:.1e}"
            )
            break

    if result is None:
        raise RuntimeError("outer_max must be at least 1")
    return result
