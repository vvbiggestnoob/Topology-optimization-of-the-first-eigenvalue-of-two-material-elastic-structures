from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import torch

from .config import Config
from .mechanics import (
    curvature_ratio,
    energy_and_mass,
    mass_cross,
)
from .networks import DisplacementNets
from .quadrature import Quadrature


@dataclass
class InnerResult:
    """Output of one inner solve (network training for a fixed target)."""

    ux: torch.Tensor
    uy: torch.Tensor
    a: torch.Tensor
    m_self: torch.Tensor
    loss_history: List[float] = field(default_factory=list)
    final_loss: float = float("nan")
    epochs_run: int = 0
    stopped_early: bool = False


def solve_inner(
    nets: DisplacementNets,
    quad: Quadrature,
    E: torch.Tensor,
    ux_prev: torch.Tensor,
    uy_prev: torch.Tensor,
    cfg: Config,
    trainable_params: Optional[Sequence[torch.nn.Parameter]] = None,
    tag: str = "",
    rho_m: Optional[torch.Tensor] = None,
) -> InnerResult:
    """Minimize L_k(theta) = 1/2 a(u,u) - m(u, u_prev).

    The target (ux_prev, uy_prev) is detached: gradients do not propagate into
    the previous eigenfunction.  In the initialization stage all network
    parameters are trainable; later the LoRA module can pass only A, B.
    """
    if trainable_params is None:
        trainable_params = list(nets.parameters())
    trainable_params = list(trainable_params)

    ux_prev = ux_prev.detach()
    uy_prev = uy_prev.detach()

    def loss_and_forms():
        forms = energy_and_mass(
            nets, quad, E, cfg, create_graph=True, rho_m=rho_m
        )
        m_cross = mass_cross(
            forms.ux,
            forms.uy,
            ux_prev,
            uy_prev,
            quad.W,
            rho_m=rho_m,
        )
        loss = 0.5 * forms.a - m_cross
        if cfg.reg_alpha > 0.0:
            ratio = curvature_ratio(nets, quad, cfg)
            loss = loss + cfg.reg_alpha * forms.a * ratio
        return loss, forms

    optimizer = torch.optim.Adam(trainable_params, lr=cfg.lr)
    history: List[float] = []

    use_early = cfg.inner_early_stop and cfg.inner_check_every > 0
    ux_ref = uy_ref = None
    if use_early:
        with torch.no_grad():
            ux_ref, uy_ref, _ = nets(quad.X, quad.Y)
    bad_checks = 0
    epochs_run = max(cfg.epochs_adam, cfg.inner_min_epochs)
    stopped_early = False

    for epoch in range(epochs_run):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = loss_and_forms()
        loss.backward()
        optimizer.step()

        if use_early and epoch > 0 and epoch % cfg.inner_check_every == 0:
            with torch.no_grad():
                ux_chk, uy_chk, _ = nets(quad.X, quad.Y)
            du = torch.sum(
                quad.W
                * (
                    (ux_chk - ux_ref) ** 2
                    + (uy_chk - uy_ref) ** 2
                )
            )
            un = torch.sum(
                quad.W * (ux_chk * ux_chk + uy_chk * uy_chk)
            )
            rel_du = float(torch.sqrt(du / un))
            if rel_du < cfg.inner_tol:
                bad_checks += 1
            else:
                bad_checks = 0
            if (
                epoch + 1 >= cfg.inner_min_epochs
                and bad_checks >= cfg.inner_patience
            ):
                stopped_early = True
                epochs_run = epoch + 1
                print(
                    f"[inner {tag}] early stop at epoch {epochs_run} "
                    f"(rel_du={rel_du:.3e} < {cfg.inner_tol:.1e} "
                    f"x{cfg.inner_patience})"
                )
                break
            ux_ref, uy_ref = ux_chk, uy_chk

        if epoch % cfg.log_every == 0 or epoch == epochs_run - 1:
            val = float(loss.detach())
            history.append(val)
            print(f"[inner {tag}] epoch {epoch:5d}  loss={val:.6e}")

    if cfg.use_lbfgs:
        lbfgs = torch.optim.LBFGS(
            trainable_params,
            lr=cfg.lbfgs_lr,
            max_iter=cfg.lbfgs_max_iter,
            history_size=cfg.lbfgs_history,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            loss, _ = loss_and_forms()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            print(f"[inner {tag}] LBFGS finished")
        except Exception as exc:  # L-BFGS can fail its line search
            print(f"[inner {tag}] LBFGS failed: {exc}; keeping Adam result")

    # Final evaluation without building a parameter graph.
    with torch.enable_grad():
        forms = energy_and_mass(
            nets, quad, E, cfg, create_graph=False, rho_m=rho_m
        )
        m_cross = mass_cross(
            forms.ux,
            forms.uy,
            ux_prev,
            uy_prev,
            quad.W,
            rho_m=rho_m,
        )
        final = 0.5 * forms.a - m_cross
        if cfg.reg_alpha > 0.0:
            final = final + (
                cfg.reg_alpha
                * forms.a
                * curvature_ratio(nets, quad, cfg)
            )
        final_loss = float(final.detach())

    return InnerResult(
        ux=forms.ux.detach(),
        uy=forms.uy.detach(),
        a=forms.a.detach(),
        m_self=forms.m_self.detach(),
        loss_history=history,
        final_loss=final_loss,
        epochs_run=epochs_run,
        stopped_early=stopped_early,
    )
