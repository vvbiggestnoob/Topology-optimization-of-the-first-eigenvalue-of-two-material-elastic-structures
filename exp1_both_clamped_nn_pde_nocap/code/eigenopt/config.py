from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class Config:
    """Central configuration for the initialization stage.

    Geometry, material, quadrature, network and optimizer parameters all live
    here.  The design field is the soft-material indicator
    ``chi = H_eps(phi)`` with ``E = (1-chi)*E1 + chi*E2``.
    """

    # geometry
    Lx: float = 2.5
    Ly: float = 1.6
    cx: float = 1.25
    cy: float = 0.8

    # Initial design: a centered circle of radius R (default 0.3).
    # area_fraction is the target inside-phase fraction for the later HJ
    # area constraint: soft by default, hard when hard_inside=True.
    # It is NOT enforced during initialization.
    # If R is None, the circle radius is solved by bisection so that the
    # smoothed area fraction equals area_fraction.
    area_fraction: float = 0.20
    R: Optional[float] = 0.3

    # material
    E1: float = 1.0
    E2: float = 0.7
    nu: float = 0.3
    rho_m: float = 1.0
    rho_in: float = 1.0
    rho_out: float = 1.0
    eps: float = 0.05

    # Phase convention for the level set: phi > 0 is the "inside" phase.
    # False: inside is soft (E2), outside hard (E1)  [original setup].
    # True : inside is hard (E1), outside soft (E2)  [hard inclusion].
    hard_inside: bool = False

    # quadrature
    Nx: int = 64
    Ny: int = 64

    # network
    width: int = 64
    depth: int = 3

    # optional LoRA adapters for the alternating stage
    use_lora: bool = False
    lora_rank: int = 1
    lora_alpha: float = 1.0
    # 0 = all Linear layers; k > 0 = only the last k Linear layers
    lora_last_layers: int = 0

    # inner training
    lr: float = 5e-4
    epochs_adam: int = 2000
    use_lbfgs: bool = False
    lbfgs_max_iter: int = 50
    lbfgs_history: int = 50
    lbfgs_lr: float = 1.0
    log_every: int = 200

    # inner early stopping: stop Adam when the M-norm of the network
    # output changes by less than inner_tol for inner_patience checks.
    inner_early_stop: bool = True
    inner_check_every: int = 100
    inner_min_epochs: int = 100
    inner_tol: float = 1e-4
    inner_patience: int = 2

    # curvature-ratio regularization for the inner inverse-power solve:
    #   L_reg = reg_alpha * a(u,u) * Lx^2 *
    #           sum(W |Delta u|^2) / sum(W |grad u|^2)
    # A smooth physical mode has a moderate ratio; a high-frequency
    # quadrature artifact has a huge ratio.  0 disables.
    reg_alpha: float = 0.0

    # per-outer curvature guard: an inverse-power iterate is rejected
    # when its curvature ratio jumps by more than ratio_jump times the
    # previous accepted ratio, or exceeds the absolute ratio_guard.
    # Both 0 disable the guard.
    ratio_guard: float = 0.0
    ratio_jump: float = 0.0

    # regularization used only for the per-outer rescue retry
    ratio_retry_alpha: float = 0.0

    # also treat an outer iterate as bad when its inverse-power
    # rel_change exceeds this value (0 disables)
    ratio_retry_rel: float = 0.0

    # outer inverse power
    outer_max: int = 10
    outer_min: int = 5
    tol: float = 1e-5

    # runtime
    seed: int = 0
    dtype: str = "float64"
    device: str = "auto"

    # output
    out_dir: str = "outputs"
    plot: bool = True
    # save ux/uy snapshots after each outer inverse-power iteration
    plot_every_outer: bool = False

    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32

    def torch_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def area(self) -> float:
        return self.Lx * self.Ly

    def E_inside(self) -> float:
        """Young's modulus of the phase where phi > 0."""
        return self.E1 if self.hard_inside else self.E2

    def E_outside(self) -> float:
        """Young's modulus of the phase where phi < 0."""
        return self.E2 if self.hard_inside else self.E1

    def dE_dchi(self) -> float:
        """dE/dchi for chi = H_eps(phi), the inside indicator."""
        return self.E_inside() - self.E_outside()

    def geometric_radius(self) -> float:
        """Radius of a circle whose geometric area fraction is area_fraction."""
        if self.R is not None:
            return float(self.R)
        return math.sqrt(self.area_fraction * self.area() / math.pi)
