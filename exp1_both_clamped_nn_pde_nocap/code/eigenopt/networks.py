from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class MLP(nn.Module):
    """Fully connected MLP: 2 -> width -> ... -> 1, tanh hidden layers."""

    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        layers = []
        in_dim = 2
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self.use_lora = False
        self.lora_rank = 0
        self.lora_scale = 1.0
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        self.lora_bias = nn.ParameterList()
        self.lora_map: list[int | None] = []

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        if not self.use_lora:
            return self.net(xy)

        h = xy
        lin_idx = 0
        for module in self.net:
            if isinstance(module, nn.Linear):
                h_in = h
                h = module(h)
                ai = (
                    self.lora_map[lin_idx]
                    if lin_idx < len(self.lora_map)
                    else None
                )
                if ai is not None:
                    # Delta W = B A, plus a trainable bias increment.
                    h = (
                        h
                        + self.lora_scale
                        * torch.matmul(
                            torch.matmul(
                                h_in, self.lora_A[ai].T
                            ),
                            self.lora_B[ai].T,
                        )
                        + self.lora_bias[ai]
                    )
                lin_idx += 1
            else:
                h = module(h)
        return h

    def enable_lora(
        self,
        rank: int = 1,
        alpha: float = 1.0,
        init_std: float = 1e-2,
        last_n: int | None = None,
    ) -> None:
        """Add rank-r adapters and freeze the original Linear layers.

        last_n:
          None or <=0 : adapters on all Linear layers;
          k > 0       : adapters only on the last k Linear layers.

        A ~ N(0, init_std^2), B = 0, bias = 0, so the forward map is
        unchanged at t=0, while B and bias get gradients immediately.
        """
        if self.use_lora:
            return
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        if not linears:
            raise RuntimeError("MLP has no Linear layers")

        n_lin = len(linears)
        if last_n is None or last_n <= 0 or last_n >= n_lin:
            selected = list(range(n_lin))
        else:
            selected = list(range(n_lin - last_n, n_lin))

        for linear in linears:
            for p in linear.parameters():
                p.requires_grad_(False)

        a_list = []
        b_list = []
        bias_list = []
        self.lora_map = [None] * n_lin
        for j, idx in enumerate(selected):
            linear = linears[idx]
            in_f = linear.in_features
            out_f = linear.out_features
            dev = linear.weight.device
            dt = linear.weight.dtype
            a_list.append(
                nn.Parameter(
                    torch.randn(
                        rank, in_f, device=dev, dtype=dt
                    )
                    * init_std
                )
            )
            b_list.append(
                nn.Parameter(
                    torch.zeros(
                        out_f, rank, device=dev, dtype=dt
                    )
                )
            )
            bias_list.append(
                nn.Parameter(
                    torch.zeros(out_f, device=dev, dtype=dt)
                )
            )
            self.lora_map[idx] = j

        self.lora_A = nn.ParameterList(a_list)
        self.lora_B = nn.ParameterList(b_list)
        self.lora_bias = nn.ParameterList(bias_list)
        self.lora_rank = rank
        self.lora_scale = alpha / rank
        self.use_lora = True

    def base_parameters(self):
        return list(self.net.parameters())

    def lora_parameters(self):
        return (
            list(self.lora_A)
            + list(self.lora_B)
            + list(self.lora_bias)
        )


class DisplacementNets(nn.Module):
    """Two independent displacement networks with the hard Dirichlet mask.

    u_x = h(x) N_x(x, y),   u_y = h(x) N_y(x, y),   h(x) = x (Lx - x).
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.Lx = float(cfg.Lx)
        self.net_ux = MLP(cfg.width, cfg.depth)
        self.net_uy = MLP(cfg.width, cfg.depth)
        self.apply(_init_weights)

    def forward(
        self, X: torch.Tensor, Y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # xy is a leaf tensor so autograd can differentiate u w.r.t. x and y.
        # h MUST be built from xy[:, 0], not from the separate X tensor:
        # otherwise autograd treats h as a constant and the strain misses the
        # h'(x) N term, which destroys coercivity of the energy form.
        xy = torch.stack([X, Y], dim=1).requires_grad_(True)
        x = xy[:, 0]
        h = x * (self.Lx - x)
        ux = h * self.net_ux(xy).squeeze(-1)
        uy = h * self.net_uy(xy).squeeze(-1)
        return ux, uy, xy

    def enable_lora(
        self,
        rank: int = 1,
        alpha: float = 1.0,
        last_n: int | None = None,
    ) -> None:
        self.net_ux.enable_lora(
            rank=rank, alpha=alpha, last_n=last_n
        )
        self.net_uy.enable_lora(
            rank=rank, alpha=alpha, last_n=last_n
        )

    def base_parameters(self):
        return (
            self.net_ux.base_parameters()
            + self.net_uy.base_parameters()
        )

    def lora_parameters(self):
        return (
            self.net_ux.lora_parameters()
            + self.net_uy.lora_parameters()
        )
