"""Muon optimizer (Jordan et al. 2024; Moonlight arXiv 2502.16982).

SGD-momentum on 2D params, updates orthogonalized by a quintic
Newton-Schulz iteration (coeffs 3.4445, -4.7750, 2.0315; 5 steps).
Embedding / head / 1-D params stay on AdamW (per the reference design).
Moonlight's shape fix: scale the orthogonalized update by
0.2 * sqrt(max(A, B)) so update RMS lands in the AdamW band.

Purpose in this project: more fitness signal per eval step -> faster
evolution iterations (cheap screening stays trustworthy at fewer
steps) and faster ontogeny per wall-minute.
"""
from __future__ import annotations

import math

import torch


def zeropower_via_newtonschulz5(G, steps: int = 5, eps: float = 1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 weight_decay=0.1, ns_steps=5):
        super().__init__(list(params), dict(lr=lr, momentum=momentum,
                                            nesterov=nesterov,
                                            weight_decay=weight_decay,
                                            ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(g)
                buf = st["m"]
                buf.mul_(group["momentum"]).add_(g)
                u = g.add(buf, alpha=group["momentum"]) \
                    if group["nesterov"] else buf
                if p.ndim != 2:
                    # fall back to scaled SGD for non-2D (shouldn't happen;
                    # 1-D params are routed to AdamW by make_optimizer)
                    u = u / (u.norm() + 1e-7)
                else:
                    u = zeropower_via_newtonschulz5(u, group["ns_steps"])
                    u = u * (0.2 * math.sqrt(max(p.size(0), p.size(1))))
                if group["weight_decay"] > 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u, alpha=-group["lr"])
        return loss


def make_optimizer(model, kind: str = "adamw", lr: float = 3e-3):
    """kind='muon': Muon for 2D hidden params, AdamW for embed/head/1D."""
    if kind != "muon":
        return torch.optim.AdamW(model.parameters(), lr=lr,
                                 weight_decay=0.01)
    hidden, io_params = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and not (name.startswith("embed.")
                                or name.startswith("head.")):
            hidden.append(p)
        else:
            io_params.append(p)
    groups = []
    if hidden:
        groups.append({"params": hidden})
    opt = Muon(groups, lr=0.02, weight_decay=0.1)
    if io_params:
        adam = torch.optim.AdamW(io_params, lr=lr, weight_decay=0.01)
        return HybridOptimizer(opt, adam)
    return opt


class HybridOptimizer:
    """Steps Muon (hidden 2D) and AdamW (embed/head/1-D) together."""

    def __init__(self, muon_opt, adam_opt):
        self.muon = muon_opt
        self.adam = adam_opt

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none)
        self.adam.zero_grad(set_to_none)

    def step(self):
        self.muon.step()
        self.adam.step()

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adam.param_groups
