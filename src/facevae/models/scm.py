"""Stage 5B: binary structural causal model over attributes (optional module).

Each node v: v := 1[U_v < sigmoid(b_v + w_v . pa(v))], U_v ~ Uniform(0,1) independent.
do(v = a): replace v's equation by the constant a; descendants are re-sampled from their equations.
The graph is an ASSUMPTION given by the user. Fitting the equations from observational data identifies
do() effects only if the graph is right and there are no hidden confounders. Correlated face labels alone
do not identify causal effects.
"""
from __future__ import annotations

import torch


class BinarySCM:
    def __init__(self, nodes: list[str], parents: dict[str, list[str]]):
        self.nodes = list(nodes)
        self.parents = {v: list(parents.get(v, [])) for v in self.nodes}
        for v, ps in self.parents.items():
            for p in ps:
                if p not in self.nodes:
                    raise ValueError(f"unknown parent {p} of {v}")
        self.order = self._topo()
        self.params = {v: (torch.zeros(()), torch.zeros(len(self.parents[v]))) for v in self.nodes}

    def _topo(self) -> list[str]:
        order, seen, tmp = [], set(), set()

        def visit(v):
            if v in tmp:
                raise ValueError(f"graph has a cycle through {v}")
            if v not in seen:
                tmp.add(v)
                for p in self.parents[v]:
                    visit(p)
                tmp.discard(v)
                seen.add(v)
                order.append(v)
        for v in self.nodes:
            visit(v)
        return order

    def set_params(self, params: dict):
        for v, (b, w) in params.items():
            self.params[v] = (torch.as_tensor(float(b)), torch.as_tensor(w, dtype=torch.float32))
        return self

    def prob(self, v: str, data: torch.Tensor) -> torch.Tensor:
        b, w = self.params[v]
        idx = [self.nodes.index(p) for p in self.parents[v]]
        logit = b + (data[:, idx] @ w if idx else 0.0)
        return torch.sigmoid(torch.as_tensor(logit).expand(data.shape[0]))

    def fit(self, data: torch.Tensor, steps: int = 500, lr: float = 0.1):
        """Maximum likelihood per node (logistic regression on its parents). data [N, V] in node order, 0/1."""
        data = data.float()
        for v in self.nodes:
            idx = [self.nodes.index(p) for p in self.parents[v]]
            b = torch.zeros((), requires_grad=True)
            w = torch.zeros(len(idx), requires_grad=True)
            opt = torch.optim.Adam([b, w], lr=lr)
            x, t = data[:, idx], data[:, self.nodes.index(v)]
            for _ in range(steps):
                logit = b + (x @ w if idx else 0.0)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    torch.as_tensor(logit).expand(t.shape[0]), t)
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.params[v] = (b.detach(), w.detach())
        return self

    @torch.no_grad()
    def sample(self, n: int, do: dict | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        do = do or {}
        out = torch.zeros(n, len(self.nodes))
        for v in self.order:
            j = self.nodes.index(v)
            if v in do:
                out[:, j] = float(do[v])
            else:
                out[:, j] = (torch.rand(n, generator=generator) < self.prob(v, out)).float()
        return out
