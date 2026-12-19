"""Loader for the multi-scale EBM. Training is `train_flow` with `kind: energy` (same data, optimizer and EMA)."""
from __future__ import annotations

import torch

from facevae.models.multiscale_energy import MultiscaleEnergy


def load_multiscale(path) -> tuple[MultiscaleEnergy, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"].get("kind", "velocity") != "energy":
        raise ValueError("this file holds a velocity net, not an energy")
    net = MultiscaleEnergy(ck["latent_dim"], ck["cond_dim"], ck["config"]["hidden"], ck["config"]["depth"],
                           ck.get("latent_grid", 0), ck["config"].get("attention", False),
                           bool(ck["config"].get("base_checkpoint")))
    net.load_state_dict(ck["velocity"])
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval(), ck
