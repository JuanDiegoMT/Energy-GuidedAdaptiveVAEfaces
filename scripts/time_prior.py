"""Seconds per training step of the spatial prior nets with attention (16 x 16 x 4 latent). Usage: python scripts/time_prior.py"""
import time

import torch

from facevae.models.flow import flow_matching_loss, make_field
from facevae.models.multiscale_energy import MultiscaleEnergy, denoising_loss

torch.set_num_threads(4)
for h, d, b in ((128, 4, 128), (192, 4, 128)):
    for nm, n, loss in (("energy", MultiscaleEnergy(1024, 3, h, d, 16, True), denoising_loss),
                        ("flow", make_field(1024, 3, h, d, 16, True), flow_matching_loss)):
        o = torch.optim.Adam(n.parameters())
        z, y = torch.randn(b, 1024), torch.zeros(b, 3)
        for i in range(8):
            if i == 2:
                t = time.time()
            v = loss(n, z, y, 0.1)
            o.zero_grad()
            v.backward()
            o.step()
        print(nm, "hidden", h, "depth", d, "batch", b, "params", sum(p.numel() for p in n.parameters()),
              "s/step", round((time.time() - t) / 6, 3), flush=True)
