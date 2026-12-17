"""Checkpoint schema v1. Loaded with weights_only=True (no arbitrary pickle code).

Exact-resume boundary: data order is a pure function of (seed, epoch), so we
store epoch + batch index inside the epoch and recreate the permutation.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch

SCHEMA_VERSION = 1


def save_checkpoint(path, *, model, optimizer, config: dict, global_step: int, epoch: int,
                    batch_in_epoch: int, manifest_sha256: str, extra: dict | None = None) -> Path:
    state = {
        "schema_version": SCHEMA_VERSION,
        "model_class": type(model).__name__,
        "config": config,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": global_step,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "manifest_sha256": manifest_sha256,
        "rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "extra": extra or {},
    }
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic on the same volume
    return path


def load_checkpoint(path, map_location="cpu") -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=True)
    if ck.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema {ck.get('schema_version')} (expected {SCHEMA_VERSION})")
    return ck


def check_compatible(ck: dict, config: dict, manifest_sha256: str) -> None:
    for sec in ("model", "loss"):
        if ck["config"][sec] != config[sec]:
            raise ValueError(f"checkpoint {sec} config differs: {ck['config'][sec]} vs {config[sec]}")
    if ck["manifest_sha256"] != manifest_sha256:
        raise ValueError("checkpoint was trained on a different manifest (sha256 mismatch)")


def restore_rng(ck: dict) -> None:
    torch.set_rng_state(ck["rng"]["torch"])
    random.setstate(ck["rng"]["python"])
    if ck["rng"]["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
