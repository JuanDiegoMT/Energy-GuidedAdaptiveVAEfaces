"""Typed, strict configuration. Unknown keys are errors."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    manifest: str = ""
    attributes: list = field(default_factory=lambda: ["Smiling", "Eyeglasses", "Young"])
    batch_size: int = 32
    num_workers: int = 0
    train_limit: int | None = None  # use only the first N training rows (debug/overfit)
    val_limit: int | None = None
    oversample: dict = field(default_factory=dict)  # TRAIN only: {attribute: k} repeats positive rows k times
    cache_images: bool = False  # decode all images into RAM once (fast CPU training)


@dataclass
class ModelConfig:
    latent_dim: int = 64
    latent_grid: int = 0  # 0 = one vector; G = spatial latent [latent_dim/G^2, G, G], stored flat
    channels: list = field(default_factory=lambda: [32, 64, 128, 256])
    conditional: bool = False  # CVAE: y = data.attributes feeds encoder and decoder
    decoder: str = "plain"  # plain | routed (Stage 5A)
    n_experts: int = 4  # routed only
    expert_width: float = 0.5  # routed only: expert channels = round(channels * expert_width)
    dropout: float = 0.0  # decoder dropout (Stage 5C MC dropout)
    cond_every_layer: bool = False  # CVAE: also feed y to every decoder block


@dataclass
class LossConfig:
    beta: float = 1.0
    balance_weight: float = 0.0  # routed only: weight * E * sum_e mean_gate_e^2 (load balancing, ablated)
    obs_std: float = 0.1  # fixed std of the Gaussian observation model, pixels in [0,1]


@dataclass
class TrainConfig:
    max_steps: int = 0  # required, > 0: every run is bounded
    lr: float = 5e-4
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda
    log_every: int = 10
    ckpt_every: int = 500
    grad_clip: float | None = None


@dataclass
class Config:
    name: str = "run"
    output_dir: str = "artifacts/runs"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _build(cls, d: dict, where: str):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise ValueError(f"unknown config keys in {where or 'root'}: {sorted(unknown)}")
    kwargs = {}
    for k, v in d.items():
        sub = {DataConfig, ModelConfig, LossConfig, TrainConfig}
        t = type(getattr(cls(), k))
        kwargs[k] = _build(t, v, f"{where}.{k}".lstrip(".")) if t in sub else v
    return cls(**kwargs)


def parse_set(items: list[str]) -> dict:
    """--set a.b=value (value parsed as YAML)."""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out


def load_config(path, overrides: dict | None = None) -> Config:
    raw = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = _build(Config, _merge(raw, overrides or {}), "")
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    if cfg.train.max_steps <= 0:
        raise ValueError("train.max_steps must be > 0 (runs are always bounded)")
    if cfg.loss.beta < 0 or cfg.loss.obs_std <= 0:
        raise ValueError("loss.beta must be >= 0 and loss.obs_std > 0")
    if len(cfg.model.channels) != 4:
        raise ValueError("model.channels needs 4 entries")
    if cfg.model.latent_grid:
        from facevae.models.spatial import grid_channels
        grid_channels(cfg.model.latent_dim, cfg.model.latent_grid)
        if cfg.model.decoder != "plain" or cfg.model.dropout or cfg.model.cond_every_layer:
            raise ValueError("latent_grid supports only the plain decoder without dropout / cond_every_layer")
    if cfg.model.decoder not in ("plain", "routed"):
        raise ValueError("model.decoder must be plain or routed")
    if cfg.model.decoder == "routed" and cfg.model.n_experts < 1:
        raise ValueError("model.n_experts must be >= 1")
    if any(not isinstance(k, int) or k < 1 for k in cfg.data.oversample.values()):
        raise ValueError("data.oversample factors must be integers >= 1")
    if cfg.model.cond_every_layer and not cfg.model.conditional:
        raise ValueError("model.cond_every_layer needs model.conditional = true")
    if not 0 <= cfg.model.dropout < 1:
        raise ValueError("model.dropout must be in [0, 1)")
    if cfg.train.device not in ("auto", "cpu", "cuda"):
        raise ValueError("train.device must be auto, cpu or cuda")
