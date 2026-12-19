# VAEsThatMakesFaces: Energy-Guided Adaptive VAE (staged)

PyTorch research code for controllable 64 × 64 face generation. The work goes in stages:
baseline VAE → β-VAE → conditional VAE → latent energy model + Langevin → routing,
attribute dependencies, uncertainty → evaluation. See [docs/plan.md](docs/plan.md).

**Current state:** see [PROJECT_STATE.md](PROJECT_STATE.md). Lessons in Spanish: [docs/lecciones/](docs/lecciones/).

## Setup (Windows, CPU)

Tested with Python 3.11.9 and PyTorch 2.9.1+cpu. No CUDA GPU on this PC.

```powershell
cd C:\Users\juand\Downloads\VAEsThatMakesFaces
python -m pip install -e ".[dev]"     # optional; tests also run without install
python -m pytest -q                   # fast suite, about 20 s on CPU
```

Without install, set `$env:PYTHONPATH="src"` and use `python -m facevae.cli ...`.

## Commands

```powershell
python -m facevae.cli env
python -m facevae.cli make-synthetic --out artifacts/synthetic --n 256        # test fixture, not faces
python -m facevae.cli validate-manifest artifacts/synthetic/manifest.csv
python -m facevae.cli train --config configs/smoke_synthetic.yaml             # bounded: train.max_steps
python -m facevae.cli train --config configs/smoke_synthetic.yaml --set train.max_steps=400 --resume <run>/checkpoint.pt
python -m facevae.cli sample <run>/checkpoint.pt --n 64 --out artifacts/samples.png
python -m facevae.cli reconstruct <run>/checkpoint.pt --split val --out artifacts/recon.png
```

Real data (after the files exist, see [docs/research_notes.md](docs/research_notes.md)):

```powershell
python -m facevae.cli prepare-celebahq --hq-dir <CelebA-HQ images> --src-template "{idx}.jpg" `
  --mapping <CelebA-HQ-to-CelebA-mapping.txt> --celeba-attrs <list_attr_celeba.txt> `
  --identities <identity_CelebA.txt> --out data/celebahq64
python -m facevae.cli validate-manifest data/celebahq64/manifest.csv
python -m facevae.cli train --config configs/baseline.yaml
```

## Layout

`src/facevae/` (data, models, losses, training, sampling, evaluation, cli) · `tests/` · `configs/` ·
`docs/` (requirements, plan, decisions, evidence, research notes, lessons) · `artifacts/` and `data/` (local, git-ignored).

## Checkpoints

Schema v1 ([checkpoint.py](src/facevae/training/checkpoint.py)): model, optimizer, config, step, epoch,
batch-in-epoch, torch/python/CUDA RNG states, manifest SHA-256. Loaded with `weights_only=True`.
Resume refuses a different model/loss config or a different manifest. Resume is exact on CPU (tested).

## Demo
`scripts/demo.sh [seed]` draws new faces, label control and reconstructions with the saved seed-0 models (about 30 s on CPU).
It writes PNGs to `artifacts/demo/` and opens them. It needs the trained runs in `artifacts/runs/` (not in Git; see `docs/RESULTS.md`).
