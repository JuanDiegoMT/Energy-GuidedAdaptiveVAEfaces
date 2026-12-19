"""Demo: draw faces with the saved models and write labelled PNGs (titles in Spanish).

1_caras_nuevas.png     the same 8 faces at both levels: coarse (EBM, 64 numbers) and with detail (two levels)
2_control.png          same noise, one label off / on: Smiling, Eyeglasses, Young
3_reconstruccion.png   real test faces and their reconstructions
Usage: scripts/demo.sh [seed]"""
import argparse
import subprocess
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_pil_image

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.protocol import cascade_prior, generate

SIZE, LABEL, TITLE = 128, 250, 44


def font(size):
    """System sans font (Pillow's built-in font has no accents); built-in font if fontconfig is missing."""
    try:
        f = subprocess.run(["fc-match", "-f", "%{file}", "sans:lang=es"], capture_output=True, text=True, check=True).stdout
        return ImageFont.truetype(f, size)
    except (OSError, subprocess.CalledProcessError):
        return ImageFont.load_default(size)


def sheet(title, rows, path):
    """rows = [(label, images [N,3,64,64])]"""
    n = max(len(x) for _, x in rows)
    im = Image.new("RGB", (LABEL + n * SIZE, TITLE + len(rows) * SIZE), "white")
    d = ImageDraw.Draw(im)
    d.text((12, 10), title, fill="black", font=font(22))
    for r, (label, xs) in enumerate(rows):
        d.multiline_text((12, TITLE + r * SIZE + 40), label, fill="black", font=font(17), spacing=4)
        for c, x in enumerate(xs):
            tile = to_pil_image(x.clamp(0, 1)).resize((SIZE, SIZE), Image.Resampling.BICUBIC)
            im.paste(tile, (LABEL + c * SIZE, TITLE + r * SIZE))
    im.save(path)
    print(f"  guardado: {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("spatial", "fine", "base", "base_prior"):
        p.add_argument(a)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="artifacts/demo")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, ck = _load_model(a.spatial)
    base, _ = _load_model(a.base)
    d = ck["config"]["data"]
    names = d["attributes"]
    g = torch.Generator().manual_seed(a.seed)
    prior = cascade_prior(a.fine, a.base, a.base_prior, steps=50, seed=a.seed)

    def draw(y):  # same noise for every call with the same number of faces
        z = torch.randn(len(y), model.latent_dim, generator=torch.Generator().manual_seed(a.seed))
        return generate(model, z, y, flow=prior)

    n = 8
    print("1/3 Caras nuevas (no existen)...", flush=True)
    t = time.time()
    y = torch.zeros(n, len(names))
    y[:, names.index("Young")] = 1
    y[::2, names.index("Smiling")] = 1
    fine = draw(y)
    sheet("Caras nuevas: el modelo las inventa a partir de ruido",
          [("Nivel 1: EBM\n(cara general)", prior.coarse), ("Nivel 2: dos niveles\n(con detalle)", fine)], out / "1_caras_nuevas.png")
    print(f"  {time.time() - t:.0f} s")

    print("2/3 Control de atributos...", flush=True)
    spanish, rows = {"Smiling": "sonrisa", "Eyeglasses": "gafas", "Young": "joven"}, []
    for k, name in enumerate(names):
        for v in (0, 1):
            yy = torch.zeros(n, len(names))
            yy[:, names.index("Young")] = 1
            yy[:, k] = v
            rows.append((("con " if v else "sin ") + spanish.get(name, name) if name != "Young" else ("joven" if v else "no joven"), draw(yy)))
    sheet("Control: mismo ruido, solo cambia una etiqueta", rows, out / "2_control.png")

    print("3/3 Reconstrucción de caras reales...", flush=True)
    ds = FaceDataset(d["manifest"], "test", names, cache=False)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    x, y = (torch.stack([ds[i][key] for i in idx]) for key in ("image", "attributes"))
    with torch.no_grad():
        old, new = (m.decode(m.encode(x, y)[0], y) for m in (base, model))
    sheet("Reconstrucción: comprimir una cara real y volver a dibujarla",
          [("Cara real (test)", x), ("Modelo de 64 números", old), ("Modelo 16×16", new)], out / "3_reconstruccion.png")


if __name__ == "__main__":
    main()
