"""Build the Stage 6 ablation table (markdown) from `facevae evaluate` JSON files.
Usage: python scripts/ablation_table.py label=path.json [label=path.json ...]"""
import json
import sys


def row(label, r):
    rec = r["recon"]
    af = r.get("attribute_fidelity")
    fs = r.get("flip_sweeps")
    names = [k for k in (af or {}) if k != "joint_accuracy"]
    ba = " / ".join(f"{af[n]['balanced_accuracy']:.2f}" for n in names) if af else "–"
    flip = " / ".join(f"{fs[n]['flip_success']:.2f}" for n in names) if fs else "–"
    unint = " / ".join(f"{fs[n]['unintended_change']:.2f}" for n in names) if fs else "–"
    return (f"| {label} | {r['fid']:.1f} | {rec['mse_pixel_posterior_mean']:.5f} | {rec['recon_nll'] + rec['kl']:.0f} | "
            f"{ba} | {af['joint_accuracy']:.2f} | {flip} | {unint} | " if af else
            f"| {label} | {r['fid']:.1f} | {rec['mse_pixel_posterior_mean']:.5f} | {rec['recon_nll'] + rec['kl']:.0f} | "
            f"– | – | – | – | ") + f"{r['params_generator'] / 1e6:.2f} | {1000 * r['seconds_per_image']:.2f} |"


print("| model | FID ↓ | recon MSE ↓ | −ELBO (β=1 terms) ↓ | attr bal. acc (S/E/Y) ↑ | joint acc ↑ | "
      "flip success (S/E/Y) ↑ | unintended (S/E/Y) ↓ | params (M) | ms/img |")
print("|---|---|---|---|---|---|---|---|---|---|")
for arg in sys.argv[1:]:
    label, path = arg.rsplit("=", 1)
    print(row(label, json.load(open(path))))
