"""One line per evaluation JSON. Usage: python scripts/summarize_eval.py <json...>"""
import json
import sys
from pathlib import Path

for f in sys.argv[1:]:
    d = json.load(open(f))
    s = d["flip_sweeps"]
    print(f"{Path(f).stem:36s} FID {d['fid']:6.1f} joint {d['attribute_fidelity']['joint_accuracy']:.3f} flip/unintended",
          " ".join(f"{k[:4]} {v['flip_success']:.2f}/{v['unintended_change']:.2f}" for k, v in s.items()),
          "acc", d.get("mala_accept"), f"s/img {d['seconds_per_image']:.4f}")
