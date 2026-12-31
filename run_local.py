"""cxr_quality_ek_deney.ipynb hücrelerini Colab olmadan (Apple GPU ya da CPU) çalıştırır.

Kullanım:
  python run_local.py --size 64 --extra     # Model A, B, C, D
  python run_local.py --size 128            # Model A, B (128x128)
Gerekli: torch, numpy, pillow, pandas, scikit-learn, matplotlib
"""
import argparse, json, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=64)
ap.add_argument("--extra", action="store_true", help="keşifsel Model C ve D")
args = ap.parse_args()

nb = json.loads((Path(__file__).parent / "cxr_quality_ek_deney.ipynb").read_text())
g = {"display": print, "__name__": "nb"}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    src = re.sub(r'^MODE = "\w+"', 'MODE = "full"', src, flags=re.M)
    src = re.sub(r"^USE_DRIVE = True", "USE_DRIVE = False", src, flags=re.M)
    src = src.replace("IMG_SIZE=64,                          #", f"IMG_SIZE={args.size},                          #")
    if "EXTRA = {" in src and not args.extra:
        continue
    # Apple GPU varsa onu kullan
    src = src.replace('DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
                      'DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")')
    exec(src, g)
