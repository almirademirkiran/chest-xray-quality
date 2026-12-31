"""Basit baseline: Laplacian varyansı (ağ yok, tek eşik).

Fikir: bulanık görüntüde keskin ayrıntı azalır, Laplacian varyansı düşer.
Bozulma skoru = -var(Laplacian). Eşik, doğrulama kümesinde (referans + bulanık)
macro-F1'i en yüksek yapan değerdir. Bozulmalar ve seed'ler cxr_quality.ipynb ile aynıdır.

Kullanım: python baseline_laplacian.py pneumoniamnist_64.npz
Gerekli: numpy, pillow
"""
import io
import sys

import numpy as np
from PIL import Image, ImageFilter


def blur(img, sigma, rng):
    return np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=sigma)))


def noise(img, std, rng):
    out = img.astype(np.float32) + rng.normal(0, std * 255, img.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def jpeg(img, quality, rng):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.array(Image.open(buf))


CORRUPTIONS = {
    "blur": (blur, [0.5, 1.0, 1.5, 2.0]),
    "noise": (noise, [0.02, 0.05, 0.08, 0.12]),
    "jpeg": (jpeg, [75, 50, 25, 10]),
}


def corrupt(images, kinds, seed, level=None):
    rng = np.random.default_rng(seed)
    assigned = rng.permutation(np.resize(np.array(kinds), len(images)))
    out = []
    for img, kind in zip(images, assigned):
        fn, levels = CORRUPTIONS[kind]
        value = levels[level] if level is not None else levels[rng.integers(len(levels))]
        out.append(fn(img, value, rng))
    return np.stack(out)


def score(x):
    x = x.astype(np.float64) / 255.0
    lap = (x[:, :-2, 1:-1] + x[:, 2:, 1:-1] + x[:, 1:-1, :-2] + x[:, 1:-1, 2:]
           - 4 * x[:, 1:-1, 1:-1])
    return -lap.var(axis=(1, 2))


def macro_f1(y, p):
    f = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def auc(ref, deg):
    r = np.sort(ref)
    below = np.searchsorted(r, deg, side="left")
    ties = np.searchsorted(r, deg, side="right") - below
    return float(np.mean(below + 0.5 * ties) / len(r))


def best_threshold(y, s):
    u = np.unique(s)
    cand = (u[:-1] + u[1:]) / 2
    f1s = np.array([macro_f1(y, (s > t).astype(int)) for t in cand])
    best = np.flatnonzero(f1s == f1s.max())
    return cand[best[len(best) // 2]]


def main(path):
    data = np.load(path)
    val_x, test_x = data["val_images"], data["test_images"]
    ref = score(test_x)
    y_test = np.r_[np.zeros(len(ref)), np.ones(len(test_x))].astype(int)

    results = {}
    for seed in (42, 123, 2024):
        xva = np.concatenate([val_x, corrupt(val_x, ["blur"], [seed, 2])])
        yva = np.r_[np.zeros(len(val_x)), np.ones(len(val_x))].astype(int)
        thr = best_threshold(yva, score(xva))
        for k_id, (kind, (_, levels)) in enumerate(CORRUPTIONS.items()):
            sets = [(str(v), corrupt(test_x, [kind], [999, k_id, i], level=i))
                    for i, v in enumerate(levels)]
            sets.append(("all", corrupt(test_x, [kind], [999, k_id, 100])))
            for level, x in sets:
                deg = score(x)
                pred = (np.r_[ref, deg] > thr).astype(int)
                results.setdefault((kind, level), []).append(
                    (auc(ref, deg), macro_f1(y_test, pred),
                     float(np.mean(deg > thr)), float(np.mean(ref > thr))))

    print("corruption,level,auc,auc_std,macro_f1,recall,recall_std,false_alarm")
    for (kind, level), rows in results.items():
        a = np.array(rows)
        m, s = a.mean(0), a.std(0, ddof=1)
        print(f"{kind},{level},{m[0]:.3f},{s[0]:.3f},{m[1]:.3f},{m[2]:.3f},{s[2]:.3f},{m[3]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pneumoniamnist_64.npz")
