# Generalization of Lightweight Chest X-Ray Quality Classification to Unseen Image Corruptions

A small CNN separates reference PneumoniaMNIST radiographs from synthetically degraded ones and is tested on a corruption it never saw (JPEG).

## Reproduce

**Main results (Colab, T4 GPU):** open `cxr_quality.ipynb` and choose Run all. Data is downloaded automatically from the MedMNIST Zenodo record.

**Without Colab** (`pip install torch numpy pillow pandas scikit-learn matplotlib`):

```
python run_local.py --size 64 --extra     # Models A, B, C, D
python run_local.py --size 128            # Models A, B at 128x128
python baseline_laplacian.py pneumoniamnist_64.npz
python make_figures.py results_colab figures   # create the figures folder first
```

`run_local.py` stores data and outputs in `cxr_quality_project/` under the current folder. `pneumoniamnist_64.npz` is in its `data/` subfolder after the first run.

## Files

- `results_colab/`: saved results of the main Colab run (Models A and B).
- `results_local/`: baseline, follow-up models and 128x128 runs (Apple GPU).

Numbers can differ slightly between hardware and library versions.

## Main result (unseen JPEG, mean over 3 seeds)

| Method | ROC-AUC | Recall |
|---|---|---|
| Laplacian variance | 0.544 | 0.065 |
| Model A (blur) | 0.618 | 0.149 |
| Model B (blur + noise) | 0.655 | 0.115 |
| Model C (blur + noise + pixelation, exploratory) | 0.810 | 0.237 |

Model C was run on different hardware (Apple GPU), where A and B reached 0.632 and 0.644.

Data: [MedMNIST v2](https://medmnist.com/), PneumoniaMNIST.
