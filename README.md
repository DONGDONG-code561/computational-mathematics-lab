# Computational Mathematics Lab

A course inspired Python project about a practical question: how do we know a numerical algorithm produced a result we can trust? It compares matrix factorizations, iterative eigensolvers, scalar root finding, and low rank approximations using numerical checks and reproducible experiments.

[中文说明](README.zh-CN.md) · [Methods and complexity](METHODS.md) · [Reference metrics](results/metrics.json)

![Four experiments on QR stability, power iteration, Newton residuals, and truncated SVD](results/experiments.png)

## Findings from seed 42

| Experiment | Measured result |
| --- | --- |
| Gram–Schmidt stability | At target condition number $10^8$, classical and modified Gram–Schmidt had orthogonality errors of $2.5\times10^{-2}$ and $4.0\times10^{-9}$, respectively. Both reconstructed the matrix to near machine precision. |
| Symmetric QR eigenvalue iteration | On one $8\times8$ matrix, the unshifted and Wilkinson shifted methods needed 93 and 14 iterations. Both agreed with NumPy's reference eigenvalues to within $8\times10^{-15}$ in absolute error. |
| Newton root finding | Starting at −4 for $e^x-\tan(x)=0$, Newton's method took 4 updates to reach a residual of $1.2\times10^{-13}$. |
| Truncated SVD | Rank 8 used about 16.8% as many stored scalars as the original synthetic image and reached 1.23% relative Frobenius error. |

The iteration counts describe these matrices. Numerical libraries and hardware can change the floating point results. The SVD storage estimate counts scalars and excludes file format overhead.

## Run and test

The reference results were generated with Python 3.10. The workflow checks Python 3.10 and 3.12. The experiments generate their own inputs and require no downloaded datasets.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py --seed 42 --output artifacts
python -m unittest discover -s tests -v
```

Open `artifacts/experiments.png` for the plots and `artifacts/metrics.json` for full results, including dependency versions. `numerics.py` contains the numerical routines and `run_experiments.py` generates the figures and metrics. Tests check reconstruction, orthogonality, similarity, eigenpair residuals, and solver stopping behavior.

## Course context

This project takes its topics from the MMAT5320 Computational Mathematics course. The repository contains a new Python implementation, synthetic experiments, and their validation. NumPy supplies the library QR and eigensolver references, the factorization kernel inside QR iteration, and SVD. All published images are produced by the experiment script.
