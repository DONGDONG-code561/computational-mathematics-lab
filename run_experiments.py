"""Regenerate the computational mathematics reference results."""

import argparse
import json
from math import exp, cos, tan
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numerics import gram_schmidt, hessenberg, newton, power_iteration, qr_eigenvalues


def qr_stability(rng, ax):
    left, _ = np.linalg.qr(rng.normal(size=(60, 10)))
    right, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    rows = []
    for kappa in (1e2, 1e4, 1e6, 1e8, 1e10):
        a = (left * np.geomspace(1, 1 / kappa, 10)) @ right.T
        scores = {}
        for name, factor in {
            "Classical GS": gram_schmidt,
            "Modified GS": lambda x: gram_schmidt(x, modified=True),
            "Library QR": np.linalg.qr,
        }.items():
            q, r = factor(a)
            scores[name] = {
                "orthogonality_error": float(np.linalg.norm(q.T @ q - np.eye(10), ord="fro")),
                "relative_reconstruction_error": float(np.linalg.norm(a - q @ r) / np.linalg.norm(a)),
            }
        rows.append({"target_condition_number": kappa, "methods": scores})
    for name in rows[0]["methods"]:
        ax.loglog(
            [row["target_condition_number"] for row in rows],
            [row["methods"][name]["orthogonality_error"] for row in rows],
            "o-", label=name,
        )
    ax.set(title="QR factorization stability", xlabel="Target condition number", ylabel="Orthogonality error")
    ax.legend()
    return rows


def eigen_experiment(rng, ax):
    basis, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    spectrum = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0])
    a = (basis * spectrum) @ basis.T
    power = power_iteration(a, np.ones(len(a)))
    ax.semilogy(np.maximum(power.residuals, 1e-17), "o-", markersize=2)
    ax.set(title="Power iteration", xlabel="Updates", ylabel="Eigenpair residual norm")
    h, q = hessenberg(a)
    reference = np.linalg.eigvalsh(a)
    scores = {}
    for name, shifted in (("unshifted", False), ("wilkinson", True)):
        estimate = qr_eigenvalues(h, shifted=shifted)
        scores[name] = {
            "iterations": estimate.iterations,
            "converged": estimate.converged,
            "max_absolute_eigenvalue_error": float(np.max(np.abs(estimate.eigenvalues - reference))),
        }
    return {
        "power": {
            "iterations": len(power.residuals) - 1,
            "eigenvalue": power.eigenvalue,
            "residual": float(power.residuals[-1]),
            "converged": power.converged,
        },
        "hessenberg_relative_similarity_error": float(np.linalg.norm(h - q.T @ a @ q) / np.linalg.norm(a)),
        "qr": scores,
    }


def root_experiment(ax):
    result = newton(lambda x: exp(x) - tan(x), lambda x: exp(x) - 1 / cos(x) ** 2, -4.0)
    ax.semilogy(np.maximum(result.residuals, 1e-17), "o-")
    ax.set(title="Newton root finding", xlabel="Updates", ylabel="Absolute function residual")
    return {
        "initial_guess": -4.0, "root": result.root, "status": result.status,
        "iterations": len(result.residuals) - 1, "residual": float(result.residuals[-1]),
    }


def low_rank_experiment(ax):
    axis = np.linspace(-1, 1, 96)
    x, y = np.meshgrid(axis, axis)
    image = np.exp(-2 * (x**2 + y**2)) * (0.6 + 0.4 * np.cos(12 * (x + 0.6 * y**2) + 4 * x * y))
    u, singular, vh = np.linalg.svd(image, full_matrices=False)
    scores = []
    for rank in (1, 2, 3, 4, 6, 8, 12):
        reconstruction = (u[:, :rank] * singular[:rank]) @ vh[:rank]
        scores.append({
            "rank": rank,
            "relative_reconstruction_error": float(np.linalg.norm(image - reconstruction) / np.linalg.norm(image)),
            "stored_scalar_ratio": rank * (sum(image.shape) + 1) / image.size,
        })
    ax.semilogy([row["rank"] for row in scores], [row["relative_reconstruction_error"] for row in scores], "o-")
    ax.set(title="Truncated SVD on a synthetic image", xlabel="Retained rank", ylabel="Relative reconstruction error")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    results = {
        "seed": args.seed,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "qr_stability": qr_stability(rng, axes[0, 0]),
        "eigenvalues": eigen_experiment(rng, axes[0, 1]),
        "newton": root_experiment(axes[1, 0]),
        "truncated_svd": low_rank_experiment(axes[1, 1]),
    }
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.savefig(args.output / "experiments.png", dpi=150)
    plt.close(fig)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
