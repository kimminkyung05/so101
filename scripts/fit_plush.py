"""Fit a few ellipsoids to every plush model and write assets/vinish_plush/collision.json (unit: the longest side of the doll).

The physics uses these instead of the mesh: a pile of 11 meshes with 13,000 triangles each is slow and unstable.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.plush import DOLLS, FOLDER, load

GRID, PARTS, STARTS = 48, 8, 12


def volume_points(corners: np.ndarray) -> np.ndarray:
    """Grid points that have surface on both sides along x, y and z."""
    w = np.random.default_rng(0).dirichlet([1, 1, 1], 60)
    surface = np.concatenate([corners.reshape(-1, 3), np.einsum("kc,tcx->ktx", w, corners).reshape(-1, 3)])
    low = surface.min(0)
    cell = np.clip(((surface - low) * GRID).astype(int), 0, GRID - 1)
    grid = np.stack(np.meshgrid(*[np.arange(GRID)] * 3, indexing="ij"), -1).reshape(-1, 3)
    keep = np.ones(len(grid), bool)
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        first, last = np.full((GRID, GRID), GRID), np.full((GRID, GRID), -1)
        np.minimum.at(first, (cell[:, a], cell[:, b]), cell[:, axis])
        np.maximum.at(last, (cell[:, a], cell[:, b]), cell[:, axis])
        keep &= (grid[:, axis] >= first[grid[:, a], grid[:, b]]) & (grid[:, axis] <= last[grid[:, a], grid[:, b]])
    return low + (grid[keep] + 0.5) / GRID


def fit(points: np.ndarray, rng) -> tuple[float, list]:
    """Hard-assignment Gaussian mixture; a uniform ellipsoid has variance size^2 / 5 along each axis. Score: overlap / union."""
    centers = points[rng.choice(len(points), PARTS, replace=False)]
    label = ((points[:, None] - centers) ** 2).sum(-1).argmin(1)
    for _ in range(60):
        parts = [(points[label == k].mean(0), np.cov(points[label == k].T) + 1e-6 * np.eye(3)) for k in range(PARTS) if (label == k).sum() > 20]
        far = np.stack([np.einsum("ni,ij,nj->n", points - m, np.linalg.inv(c), points - m) + np.linalg.slogdet(c)[1] for m, c in parts], 1)
        new = far.argmin(1)
        if (new == label).all():
            break
        label = new
    around = (np.stack(np.meshgrid(*[np.arange(-4, GRID + 4)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / GRID + points.min(0) - 0.5 / GRID
    covered = np.zeros(len(around), bool)
    for m, c in parts:
        covered |= np.einsum("ni,ij,nj->n", around - m, np.linalg.inv(c), around - m) <= 5
    filled = {tuple(p) for p in np.round((points - points.min(0)) * GRID).astype(int)}
    inside = np.array([tuple(p) in filled for p in np.round((around - points.min(0)) * GRID).astype(int)])
    return (covered & inside).sum() / (covered | inside).sum(), parts


def fit_doll(name: str) -> dict:
    points, rng = volume_points(load(name)[0]), np.random.default_rng(0)
    score, parts = max((fit(points, rng) for _ in range(STARTS)), key=lambda r: r[0])
    ellipsoids = []
    for mean, cov in parts:
        values, axes = np.linalg.eigh(cov)
        axes[:, 2] *= np.linalg.det(axes)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, axes.ravel())
        ellipsoids.append((mean, np.sqrt(5 * values), quat))
    weight = np.array([np.prod(s) for _, s, _ in ellipsoids])
    center = sum(w * m for w, (m, _, _) in zip(weight, ellipsoids)) / weight.sum()
    return {"center": center.round(5).tolist(), "overlap": round(float(score), 3),
            "ellipsoids": [{"size": s.round(5).tolist(), "pos": (m - center).round(5).tolist(), "quat": q.round(6).tolist()} for m, s, q in ellipsoids]}


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        out = dict(zip(DOLLS, pool.map(fit_doll, DOLLS)))
    print({k: v["overlap"] for k, v in out.items()})
    (FOLDER / "collision.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
