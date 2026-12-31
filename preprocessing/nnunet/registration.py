# SPDX-License-Identifier: GPL-3.0-or-later
"""NumPy probability-template affine registration with an SPM-compatible recipe.

Algorithm reference: SPM spm_maff8 / load_priors8 / sample_priors8,
John Ashburner, Wellcome Centre for Human Neuroimaging (GPL).
Uses the same mathematical objective and prior; numerical equivalence is
not asserted. No MATLAB/SPM executable or MEX is called.
"""
from pathlib import Path

import numpy as np, nibabel as nib
from scipy.linalg import expm, logm, sqrtm
from scipy.ndimage import convolve1d
from scipy.special import ndtr

from .placement import map_one_based_landmarks

MU = np.r_[np.zeros(6), [0.0667, 0.0039, 0.0008, 0.0333, 0.0071, 0.1071]]
PRECISION = (
    np.array(
        [
            [0.0902, -0.0345, -0.0106, -0.0025, -0.0005, -0.0163],
            [-0.0345, 0.7901, 0.3883, 0.0041, -0.0103, -0.0116],
            [-0.0106, 0.3883, 2.2599, 0.0113, 0.0396, -0.006],
            [-0.0025, 0.0041, 0.0113, 0.0925, 0.0471, -0.044],
            [-0.0005, -0.0103, 0.0396, 0.0471, 0.2964, -0.0062],
            [-0.0163, -0.0116, -0.006, -0.044, -0.0062, 0.1144],
        ]
    )
    * 1e4
)


def onebased(affine):
    t = np.eye(4)
    t[:3, 3] = -1
    return affine @ t


def parameter_matrix(p):
    p = np.asarray(p)
    r = np.zeros((3, 3))
    r[1, 0], r[2, 0], r[2, 1] = -p[3:6]
    sym = np.array([[p[6], p[7], p[8]], [p[7], p[9], p[10]], [p[8], p[10], p[11]]])
    m = np.eye(4)
    m[:3, :3] = expm(sym) @ expm(r - r.T)
    m[:3, 3] = p[:3]
    return m


def matrix_parameters(m):
    stretch = sqrtm(m[:3, :3] @ m[:3, :3].T)
    rotation = np.linalg.solve(stretch, m[:3, :3])
    lv = logm(stretch)
    lr = -logm(rotation)
    if np.max(np.abs(np.imag(lr))) > 1e-4:
        raise ValueError("Affine logarithm has complex rotation")
    return np.real(
        np.r_[
            m[:3, 3],
            lr[1, 0],
            lr[2, 0],
            lr[2, 1],
            lv[0, 0],
            lv[1, 0],
            lv[2, 0],
            lv[1, 1],
            lv[2, 1],
            lv[2, 2],
        ]
    )


class Priors:
    def __init__(self, path):
        image = nib.load(path)
        data = image.get_fdata()
        data = np.clip(data, 0, 1)
        total = data.sum(-1)
        mask = total > 1
        data[mask] /= total[mask, None]
        self.affine = image.affine
        self.matrix = onebased(image.affine)
        self.inverse = np.linalg.inv(self.matrix)
        self.background_low = data[:, :, 0].mean((0, 1))
        self.background_high = data[:, :, -1].mean((0, 1))
        self.log = np.log(data + 1e-4)
        self.shape = np.asarray(data.shape[:3])
        self.path = Path(path)

    def sample(self, coordinates, gradient=False):
        xyz = coordinates - 1
        inside = np.all((xyz >= 0) & (xyz <= self.shape - 1), axis=1)
        below = coordinates[:, 2] < 1
        n = len(xyz)
        values = np.broadcast_to(self.background_high, (n, 6)).copy()
        values[below] = self.background_low
        derivatives = np.zeros((n, 6, 3)) if gradient else None
        if inside.any():
            points = xyz[inside]
            center = np.floor(points + 0.5).astype(int)
            shifts = np.arange(-1, 2)
            weights = []
            dw = []
            indices = []
            for axis in range(3):
                index = center[:, axis, None] + shifts
                distance = points[:, axis, None] - index
                absolute = np.abs(distance)
                w = np.where(
                    absolute <= 0.5, 0.75 - distance**2, 0.5 * np.maximum(1.5 - absolute, 0) ** 2
                )
                d = np.where(
                    absolute <= 0.5,
                    -2 * distance,
                    -np.sign(distance) * np.maximum(1.5 - absolute, 0),
                )
                index = np.where(index < 0, -index, index)
                index = np.where(index >= self.shape[axis], 2 * self.shape[axis] - 2 - index, index)
                indices.append(index)
                weights.append(w)
                dw.append(d)
            log_value = np.zeros((len(points), 6))
            dg = np.zeros((len(points), 6, 3)) if gradient else None
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        coefficient = self.log[indices[0][:, a], indices[1][:, b], indices[2][:, c]]
                        wa, wb, wc = weights[0][:, a], weights[1][:, b], weights[2][:, c]
                        log_value += coefficient * (wa * wb * wc)[:, None]
                        if gradient:
                            dg[:, :, 0] += coefficient * (dw[0][:, a] * wb * wc)[:, None]
                            dg[:, :, 1] += coefficient * (wa * dw[1][:, b] * wc)[:, None]
                            dg[:, :, 2] += coefficient * (wa * wb * dw[2][:, c])[:, None]
            values[inside] = np.exp(log_value)
            if gradient:
                derivatives[inside] = dg
        values /= values.sum(1)[:, None]
        if gradient:
            derivatives = values[:, :, None] * (
                derivatives - (values[:, :, None] * derivatives).sum(1)[:, None, :]
            )
        return (values, derivatives) if gradient else values


def load_samples(data, affine, spacing, fwhm):
    voxels = np.linalg.norm(affine[:3, :3], axis=0)
    steps = np.maximum(1, np.floor(spacing / voxels + 0.5).astype(int))
    grids = np.meshgrid(*[np.arange(0, d, s) for d, s in zip(data.shape, steps)], indexing="ij")
    indices = np.column_stack([g.ravel(order="F") for g in grids])
    g = data[tuple(indices.T)]
    valid = np.isfinite(g) & (g != 0)
    histvalid = valid & (g != -3024)
    lo, hi = np.min(g), np.max(g)
    if not hi > lo:
        raise ValueError("Constant MRI cannot be registered")
    bins = np.clip(
        np.floor((g[histvalid] - lo) * (3999 / (hi - lo)) + 1 + 0.5).astype(int), 1, 4000
    )
    hist = np.bincount(bins, minlength=4001)[1:]
    cdf = np.cumsum(hist) / hist.sum()
    lower = (np.flatnonzero(cdf > 0.0005)[0] + 1 - 1) * (hi - lo) / 3999 + lo
    upper = (np.flatnonzero(cdf > 0.9995)[0] + 1 - 1) * (hi - lo) / 3999 + lo
    quantized = np.clip(np.floor((g[valid] - lower) * 255 / (upper - lower) + 0.5), 0, 255).astype(
        int
    )
    sigma = (fwhm + voxels.mean()) / np.sqrt(8 * np.log(2))
    factor = float(np.sqrt(np.prod(4 * np.pi * (sigma / voxels / steps) ** 2 + 1)))
    return indices[valid] + 1, quantized, factor


def histogram_fit(probabilities, bins, histogram):
    old = -np.inf
    eps = np.finfo(float).eps
    krange = np.arange(-12, 13)
    sigma = 4 / np.sqrt(8 * np.log(2))
    kernel = ndtr((krange + 0.5) / sigma) - ndtr((krange - 0.5) / sigma)
    for sub in range(32):
        joint = histogram[bins] * probabilities
        total = joint.sum(1) + eps
        counts = (
            np.column_stack(
                [np.bincount(bins, weights=joint[:, k] / total, minlength=256) for k in range(6)]
            )
            + eps
        )
        histogram = convolve1d(
            (counts + eps) / (counts.sum() + eps * counts.size), kernel, axis=0, mode="constant"
        )
        histogram /= histogram.sum(1)[:, None] * histogram.sum(0)[None, :]
        if (sub + 1) % 4 == 0:
            value = float(np.log(total).sum())
            if (value - old) / counts.sum() < 1e-5:
                break
            old = value
    return histogram, counts


def register_stage(data, subject_matrix, priors, spacing, fwhm, initial=None, max_iterations=200):
    points, bins, factor = load_samples(data, subject_matrix, spacing, fwhm)
    regularizer = np.zeros((12, 12))
    regularizer[:6, :6] = np.eye(6) * 1e-5
    regularizer[6:, 6:] = PRECISION
    regularizer *= factor
    p = MU.copy() if initial is None else matrix_parameters(initial)
    histogram = np.ones((256, 6))
    last = -np.inf
    step = None
    trace = []
    for iteration in range(max_iterations):
        accepted = False
        previous = p.copy()
        step_size = 1
        for search in range(12):
            candidate = previous if step is None else previous - step_size * step
            matrix = parameter_matrix(candidate)
            transform = priors.inverse @ matrix @ subject_matrix
            coords = nib.affines.apply_affine(transform, points)
            valid = coords[:, 2] >= 1
            if valid.sum() < 64:
                raise ValueError("Insufficient template overlap")
            probability = priors.sample(coords[valid])
            new_hist, counts = histogram_fit(probability, bins[valid], histogram)
            histogram = new_hist
            penalty = 0.5 * (candidate - MU) @ regularizer @ (candidate - MU)
            value = float(((counts * np.log(new_hist)).sum() - penalty) / counts.sum() / np.log(2))
            if step is not None and abs(value - last) < 1e-4:
                return matrix, value, trace
            if step is None or value >= last:
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            return matrix, value, trace
        p = candidate
        histogram = new_hist
        trace.append(value)
        if iteration and abs(value - last) < 1e-4:
            return matrix, value, trace
        last = value
        probability, derivatives = priors.sample(coords[valid], gradient=True)
        density = histogram[bins[valid]]
        denominator = (density * probability).sum(1) + np.finfo(float).eps
        gradient = np.einsum("nk,nkd->nd", density, derivatives) / denominator[:, None]
        xyz = points[valid]
        jacobian = np.concatenate(
            [gradient * xyz[:, j, None] for j in range(3)] + [gradient], axis=1
        )
        alpha = jacobian.T @ jacobian
        beta = -jacobian.sum(0)
        r = np.empty((12, 12))
        base = transform[:3].ravel(order="F")
        for parameter in range(12):
            shifted = p.copy()
            shifted[parameter] += 1e-7
            next_transform = priors.inverse @ parameter_matrix(shifted) @ subject_matrix
            r[:, parameter] = (next_transform[:3].ravel(order="F") - base) / 1e-7
        alpha = r.T @ alpha @ r
        beta = r.T @ beta
        step = np.linalg.solve(alpha + regularizer, beta + regularizer @ (p - MU))
    return parameter_matrix(p), last, trace


def register_python(subject, template, max_iterations=200):
    image = nib.load(subject)
    data = image.get_fdata()
    matrix = onebased(image.affine)
    priors = Priors(template)
    centered = matrix.copy()
    centered[:3, 3] = -matrix[:3, :3] @ ((np.asarray(image.shape) + 1) / 2)
    a, la, _ = register_stage(data, centered, priors, 8, 16, max_iterations=max_iterations)
    a = a @ centered @ np.linalg.inv(matrix)
    b, lb, _ = register_stage(data, matrix, priors, 8, 16, max_iterations=max_iterations)
    chosen = a if la > lb else b
    chosen, _, _ = register_stage(data, matrix, priors, 3, 16, chosen, max_iterations)
    chosen, _, _ = register_stage(data, matrix, priors, 3, 0, chosen, max_iterations)
    landmarks = map_one_based_landmarks(np.linalg.inv(chosen), image.affine, priors.affine)
    return landmarks
