"""Put the mosaic in a nadir (bird's-eye) frame.

The poses M[k] map the centred pixels of image k to a common 'world' plane. That plane is only
defined by the anchor image, so the whole mosaic can be a tilted view of the seabed. Any global
homography G gives an equally valid solution (G @ M[k]); this finds the G for which every image
looks like a straight-down view, i.e. every G @ M[k] is as close as possible to a similarity.
"""
import os
import pickle
from collections import deque
from pathlib import Path
import json
import matplotlib.pyplot as plt
import argparse
import heapq
from tqdm import tqdm
from collections import defaultdict

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from func import init_poses

import pdb

def _project(M, X):
    """M: (..., 3, 3), X: (..., P, 2) -> points (..., P, 2) and their homogeneous w (..., P)."""
    Xh = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
    Y = np.einsum('...ij,...pj->...pi', M, Xh)
    return Y[..., :2] / Y[..., 2:3], Y[..., 2]


def _gauge(theta):
    """Non-similarity part of a homography (4 dof): unit-determinant stretch/shear and perspective."""
    la, k, g, h = theta
    A = np.array([[np.exp(la), k, 0.0], [0.0, np.exp(-la), 0.0], [0.0, 0.0, 1.0]])
    P = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [g, h, 1.0]])
    return A @ P


def nadir_gauge(M, w, h, f_scale=None):
    """M: (K, 3, 3) poses (centred pixels -> world). w, h: image size in the same pixels as the poses.
    Returns G (3, 3) and the RMS deviation from a similarity (in image pixels) before and after."""
    c = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    Q, _ = _project(M, np.broadcast_to(c, (len(M), 4, 2)))      # footprint corners in the current world frame
    x = c[:, 0] + 1j * c[:, 1]                                   # centred, so its mean is 0

    def deviation(theta):
        Q2, W = _project(_gauge(theta), Q)
        if (W <= 1e-3).any():                                    # a corner went behind the camera
            return np.full(2 * Q.shape[0] * 4, 1e3)
        y = Q2[..., 0] + 1j * Q2[..., 1]                         # (K, 4)
        a = (y * np.conj(x)).sum(1) / (np.abs(x) ** 2).sum()     # best similarity z -> a z + b for each image
        r = (y - a[:, None] * x - y.mean(1)[:, None]) / np.abs(a)[:, None]
        return np.r_[r.real.ravel(), r.imag.ravel()]

    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    sol = least_squares(deviation, np.zeros(4), loss="soft_l1", x_scale="jac",
                        f_scale=f_scale or 0.005 * w)
    G = _gauge(sol.x)
    Q2, _ = _project(G, Q)
    y = Q2[..., 0] + 1j * Q2[..., 1]
    sc = np.median(np.abs((y * np.conj(x)).sum(1) / (np.abs(x) ** 2).sum()))
    G = np.diag([1 / sc, 1 / sc, 1.0]) @ G                       # keep one world unit = one image pixel
    return G, rms(deviation(np.zeros(4))), rms(deviation(sol.x))


def to_nadir(M_all, w, h):
    """M_all: (n, 3, 3) with NaN for images without a pose. Returns the nadir poses (NaN kept), G and the RMS."""
    ok = np.isfinite(M_all).all(axis=(1, 2))
    G, before, after = nadir_gauge(M_all[ok], w, h)
    out = np.full_like(M_all, np.nan)
    out[ok] = G @ M_all[ok]
    out[ok] /= out[ok][:, 2:3, 2:3]
    return out, G, before, after
# ---------------------------------------------------------------- main
if __name__ == "__main__":
    plot = True
    plt.ion()

    # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS"
    OUT_PATH = PROJECT_PATH / f"OUT"

    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    SCALE = 0.2

    data = np.load(OUT_PATH / "poses.npz")
    # Get the intrinsics
    with open(IN_PATH / "intrinsics.json") as fh:
        intr = json.load(fh)
    f_full = intr['f_full']
    k1 = intr['k1']

    stems = [stem for stem in os.listdir(IMG_PATH) if stem.endswith('JPG')][0]
    h0 = cv.imread(str(IMG_PATH / f"{stems}"), cv.IMREAD_GRAYSCALE)
    h, w = h0.shape[:2]

    M_nadir, G, before, after = to_nadir(data["M"], w/2., h/2.)

    print(f"deviation from a straight-down view: {before:.1f} px -> {after:.1f} px")
    tilt = np.degrees(np.arctan(np.hypot(G[2, 0], G[2, 1]) * f_full * SCALE))   # rough size of the correction
    print(f"correction of about {tilt:.1f} degrees")

    np.savez(OUT_PATH / "poses_nadir.npz", M=M_nadir, stems=data["stems"], fxy=data["fxy"])

    pdb.set_trace()

