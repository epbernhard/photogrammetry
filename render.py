import pdb
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
import pickle

import cv2 as cv
from functools import lru_cache

@lru_cache(maxsize=64)
def load(i, level):
    return cv.imread(str(PYR / str(level) / f"{stems[i]}.jpg"))

@lru_cache(maxsize=16)
def feather(h, w):                                   # weight 0 at the border, 1 inside
    y, x = np.mgrid[0:h, 0:w]
    d = np.minimum.reduce([x, w - 1 - x, y, h - 1 - y]).astype(np.float32)
    return np.clip(d / (0.1 * min(h, w)), 0, 1)

def pick_level(s):                                   # s = output pixels per full-res pixel
    ok = [l for l in LEVELS if l >= s]
    return min(ok) if ok else 1.0

def corners(M, w, h):
    c = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]]).T
    p = M @ c
    return (p[:2] / p[2]).T

def render_tile(x0, y0, width, out_px):
    """x0, y0: top-left of the view in the mosaic frame (full-res pixels), width: view width in full-res pixels."""
    s = out_px / width
    T = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]])
    l = pick_level(s)
    acc = np.zeros((out_px, out_px, 3), np.float32)
    wsum = np.zeros((out_px, out_px), np.float32)
    for i, (lo, hi) in BB.items():
        if hi[0] < x0 or lo[0] > x0 + width or hi[1] < y0 or lo[1] > y0 + width:
            continue                                  # footprint does not touch the view
        img = load(i, l)
        h, w = img.shape[:2]
        C = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])   # pixels -> centred pixels
        D = np.diag([1 / l, 1 / l, 1])                              # level pixels -> full-res pixels
        Hm = T @ M_full[i] @ D @ C                                  # image pixels -> tile pixels
        wt = cv.warpPerspective(feather(h, w), Hm, (out_px, out_px))
        acc += cv.warpPerspective(img, Hm, (out_px, out_px)).astype(np.float32) * wt[..., None]
        wsum += wt
    return (acc / np.maximum(wsum, 1e-6)[..., None]).astype(np.uint8)

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    plot = True
    plt.ion()

    # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS"
    OUT_PATH = PROJECT_PATH / f"OUT"
    OUT_DIR_FEATURES = (OUT_PATH / "features")
    OUT_DIR_EDGES = (OUT_PATH / "edges")
    OUT_MOS = (OUT_PATH / "mosaic")
    OUT_MOS.mkdir(parents=True, exist_ok=True)
    OUT_PYR = (OUT_MOS / "pyr")
    OUT_PYR.mkdir(parents=True, exist_ok=True)

    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    SCALE = 0.2
    LEVELS = [1.0, 0.5, 0.25, 0.125]                     # undistorted pyramid, saved once

    # Get the edges
    with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
        D = pickle.load(fh)
    edges = D['edges']
    stems = D['stems']

    poses  = np.load(OUT_PATH / "poses_nadir.npz")
    M_all = poses["M"]

    k = 1.0 / SCALE
    S = np.diag([k, k, 1.0])

    first = cv.imread(str(IMG_PATH / f"{stems[0]}.JPG"))
    h_full, w_full = first.shape[:2]

    # Get the intrinsics
    with open(IN_PATH / "intrinsics.json") as fh:
        intr = json.load(fh)
    f_full = intr['f_full']
    k1 = intr['k1']
    
    K = np.array([[f_full, 0, w_full / 2], [0, f_full, h_full / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    images = []
    for i, stem in enumerate(stems):
        M = M_all[i]
        if not np.isfinite(M).all():
            continue                                       # no pose for this frame: leave it out
        Mf = S @ M @ np.linalg.inv(S)
        if not np.isfinite(Mf).all() or abs(Mf[2, 2]) < 1e-12:
            continue
        Mf /= Mf[2, 2]
        images.append({"stem": stem, "M": Mf.ravel().tolist()})

        img = cv.undistort(cv.imread(str(IMG_PATH / f"{stem}.JPG")), K, dist)
        for d in (1, 2, 4, 8, 16, 32):
            out = OUT_PYR / str(d)
            out.mkdir(parents=True, exist_ok=True)
            small = img if d == 1 else cv.resize(img, None, fx=1/d, fy=1/d, interpolation=cv.INTER_AREA)
            cv.imwrite(str(out / f"{stem}.jpg"), small, [cv.IMWRITE_JPEG_QUALITY, 85])

    with open(OUT_MOS / "poses.json", "w") as fh:
        json.dump({"w": w_full, "h": h_full, "path": "pyr/{d}/{stem}.jpg", "images": images}, fh, allow_nan=False)
    print(len(images), "of", len(stems), "frames exported")


    pdb.set_trace()