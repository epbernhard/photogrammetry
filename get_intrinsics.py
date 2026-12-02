import pickle
import numpy as np, cv2 as cv
from scipy.optimize import least_squares
from pathlib import Path
import matplotlib.pyplot as plt
import os
import json
from tqdm import tqdm

import argparse

import pdb



# PATH
PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
IN_PATH = PROJECT_PATH / "IN"
IMG_PATH = IN_PATH / "IMGS_S4"
OUT_PATH = PROJECT_PATH / f"OUT_S4"
OUT_DIR_FEATURES = (OUT_PATH / "features")
OUT_DIR_EDGES = (OUT_PATH / "edges")
TEMP_PATH = OUT_PATH / "TEMP"
TEMP_PATH.mkdir(parents=True, exist_ok=True)
UNDIST_PATH = TEMP_PATH / "undist"
UNDIST_PATH.mkdir(parents=True, exist_ok=True)

F0 = 3842.0 # initial focal length at fxy scale (from the EXIF)
SCALE = 0.2

F0 *= SCALE



with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
    D = pickle.load(fh)

# keep a spread-out subset, with enough points
rng = np.random.default_rng(0)
cand = [(e[2].astype(np.float64), e[3].astype(np.float64)) for e in D["edges"]]
edges = [cand[k] for k in rng.choice(len(cand), min(300, len(cand)), replace=False)]

# def exif_signature(path):
#     im = Image.open(path)
#     ex = im.getexif()
#     sub = ex.get_ifd(ExifTags.IFD.Exif)
#     return {
#         "model": str(ex.get(ExifTags.Base.Model, "")).strip(),
#         "software": str(ex.get(ExifTags.Base.Software, "")).strip(),
#         "focal_mm": float(sub.get(ExifTags.Base.FocalLength, 0)),
#         "focal_35": float(sub.get(ExifTags.Base.FocalLengthIn35mmFilm, 0)),
#         "digital_zoom": float(sub.get(ExifTags.Base.DigitalZoomRatio, 1)),
#         "size": im.size,
#     }

def compare_undistort(img_name, f, k1, scale=0.2, zoom=1.0, grid=True, save=None):
    """Raw vs undistorted, side by side. f is in pixels at `scale`."""
    
    img = cv.imread(str(IMG_PATH / img_name), cv.IMREAD_COLOR)
    img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    h, w = img.shape[:2]

    K_in  = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    K_out = np.array([[f * zoom, 0, w / 2], [0, f * zoom, h / 2], [0, 0, 1]])
    dist  = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    ud = cv.undistort(img, K_in, dist, None, K_out)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    for a, im, title in zip(ax, (img, ud), ("raw", f"undistorted (k1={k1:.3f}, f={f:.0f}px)")):
        a.imshow(cv.cvtColor(im, cv.COLOR_BGR2RGB))
        a.set_title(title)
        a.axis("off")
        if grid:   # straight reference lines: features that should be straight can be compared against them
            for x in np.linspace(0, w, 9)[1:-1]:
                a.axvline(x, color="yellow", lw=0.5, alpha=0.6)
            for y in np.linspace(0, h, 7)[1:-1]:
                a.axhline(y, color="yellow", lw=0.5, alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150)
    plt.close('all')

def undist(pts, f, k1):
    xn = pts / f
    xu = xn.copy()
    for _ in range(4):                       # fixed-point inverse of x_d = x_u (1 + k1 r²)
        r2 = (xu**2).sum(1, keepdims=True)
        xu = xn / (1 + k1 * r2)
    return xu * f

def residuals(p, edge_list, fit_f=False):
    k1 = p[0]
    f = p[1] if fit_f else F0
    res = []
    for a, b in edge_list:
        a, b = undist(a, f, k1), undist(b, f, k1)
        H, _ = cv.findHomography(a, b, 0)    # least squares on the fixed inliers
        proj = cv.perspectiveTransform(a.reshape(-1, 1, 2), H).reshape(-1, 2)
        res.append((proj - b).ravel())
    return np.concatenate(res)

def fit_on(edge_list, rmax=None, rmin=0.0, robust=True):
    '''Fit k1 only, using points with rmin <= r < rmax (r normalised by the half-diagonal, 500 px at 0.2 scale).'''
    sub = []
    for a, b in edge_list:
        ra = np.hypot(*a.T) / 500
        rb = np.hypot(*b.T) / 500
        keep = (ra < (rmax or 9)) & (rb < (rmax or 9)) & (ra >= rmin) & (rb >= rmin)
        if keep.sum() >= 15:
            sub.append((a[keep], b[keep]))
    kw = dict(loss="soft_l1", f_scale=2.0) if robust else {}
    s = least_squares(residuals, x0=[0.3], args=(sub,), x_scale=[0.1], diff_step=1e-3, **kw)
    return s.x[0], len(sub)

# baseline at k1 = 0
r0 = residuals([0.0], edges)
print("rms at k1=0:", np.sqrt(np.mean(r0**2)))

# k1 only
sol = least_squares(residuals, x0=[0.0], args=(edges,), x_scale=[0.1], diff_step=1e-3)
print("k1 =", sol.x, " rms px =", np.sqrt(np.mean(sol.fun**2)))

# k1 and f
sol2 = least_squares(lambda p: residuals(p, edges, True), x0=[sol.x[0], F0],
                     x_scale=[0.1, 100], diff_step=1e-3)
print("k1, f =", sol2.x, " f at full res =", sol2.x[1] / SCALE)

# for label, kw in [("r < 0.5", dict(rmax=0.5)),
#                   ("r < 0.7", dict(rmax=0.7)),
#                   ("all    ", dict())]:
#     k, n = fit_on(edges, **kw)
#     print(f"{label}: k1 = {k:.3f}  ({n} pairs)")


k1_fit, f_fit = sol2.x
# [compare_undistort(img, f_fit, k1_fit, scale = SCALE, 
    # save = UNDIST_PATH / str(img)) for img in tqdm(os.listdir(IMG_PATH)) if img.endswith(".JPG")]

k1_fit, f_fit = sol2.x                      # f_fit is at the 0.2 scale

# To get the H and W
img = cv.imread(str(IMG_PATH / [img for img in os.listdir(IMG_PATH) if img.endswith(".JPG")][0]), cv.IMREAD_COLOR)
h, w, = img.shape[:2]

json.dump({
    "Make": "OM Digital Solutions",
    "Model":"Model: TG-7",
    "f_full": float(f_fit / SCALE),       # px at full resolution (4000x3000)
    "k1": float(k1_fit),                    # unitless, valid at any scale
    "img_w": w, "img_h": h,
    "cx": w/2, "cy": h/2,             # assumed, image centre
    "exif_focal_mm": 4.5, "exif_focal_35mm": 25,
}, open(IN_PATH / "intrinsics.json", "w"), indent=2)

