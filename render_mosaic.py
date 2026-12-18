import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------- settings
OUT_SCALE = 0.2          # scale of the mosaic relative to the full-resolution photos (try 0.25 first)
COLOR = True
MODE = "average"         # "average": weighted average of all overlapping images, "nadir": pixel from the image where it is closest to its centre
MAX_GB = 16              # refuse to allocate more than this for the mosaic buffers
FADE = 15                # px (at full resolution) removed from the border of every undistorted image

if __name__ == "__main__":

    # ---- paths
    PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS_S3"
    OUT_PATH = PROJECT_PATH / "OUT_S3"
    OUT_MOS = OUT_PATH / "mosaic"
    OUT_MOS.mkdir(parents=True, exist_ok=True)

    # ---- poses (scale and stems come from the same file as the poses, so they cannot get out of sync)
    poses = np.load(OUT_PATH / "poses_nadir.npz")
    M_all = poses["M"]
    SCALE = float(poses["fxy"])
    if "stems" in poses.files:
        stems = [str(s) for s in poses["stems"]]
    else:
        with open(OUT_PATH / "edges" / "edges.pkl", "rb") as fh:
            stems = [str(s) for s in pickle.load(fh)["stems"]]
    stem_to_path = {p.stem: p for p in IMG_PATH.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}}

    # ---- intrinsics
    with open(IN_PATH / "intrinsics.json") as fh:
        intr = json.load(fh)
    f_full, k1 = intr["f_full"], intr["k1"]

    flag = cv.IMREAD_COLOR if COLOR else cv.IMREAD_GRAYSCALE
    h, w = cv.imread(str(stem_to_path[stems[0]]), flag).shape[:2]          # full-resolution size
    _K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    _dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    # ---- exact relation between the pixels used for matching (scale SCALE) and the full-resolution pixels
    w_s, h_s = int(round(w * SCALE)), int(round(h * SCALE))
    rx, ry = w_s / w, h_s / h
    B = np.array([[rx, 0, 0.5 * (rx - 1)], [0, ry, 0.5 * (ry - 1)], [0, 0, 1]])   # centred full px -> centred matching px
    Sw = np.diag([1 / rx, 1 / rx, 1])                                              # world: matching px -> full-res px
    R = np.diag([OUT_SCALE, OUT_SCALE, 1.0])                                       # world: full-res px -> output px

    # ---- the same relation for the (possibly shrunk) images that are warped into the mosaic
    ws, hs = int(round(w * OUT_SCALE)), int(round(h * OUT_SCALE))
    fx, fy = ws / w, hs / h
    Bo = np.array([[fx, 0, 0.5 * (fx - 1)], [0, fy, 0.5 * (fy - 1)], [0, 0, 1]])   # centred full px -> centred output-image px
    Cm = np.array([[1, 0, -ws / 2], [0, 1, -hs / 2], [0, 0, 1]])                   # output-image px -> centred output-image px
    Bo_inv = np.linalg.inv(Bo)

    c = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])   # footprint, centred full px
    c_h = np.c_[c, np.ones(4)].T

    def pose_out(i):
        """centred full-res px of image i -> output mosaic px (before the canvas offset). None if no usable pose."""
        M = M_all[i]
        if not np.isfinite(M).all():
            return None
        Mf = R @ Sw @ M @ B
        if not np.isfinite(Mf).all() or abs(Mf[2, 2]) < 1e-12:
            return None
        Mf = Mf / Mf[2, 2]
        if (Mf @ c_h)[2].min() <= 1e-6:                   # a corner would go behind the camera
            return None
        return Mf

    # ---- canvas
    allc = []
    for i in range(len(stems)):
        Mf = pose_out(i)
        if Mf is not None:
            allc.append(cv.perspectiveTransform(c[None], Mf)[0])
    allc = np.vstack(allc)
    xmin, ymin = allc.min(0)
    Wc = int(np.ceil(allc[:, 0].max() - xmin)) + 1
    Hc = int(np.ceil(allc[:, 1].max() - ymin)) + 1
    Sc = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]])

    bytes_px = (12 + 4 + 3 if COLOR else 4 + 4 + 1) if MODE == "average" else (3 + 4 if COLOR else 1 + 4)
    gb = Wc * Hc * bytes_px / 1e9
    print(f"Canvas size: {Wc} x {Hc} = {Wc * Hc / 1e6:.0f} MP, about {gb:.1f} GB of buffers")
    if gb > MAX_GB:
        raise MemoryError(f"{gb:.1f} GB needed (limit {MAX_GB}). Lower OUT_SCALE, e.g. {OUT_SCALE * (MAX_GB / gb) ** 0.5:.2f}")

    shape = (Hc, Wc, 3) if COLOR else (Hc, Wc)
    if MODE == "average":
        acc = np.zeros(shape, np.float32)
        cnt = np.zeros((Hc, Wc), np.float32)
    else:
        mosaic = np.zeros(shape, np.uint8)
        best = np.full((Hc, Wc), np.inf, np.float32)

    # ---- weights: zero on the black border left by the undistortion, growing smoothly towards the image centre
    m = cv.undistort(np.full((h, w), 255, np.uint8), _K, _dist)
    valid_full = cv.erode(((m > 250) * 255).astype(np.uint8), np.ones((FADE, FADE), np.uint8)) > 0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_full = np.hypot(xx - w / 2, yy - h / 2).astype(np.float32)
    del yy, xx
    wfull = (valid_full * (1 - dist_full / dist_full.max()) ** 2).astype(np.float32)
    wimg = cv.resize(wfull, (ws, hs), interpolation=cv.INTER_AREA) if OUT_SCALE != 1 else wfull
    dimg = cv.resize(dist_full, (ws, hs), interpolation=cv.INTER_AREA) if OUT_SCALE != 1 else dist_full

    # ---- warp every image into its own bounding box only, and add it to that slice
    for i, stem in tqdm(list(enumerate(stems)), desc="Rendering"):
        Mf = pose_out(i)
        if Mf is None:
            continue
        pc = cv.perspectiveTransform(c[None], Sc @ Mf)[0]
        x0, y0 = np.maximum(np.floor(pc.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(pc.max(0)).astype(int) + 1, [Wc, Hc])
        if x1 <= x0 or y1 <= y0:
            continue
        T0 = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
        Mk = T0 @ Sc @ Mf @ Bo_inv @ Cm                       # output-image px -> window px
        size = (int(x1 - x0), int(y1 - y0))

        img = cv.undistort(cv.imread(str(stem_to_path[stem]), flag), _K, _dist)
        if OUT_SCALE != 1:
            img = cv.resize(img, (ws, hs), interpolation=cv.INTER_AREA)
        warped = cv.warpPerspective(img, Mk, size)
        wt = cv.warpPerspective(wimg, Mk, size)

        if MODE == "average":
            acc[y0:y1, x0:x1] += warped * (wt[..., None] if COLOR else wt)
            cnt[y0:y1, x0:x1] += wt
        else:
            dw = cv.warpPerspective(dimg, Mk, size)
            win_best = best[y0:y1, x0:x1]
            better = (wt > 0) & (dw < win_best)
            mosaic[y0:y1, x0:x1][better] = warped[better]
            win_best[better] = dw[better]

    if MODE == "average":
        np.divide(acc, np.maximum(cnt, 1e-6)[..., None] if COLOR else np.maximum(cnt, 1e-6), out=acc)
        acc[cnt < 1e-3] = 0
        mosaic = np.clip(acc, 0, 255).astype(np.uint8)
        del acc

    cv.imwrite(str(OUT_MOS / "mosaic.png"), mosaic)
    side = max(Wc, Hc)
    if side > 4000:
        prev = cv.resize(mosaic, None, fx=4000 / side, fy=4000 / side, interpolation=cv.INTER_AREA)
        cv.imwrite(str(OUT_MOS / "mosaic_preview.jpg"), prev)
    print("Saved", OUT_MOS / "mosaic.png")
