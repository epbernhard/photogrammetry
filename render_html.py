"""Export what viewer.html needs: OUT/mosaic/poses.json and the undistorted image pyramid OUT/mosaic/pyr/<d>/<stem>.jpg.

Then:  cd OUT/mosaic ; python3 -m http.server 8000  and open http://localhost:8000/viewer.html
"""
import json
import pickle
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------- settings
DIVISORS = (2, 4, 8, 16, 32)      # pyramid levels (1/d). The viewer loads 1/2 at most unless you open it with ?mind=1
INCLUDE_FULL = True              # also write the full-size undistorted images (d = 1): about 4/3 more disk, not used by default
JPEG_QUALITY = 85
REDO = False                      # False: skip images whose pyramid files already exist (the script can be resumed)

if __name__ == "__main__":

    # ---- paths
    PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS_TEST"
    OUT_PATH = PROJECT_PATH / "OUT_TEST"
    OUT_MOS = OUT_PATH / "mosaic"
    OUT_PYR = OUT_MOS / "pyr"
    OUT_PYR.mkdir(parents=True, exist_ok=True)

    divisors = ((1,) if INCLUDE_FULL else ()) + tuple(DIVISORS)
    for d in divisors:
        (OUT_PYR / str(d)).mkdir(parents=True, exist_ok=True)

    # ---- poses: scale and stems come from the same file as the poses, so they cannot get out of sync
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

    h_full, w_full = cv.imread(str(stem_to_path[stems[0]]), cv.IMREAD_COLOR).shape[:2]
    K = np.array([[f_full, 0, w_full / 2], [0, f_full, h_full / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
    map1, map2 = cv.initUndistortRectifyMap(K, dist, None, K, (w_full, h_full), cv.CV_16SC2)   # computed once, same as cv.undistort

    # ---- exact relation between the pixels used for matching (scale SCALE) and the full-resolution pixels
    w_s, h_s = int(round(w_full * SCALE)), int(round(h_full * SCALE))
    rx, ry = w_s / w_full, h_s / h_full
    B = np.array([[rx, 0, 0.5 * (rx - 1)], [0, ry, 0.5 * (ry - 1)], [0, 0, 1]])    # centred full px -> centred matching px
    Sw = np.diag([1 / rx, 1 / rx, 1])                                               # world: matching px -> full-res px

    c_h = np.array([[-w_full / 2, -h_full / 2, 1], [w_full / 2, -h_full / 2, 1],
                    [w_full / 2, h_full / 2, 1], [-w_full / 2, h_full / 2, 1]]).T

    # ---- export
    images, skipped = [], 0
    for i, stem in tqdm(list(enumerate(stems)), desc="Exporting"):
        M = M_all[i]
        if not np.isfinite(M).all():
            skipped += 1                                                  # no pose for this frame: leave it out
            continue
        Mf = Sw @ M @ B                                                   # centred full-res px -> mosaic (full-res px)
        if not np.isfinite(Mf).all() or abs(Mf[2, 2]) < 1e-12:
            skipped += 1
            continue
        Mf = Mf / Mf[2, 2]
        if (Mf @ c_h)[2].min() <= 1e-6:                                   # a corner would go behind the camera
            skipped += 1
            continue
        images.append({"stem": stem, "M": Mf.ravel().tolist()})

        files = [OUT_PYR / str(d) / f"{stem}.jpg" for d in divisors]
        if not REDO and all(f.exists() for f in files):
            continue
        img = cv.remap(cv.imread(str(stem_to_path[stem]), cv.IMREAD_COLOR), map1, map2, cv.INTER_LINEAR)
        for d, f in zip(divisors, files):
            small = img if d == 1 else cv.resize(img, None, fx=1 / d, fy=1 / d, interpolation=cv.INTER_AREA)
            cv.imwrite(str(f), small, [cv.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    with open(OUT_MOS / "poses.json", "w") as fh:
        json.dump({"w": w_full, "h": h_full, "path": "pyr/{d}/{stem}.jpg", "images": images}, fh, allow_nan=False)
    print(f"{len(images)} of {len(stems)} frames exported ({skipped} without a usable pose)")

    # ---- put the viewer next to the data if it is in the project folder
    if (PROJECT_PATH / "viewer.html").exists():
        shutil.copy(PROJECT_PATH / "viewer.html", OUT_MOS / "viewer.html")
    print(f"Now run:  cd {OUT_MOS} && python3 -m http.server 8000   and open http://localhost:8000/viewer.html")