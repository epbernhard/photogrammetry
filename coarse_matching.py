import cv2
import numpy as np
from pathlib import Path

def prep(path, long_side=600):
    im = cv2.imread(path)
    s = long_side / max(im.shape[:2])
    valid = (im.max(2) > 8).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    g = cv2.resize(im[..., 1].astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    v = cv2.resize(valid, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    v = cv2.erode(v, np.ones((9, 9), np.uint8))       # drop ragged mosaic borders
    w = v.astype(np.float32)
    den = cv2.GaussianBlur(w, (0, 0), 20) + 1e-6
    bg = cv2.GaussianBlur(g * w, (0, 0), 20) / den      # masked background (illumination)
    f = cv2.GaussianBlur((g - bg) * w, (0, 0), 1.5)
    sd = np.sqrt(cv2.GaussianBlur(f * f, (0, 0), 20) / den) + 1e-3
    return (f / sd) * w, v, s                           # zero-mean-ish, 0 outside valid

def xform(f, v, scale, angle):
    h, w = f.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    c, s_ = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s_ + w * c), int(h * c + w * s_)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    return (cv2.warpAffine(f, M, (nw, nh)),
            cv2.warpAffine(v, M, (nw, nh), flags=cv2.INTER_NEAREST), M)

def search(A, VA, B, VB, scales, angles, min_overlap=0.10):
    res = []
    for ang in angles:
        for sc in scales:
            Bt, Vt, M = xform(B, VB, sc, ang)
            th, tw = Bt.shape
            Ap = cv2.copyMakeBorder(A, th, th, tw, tw, cv2.BORDER_CONSTANT, value=0)
            Vp = cv2.copyMakeBorder(VA, th, th, tw, tw, cv2.BORDER_CONSTANT, value=0)
            Vt8 = (Vt > 0).astype(np.uint8) * 255
            ncc = cv2.matchTemplate(Ap, Bt, cv2.TM_CCORR_NORMED, mask=Vt8)
            ov = cv2.matchTemplate(Vp.astype(np.float32), Vt.astype(np.float32),
                                   cv2.TM_CCORR)       # overlapping valid pixel count
            ncc[ov < min_overlap * Vt.sum()] = -1       # reject tiny-overlap spurious peaks
            ncc[~np.isfinite(ncc)] = -1
            y, x = np.unravel_index(ncc.argmax(), ncc.shape)
            res.append(dict(score=float(ncc[y, x]), scale=sc, angle=ang,
                            loc=(x, y), pad=(tw, th), M=M,
                            overlap=float(ov[y, x] / Vt.sum())))
    return sorted(res, key=lambda r: -r['score'])


PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent


A, VA, s1 = prep(PROJECT_PATH / "OUT" / "mosaic"/ 'mosaic.png')
B, VB, s2 = prep(PROJECT_PATH / "OUT_S4" / "mosaic"/ 'mosaic.png')

scales = np.geomspace(0.6, 3.0, 30)            # relative scale new→anchor, widen if needed
angles = 180 + np.arange(-20, 21, 2)
res = search(A, VA, B, VB, scales, angles)
for r in res[:10]:
    print(f"{r['score']:.3f} s={r['scale']:.2f} a={r['angle']:.0f} loc={r['loc']} ov={r['overlap']:.2f}")

def to_T(r):
    M3 = np.vstack([r['M'], [0, 0, 1]])
    tx, ty = r['loc'][0] - r['pad'][0], r['loc'][1] - r['pad'][1]
    Tr = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)
    T_small = Tr @ M3                                   # mosaic2-small → mosaic1-small
    S1, S2 = np.diag([s1, s1, 1]), np.diag([s2, s2, 1])
    return T_small, np.linalg.inv(S1) @ T_small @ S2    # second one: full-res → full-res

def overlay(r, name):
    T_small, _ = to_T(r)
    Bw = cv2.warpAffine(B, T_small[:2], A.shape[::-1])
    n = lambda x: np.clip(x * 60 + 128, 0, 255).astype(np.uint8)
    cv2.imwrite(name, np.dstack([n(Bw), n(A), n(A)]))   # B in red, A in cyan

for k, r in enumerate(res[:5]):
    overlay(r, f'cand{k}.png')



    