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

# ---------------------------------------------------------------- per-image models
# Every image k has a transform "centred pixel of image k  ->  world".
#   "sim"   : rotation + scale + translation (4 parameters: angle, log-scale, tx, ty)
#   "homog" : full homography with h33 = 1   (8 parameters: h11 h12 h13 h21 h22 h23 h31 h32)
NP = {"sim": 4, "homog": 8}
ANCHOR = {"sim": np.zeros(4), "homog": np.array([1, 0, 0, 0, 1, 0, 0, 0], float)}   # identity
SPACE = "world"      # "image": errors measured in the pixels of the images (recommended); "world": in the world frame

def reach(edges, chain_gap=2, min_inliers=0):
    """For each image: set of distinct images it is linked to, split into local (chain) and far."""
    nb = defaultdict(set)
    for i, j, pi, *_ in edges:
        if len(pi) >= min_inliers:
            nb[i].add(j); nb[j].add(i)
    local = {k: {n for n in s if abs(n - k) <= chain_gap} for k, s in nb.items()}
    far   = {k: {n for n in s if abs(n - k) >  chain_gap} for k, s in nb.items()}
    return local, far

def weak_nodes(edges, label_of=None, chain_gap=2, min_far=2, min_inliers=0, other_branch=False):
    local, far = reach(edges, chain_gap, min_inliers)
    weak = set()
    for k in set(local) | set(far):
        f = far.get(k, set())
        if other_branch and label_of is not None:      # only count links that reach a different branch
            f = {n for n in f if label_of[n] != label_of[k]}
        if len(f) < min_far:
            weak.add(k)
    return weak

def choose_root(nodes, comp_edges, far=20, far_bonus=3.0):
    score = {k: 0.0 for k in nodes}
    for (i, j, pi, pj) in comp_edges:
        wgt = len(pi)
        if abs(i - j) >= far:
            wgt *= far_bonus
        score[i] += wgt
        score[j] += wgt
    return max(score, key=score.get)


def apply(P, x, model):
    """P: (N, NP) parameters of the image of each point, x: (N, 2) centred pixels -> world (N, 2)."""
    if model == "sim":
        th, ls, tx, ty = P.T
        s, c, si = np.exp(ls), np.cos(th), np.sin(th)
        return np.c_[s * (c * x[:, 0] - si * x[:, 1]) + tx,
                     s * (si * x[:, 0] + c * x[:, 1]) + ty]
    d = P[:, 6] * x[:, 0] + P[:, 7] * x[:, 1] + 1.0
    return np.c_[(P[:, 0] * x[:, 0] + P[:, 1] * x[:, 1] + P[:, 2]) / d,
                 (P[:, 3] * x[:, 0] + P[:, 4] * x[:, 1] + P[:, 5]) / d]

def apply_inv(P, w, model):
    """world -> centred pixels of the image with parameters P (one row per point)."""
    if model == "sim":
        th, ls, tx, ty = P.T
        sc, c, si = np.exp(ls), np.cos(th), np.sin(th)
        dx, dy = w[:, 0] - tx, w[:, 1] - ty
        return np.c_[(c * dx + si * dy) / sc, (-si * dx + c * dy) / sc]
    M = np.empty((len(P), 3, 3))
    M[:, 0, :], M[:, 1, :] = P[:, 0:3], P[:, 3:6]
    M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = P[:, 6], P[:, 7], 1.0
    q = np.einsum("nij,nj->ni", np.linalg.inv(M), np.c_[w, np.ones(len(w))])
    return q[:, :2] / q[:, 2:3]


def pixel_error(P, ei, ej, XI, XJ, model):
    """Error of every match, in pixels."""
    if SPACE == "world":
        return np.linalg.norm(apply(P[ei], XI, model) - apply(P[ej], XJ, model), axis=1)
    return 0.5 * (np.linalg.norm(apply_inv(P[ej], apply(P[ei], XI, model), model) - XJ, axis=1)
                  + np.linalg.norm(apply_inv(P[ei], apply(P[ej], XJ, model), model) - XI, axis=1))


def params_to_matrix(p, model):
    if model == "sim":
        th, ls, tx, ty = p
        s = np.exp(ls)
        return np.array([[s * np.cos(th), -s * np.sin(th), tx],
                         [s * np.sin(th),  s * np.cos(th), ty], [0, 0, 1]])
    return np.append(p, 1.0).reshape(3, 3)


def matrix_to_params(M, model):
    if model == "sim":
        return np.array([np.arctan2(M[1, 0], M[0, 0]), np.log(np.hypot(M[0, 0], M[1, 0])), M[0, 2], M[1, 2]])
    return (M / M[2, 2]).ravel()[:8]


def plot_init(P, tree, comp_edges, arrow=150):
    pos = {k: P[k][:2, 2] for k in P}
    ang = {k: np.arctan2(P[k][1, 0], P[k][0, 0]) for k in P}

    fig, ax = plt.subplots(figsize=(8, 7))

    # graph edges not in the tree (these are the ones that will disagree with the chain)
    tree_set = {frozenset(e) for e in tree}
    for (i, j, *_) in comp_edges:
        if i in pos and j in pos and frozenset((i, j)) not in tree_set:
            ax.plot(*zip(pos[i], pos[j]), color='tab:red', lw=0.3, alpha=0.4)

    # tree edges
    for p, c in tree:
        ax.plot(*zip(pos[p], pos[c]), color='k', lw=0.8)

    # steps from the root along the tree (parents always come before children in BFS order)
    depth = {tree[0][0]: 0}
    for p, c in tree:
        depth[c] = depth[p] + 1

    keys = list(pos)
    XY = np.array([pos[k] for k in keys])
    sc = ax.scatter(*XY.T, c=[depth[k] for k in keys], cmap='viridis', s=25, zorder=3)
    plt.colorbar(sc, label='steps from root')

    # label roughly every 10 steps from the root
    step = 10
    labelled = sorted((k for k in keys if depth[k] % step == 0), key=depth.get)
    for k in labelled:
        ax.annotate(str(k), pos[k], xytext=(4, 4), textcoords='offset points',
                    fontsize=6, zorder=4,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.7, lw=0))

    # orientation of each image (its x axis in the root frame)
    ax.quiver(XY[:, 0], XY[:, 1],
              [np.cos(ang[k]) for k in keys], [np.sin(ang[k]) for k in keys],
              angles='xy', scale_units='xy', scale=1/arrow, width=0.002, color='tab:blue', zorder=2)

    ax.plot(*pos[tree[0][0]], 's', mfc='none', mec='r', ms=12)   # root
    plt.savefig(TEMP_PATH / "init.jpg", dpi = 300)

# ---------------------------------------------------------------- the optimisation
def make_fun(ei, ej, XI, XJ, model, w_scale, w_persp, half_w):
    anchor = ANCHOR[model]

    def fun(v):
        P = np.vstack([anchor, v.reshape(-1, NP[model])])
        if SPACE == "world":
            r = (apply(P[ei], XI, model) - apply(P[ej], XJ, model)).ravel()    # matched points must coincide
        else:                                                                  # ... in the pixels of both images
            r = np.concatenate([(apply_inv(P[ej], apply(P[ei], XI, model), model) - XJ).ravel(),
                                (apply_inv(P[ei], apply(P[ej], XJ, model), model) - XI).ravel()])
        if model == "sim":
            pr = w_scale * P[1:, 1]                                          # weak prior: scale ~ 1
        else:
            det = P[1:, 0] * P[1:, 4] - P[1:, 1] * P[1:, 3]
            pr = np.concatenate([w_scale * 0.5 * np.log(np.abs(det)),        # weak prior: scale ~ 1
                                 w_persp * half_w * P[1:, 6],                # weak prior: small tilt
                                 w_persp * half_w * P[1:, 7]])
        return np.concatenate([r, pr])
    return fun


def sparsity(ei, ej, nfree, model):
    """Which residual depends on which parameter (each match only involves two images)."""
    npar, N = NP[model], len(ei)
    if SPACE != "world":
        ei, ej = np.concatenate([ei, ei]), np.concatenate([ej, ej])
        N = len(ei)
    pt = np.arange(N)
    rows, cols = [], []
    for im in (ei, ej):
        m = im > 0                                       # image 0 is the fixed anchor (no free parameters)
        for ro in (0, 1):
            for q in range(npar):
                rows.append(2 * pt[m] + ro)
                cols.append(npar * (im[m] - 1) + q)
    k, base = np.arange(nfree), 2 * N
    if model == "sim":
        rows.append(base + k); cols.append(npar * k + 1)
        nr = base + nfree
    else:
        for q in (0, 1, 3, 4):
            rows.append(base + k); cols.append(npar * k + q)
        rows.append(base + nfree + k); cols.append(npar * k + 6)
        rows.append(base + 2 * nfree + k); cols.append(npar * k + 7)
        nr = base + 3 * nfree
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(nr, npar * nfree)).tocsr()


def solve_component(nodes, comp_edges, model="sim", w_scale=20.0, w_persp=20.0, half_w=400.0,
                    f_scale=2.0, thr=3.0, rounds=2, max_nfev=200, f_tol = 1e-5, v0_params=None):
    """
    nodes: image indices of one connected component (nodes[0] is the anchor, it defines the world frame).
    comp_edges: [(i, j, pi, pj), ...] with pi/pj in centred pixels of image i / j.
    Returns nodes, P (len(nodes), NP), residual of every match, edge id of every match, edges used.
    """

    root = choose_root(nodes, comp_edges)
    P0, tree = init_poses(nodes, comp_edges, thr = thr, root = root)

    if plot:
        plot_init(P0, tree, comp_edges, arrow=150)

    nodes = [k for k in nodes if k in P0]
    loc = {k: a for a, k in enumerate(nodes)}
    comp_edges = [e for e in comp_edges if e[0] in loc and e[1] in loc]
    ei = np.concatenate([np.full(len(e[2]), loc[e[0]]) for e in comp_edges])
    ej = np.concatenate([np.full(len(e[2]), loc[e[1]]) for e in comp_edges])
    eid = np.concatenate([np.full(len(e[2]), n) for n, e in enumerate(comp_edges)])
    XI = np.vstack([e[2] for e in comp_edges]).astype(np.float64)
    XJ = np.vstack([e[3] for e in comp_edges]).astype(np.float64)

    nfree = len(nodes) - 1
    v = (np.concatenate([matrix_to_params(P0[k], model) for k in nodes[1:]]) if v0_params is None else v0_params)
    mask = np.ones(len(ei), bool)
    for _ in range(rounds):                              # round 2 re-selects the matches with the solved poses
        fun = make_fun(ei[mask], ej[mask], XI[mask], XJ[mask], model, w_scale, w_persp, half_w)
        sol = least_squares(fun, v, jac_sparsity=sparsity(ei[mask], ej[mask], nfree, model),
                            loss="soft_l1", f_scale=f_scale, x_scale="jac", tr_solver="lsmr",
                            max_nfev=max_nfev, ftol=f_tol, verbose = 2)
        
        v = sol.x
        P = np.vstack([ANCHOR[model], v.reshape(-1, NP[model])])
        res = pixel_error(P, ei, ej, XI, XJ, model)
        mask = res < thr
    return nodes, P, res, eid, comp_edges


def edge_report(res, eid, comp_edges, stems, worst=20):
    """Median residual per edge, to spot bad links."""
    lens = [len(e[2]) for e in comp_edges]
    med = np.array([np.median(r) for r in np.split(res, np.cumsum(lens)[:-1])])
    print(f"edge residual (px): median {np.median(med):.2f}, 90% {np.percentile(med, 90):.2f}, max {med.max():.2f}")
    for e in np.argsort(-med)[:worst]:
        i, j = comp_edges[e][:2]
        print(f"   {stems[i]} -> {stems[j]}  ({j - i:+d})  {lens[e]} pts, median residual {med[e]:.2f} px")
    return med


# ---------------------------------------------------------------- preview mosaic
def render_preview(M, nodes, stem_to_path, stems, fxy, rel=0.25, mode="nadir", color=False):
    """
    M: {node: 3x3 matrix centred pixel of the downscaled image -> world}; world unit = downscaled pixel.
    rel: output scale relative to the downscaled images (0.25 -> 5% of full size when fxy = 0.2).
    mode: "nadir" = each pixel comes from the image whose centre is closest (least relief displacement),
          "average" = mean of all images covering the pixel.
    color: True = BGR preview (same channel order as cv.imread / cv.imwrite), False = grayscale.
    Only one image is in memory at a time.
    """
    
    flag = cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE
    first = cv.imread(str(stem_to_path[stems[nodes[0]]]), flag)

    # Get the intrinsics
    with open(IN_PATH / "intrinsics.json") as fh:
        intr = json.load(fh)
    f_full = intr['f_full']
    k1 = intr['k1']
    
    h, w = first.shape[:2]
    K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
    first = cv.undistort(first, K, dist)

    w_s, h_s = first.shape[1] * fxy, first.shape[0] * fxy
    ws_p, hs_p = int(round(w_s * rel)), int(round(h_s * rel))
    sx, sy = ws_p / w_s, hs_p / h_s                      # exact resize factors, small px -> preview px
 
    m = cv.undistort(np.full(first.shape[:2], 255, np.uint8), K, dist)
    m = cv.resize(m, (ws_p, hs_p), interpolation=cv.INTER_AREA)
    ones = ((m > 250) * 255).astype(np.uint8)

    c = np.float32([[-w_s / 2, -h_s / 2], [w_s / 2, -h_s / 2], [w_s / 2, h_s / 2], [-w_s / 2, h_s / 2]])
    allc = np.vstack([cv.perspectiveTransform(c[None], M[k])[0] for k in nodes])
    xmin, ymin = allc.min(0)
    Wc, Hc = int(np.ceil((allc[:, 0].max() - xmin) * sx)) + 1, int(np.ceil((allc[:, 1].max() - ymin) * sy)) + 1
    if Wc * Hc > 3e8:
        raise ValueError(f"Preview canvas {Wc}x{Hc} is too large, lower `rel`")
    print(f"preview canvas {Wc} x {Hc}")
 
    shape = (Hc, Wc, 3) if color else (Hc, Wc)
    mosaic = np.zeros(shape, np.uint8)
    best = np.full((Hc, Wc), np.inf, np.float32)
    acc = np.zeros(shape, np.float32) if mode == "average" else None
    cnt = np.zeros((Hc, Wc), np.float32) if mode == "average" else None
    yy, xx = np.mgrid[0:hs_p, 0:ws_p].astype(np.float32)
    dist = np.hypot(xx - ws_p / 2, yy - hs_p / 2).astype(np.float32)
 
    Cm = np.array([[1 / sx, 0, -w_s / 2], [0, 1 / sy, -h_s / 2], [0, 0, 1]])          # preview px -> centred
    Sc = np.array([[sx, 0, -xmin * sx], [0, sy, -ymin * sy], [0, 0, 1]])              # world -> canvas
    for k in tqdm(nodes):
        img = cv.imread(str(stem_to_path[stems[k]]), flag)

        h, w = img.shape[:2]
        K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
        _dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
        img = cv.undistort(img, K, _dist)

        small = cv.resize(img, (ws_p, hs_p), interpolation=cv.INTER_AREA)
        Mk = Sc @ M[k] @ Cm
        warped = cv.warpPerspective(small, Mk, (Wc, Hc))
        valid = cv.warpPerspective(ones, Mk, (Wc, Hc), flags=cv.INTER_NEAREST)
        valid = cv.erode(valid, np.ones((3, 3), np.uint8)) > 0        # drop the interpolated border pixels
        if mode == "nadir":
            dw = cv.warpPerspective(dist, Mk, (Wc, Hc))
            better = valid & (dw < best)
            mosaic[better] = warped[better]
            best[better] = dw[better]
        else:
            acc += warped * (valid[..., None] if color else valid)
            cnt += valid
    if mode == "average":
        mosaic = (acc / (np.maximum(cnt, 1)[..., None] if color else np.maximum(cnt, 1))).astype(np.uint8)
    return mosaic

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

    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    # Get the edges
    with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
        D = pickle.load(fh)
    edges = D['edges']
    stems = D['stems']
    n = len(stems)

    USE_HOMOG = True                                     # second stage with a homography per image
    PREVIEW_COLOR = True     

    MIN_PTS = 20
    THR_PIX = 3
    RATIO = 0.75
    MAX_PTS = 300
    SCALE = 0.2

    G = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(n, n))
    ncomp, labels = connected_components(G, directed=False)
    sizes = np.bincount(labels)
    print(f"{ncomp} connected components, sizes: {sizes[sizes > 1].tolist()} (+{(sizes == 1).sum()} isolated images)")

    M_all = np.full((n, 3, 3), np.nan)
    comp_id = np.where(sizes == sizes.max())[0]

    nodes = sorted(np.where(labels == comp_id)[0].tolist())
    comp_edges = [e[:4] for e in edges if labels[e[0]] == comp_id]
    print(f"\nUsing images {stems[nodes[0]]} ... {stems[nodes[-1]]} ({len(nodes)} images, {len(comp_edges)} edges)")

    nodes, P, res, eid, ce = solve_component(nodes, comp_edges, thr = THR_PIX, rounds=1, model="sim", 
        w_scale = 100., f_scale = 2.)
    print("similarity stage:")
    med = edge_report(res, eid, ce, stems)
    model = "sim"

    if USE_HOMOG:

        # # 1. drop gross outlier edges
        # _med, _perc = np.median(med), np.percentile(med, 90)
        # limit = _med + 3 * _perc
        # bad = med > limit
        # print(f"dropping {bad.sum()} of {len(ce)} edges (limit {limit:.2f} px): "+ ", ".join(f"{ce[k][0]}-{ce[k][1]}" for k in np.where(bad)[0]))
        # ce = [e for e, b in zip(ce, bad) if not b]

        # # 2. keep the largest connected group (pruning can disconnect frames)
        # G = csr_matrix((np.ones(len(ce)), ([e[0] for e in ce], [e[1] for e in ce])), shape=(n, n))
        # _, lab = connected_components(G, directed=False)
        # main = np.bincount(lab[nodes]).argmax()
        # row = {k: a for a, k in enumerate(nodes)}
        # nodes_h = [k for k in nodes if lab[k] == main]
        # ce = [e for e in ce if lab[e[0]] == main]
        # print(f"{len(nodes) - len(nodes_h)} frames left out")

        # # 3. start poses for exactly those nodes, relative to the new anchor nodes_h[0]
        # Ms = {k: params_to_matrix(P[row[k]], "sim") for k in nodes_h}
        # T0 = np.linalg.inv(Ms[nodes_h[0]])
        # v0 = np.concatenate([matrix_to_params(T0 @ Ms[k], "homog") for k in nodes_h[1:]])

        v0 = np.concatenate([matrix_to_params(params_to_matrix(P[a], "sim"), "homog") for a in range(1, len(nodes))])
        nodes, P, res, eid, ce = solve_component(nodes, ce, model="homog", v0_params=v0, 
            rounds=1, f_tol=1e-4, w_scale = 100., w_persp = 1000., thr = THR_PIX, f_scale = 2.)

        print("homography stage:")
        edge_report(res, eid, ce, stems)
        model = "homog"

    for a, k in enumerate(nodes):
        M_all[k] = params_to_matrix(P[a], model)

    np.savez(OUT_PATH / "poses.npz", M=M_all, stems=np.array(stems), fxy=SCALE)
    print("\nposes saved in", OUT_PATH / "poses.npz")

    # data  = np.load(OUT_PATH / "poses.npz")
    # M_all = data["M"]
    # stems = [str(s) for s in data["stems"]]
    # fxy   = float(data["fxy"])

    # drop = weak_nodes(comp_edges, chain_gap=1, min_far=1)
    # print(f"dropping {len(drop)} weak nodes: {sorted(drop)}")

    # # keep M_all indexed by original node id (shape (n, 3, 3)); just restrict which nodes we render
    # nodes = [k for k in nodes if k not in drop]

    # trajectory of the image centres in the world frame, coloured by component
    cen = np.array([cv.perspectiveTransform(np.zeros((1, 1, 2), np.float32), M)[0, 0] 
                    if np.isfinite(M).all() else [np.nan, np.nan]
                    for M in M_all])
    plt.figure(); plt.scatter(cen[:, 0], cen[:, 1], s=8); plt.gca().invert_yaxis(); plt.axis("equal")
    plt.title("image centres in the world frame")
    plt.savefig(TEMP_PATH / 'img_centers.jpg', dpi = 300)

    stem_to_path = {p.stem: p for p in IMG_PATH.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}}
    prev = render_preview({k: M_all[k] for k in nodes}, nodes, stem_to_path, stems, SCALE, rel=1, mode="average", color = PREVIEW_COLOR)
    cv.imwrite(str(OUT_PATH / "preview.png"), prev)

