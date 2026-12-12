from pathlib import Path
import cv2 as cv
import torch
import numpy as np
import json
import os
from tqdm import tqdm
import pickle
import colorsys
from itertools import product
from scipy.spatial import cKDTree

import pdb

import matplotlib.pyplot as plt
plt.ion()

import sys
sys.path.append('./accelerated_features')  # Path to the cloned folder

from modules.xfeat import XFeat

from func import get_graph, get_angle, detect_jumps, fraction_candidates, extract, match_pair, choose_root, init_poses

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
    step = 5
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
    plt.savefig(TEMP_PATH / "init_pos_CLE.jpg", dpi = 300)
    plt.close('all')

def build_mosaic(img1, img2, H_pix, blend="average"):
    """ Build a mosaic from two images with known homography
       H_pix: 3x3, pixel of image 1 -> pixel of image 2 (any model, converted with C1/C2 beforehand)."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    Hinv = np.linalg.inv(H_pix)                        # image 2 -> image 1 frame
    Hinv /= Hinv[2, 2]

    corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    corners2 = cv.perspectiveTransform(corners2[None], Hinv)[0]
    all_pts = np.vstack([corners2, [[0, 0], [w1, 0], [w1, h1], [0, h1]]])
    x_min, y_min = np.floor(all_pts.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_pts.max(axis=0)).astype(int)
    W, Hc = int(x_max - x_min), int(y_max - y_min)
    if W * Hc > 150 * max(w1 * h1, w2 * h2):
        raise ValueError(f"Canvas {W}x{Hc} is implausibly large, the transform is probably degenerate for {W * Hc/max(w1 * h1, w2 * h2)}.")

    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], np.float64)
    M1, M2 = T, T @ Hinv

    warp1 = cv.warpPerspective(img1, M1, (W, Hc))
    m = (img1 if img1.ndim == 2 else img1.max(axis=2)) > 0
    m = m.astype(np.uint8) * 255
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ones1 = cv.erode(m, np.ones((2 * 3 + 1, 2 * 3 + 1), np.uint8))
    mask1 = cv.warpPerspective(ones1, M1, (W, Hc), flags=cv.INTER_NEAREST) > 0

    warp2 = cv.warpPerspective(img2, M2, (W, Hc))
    m = (img2 if img2.ndim == 2 else img2.max(axis=2)) > 0
    m = m.astype(np.uint8) * 255
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ones2 = cv.erode(m, np.ones((2 * 3 + 1, 2 * 3 + 1), np.uint8))
    mask2 = cv.warpPerspective(ones2, M2, (W, Hc), flags=cv.INTER_NEAREST) > 0

    if blend == "second":
        mosaic = warp1.copy(); mosaic[mask2] = warp2[mask2]
    elif blend == "first":
        mosaic = warp2.copy(); mosaic[mask1] = warp1[mask1]
    elif blend == "average":
        w = mask1.astype(np.float32) + mask2.astype(np.float32)
        w[w == 0] = 1
        a, b = warp1.astype(np.float32), warp2.astype(np.float32)
        if a.ndim == 3:
            w, m1, m2 = w[..., None], mask1[..., None], mask2[..., None]
        else:
            m1, m2 = mask1, mask2
        mosaic = np.clip((a * m1 + b * m2) / w, 0, 255).astype(np.uint8)
    else:
        raise ValueError("blend must be 'average', 'second' or 'first'")
    return mosaic

def write_stats(img, stats, origin=(10, 30), font=cv.FONT_HERSHEY_SIMPLEX,
                font_scale=1.2, color=(0, 255, 0), thickness=1, line_gap=28,
                bg_color=None):
    """Draw a list of strings on top-left of img (in-place)."""
    img = img.copy() if img.dtype != np.uint8 else img  # ensure writable

    if bg_color is not None:
        # semi-transparent background box
        h = line_gap * len(stats) + 10
        w = max(cv.getTextSize(s, font, font_scale, thickness)[0][0] for s in stats) + 20
        overlay = img.copy()
        cv.rectangle(overlay, (0, 0), (w, h), bg_color, -1)
        cv.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    x0, y0 = origin
    for i, text in enumerate(stats):
        cv.putText(img, text, (x0, y0 + i * line_gap), font, font_scale,
                   color, thickness, cv.LINE_AA)
    return img

def plot_homog(img_A, img_B, pi, pj, H, TEMP_PATH):
    '''Plot the linked images and homography'''


    img_A = cv.cvtColor(img_A, cv.COLOR_BGR2GRAY)
    img_B = cv.cvtColor(img_B, cv.COLOR_BGR2GRAY)
    h, w = img_A.shape[:2]

    kp_a = [cv.KeyPoint(float(x + w / 2), float(y + h / 2), 8) for x, y in pi]
    kp_b = [cv.KeyPoint(float(x + w / 2), float(y + h / 2), 8) for x, y in pj]
    full = [cv.DMatch(i, i, 0.0) for i in range(len(kp_a))]
    _img = cv.drawMatches(img_A,kp_a,img_B,kp_b,full,None,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    stats = [
        f"pair: {stems[i]} - {stems[j]}",
        f"N match: {len(pi)}",
        f"shift in x: {np.mean(pi - pj, axis = 0)[0]:.1f} pix",
        f"shift in y: {np.mean(pi - pj, axis = 0)[1]:.1f} pix",
        f"spread in x: {np.std(pi - pj, axis = 0)[0]:.1f} pix",
        f"spread in y: {np.std(pi - pj, axis = 0)[1]:.1f} pix",
            ]
    _img = write_stats(_img, stats, bg_color=(0, 0, 0))

    TEMP_PATH_MATCHES = TEMP_PATH / "matches"
    TEMP_PATH_MATCHES.mkdir(parents=True, exist_ok=True)

    cv.imwrite(str((TEMP_PATH_MATCHES / f"{stems[i]}_{stems[j]}").with_suffix(".jpg")), _img)


    C1 = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])   # pixel -> centred, image i
    C2 = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])   # pixel -> centred, image ii
    H_pix = np.linalg.inv(C2) @ H @ C1
    H_pix /= H_pix[2, 2]
    _img = build_mosaic(img_A, img_B, H_pix, blend="average")

    TEMP_PATH_HOMOG = TEMP_PATH / "homog"
    TEMP_PATH_HOMOG.mkdir(parents=True, exist_ok=True)

    cv.imwrite(str((TEMP_PATH_HOMOG / f"{stems[i]}_{stems[j]}_mosaic").with_suffix(".jpg")), _img)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    # Automatically loads ./accelerated_features/weights/xfeat.pt
    xfeat = XFeat()

    plot = True
    rng = np.random.default_rng(0)

    # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS_S1"
    OUT_PATH = PROJECT_PATH / f"OUT_S1"
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    OUT_DIR_EDGES = (OUT_PATH / "edges")
    OUT_DIR_EDGES.mkdir(parents=True, exist_ok=True)
    OUT_DIR_FEATURES = (OUT_PATH / "features")
    OUT_DIR_FEATURES.mkdir(parents=True, exist_ok=True)
    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    MAX_PTS = 100
    N_MIN = 50
    N_MIN_12 = 30
    SCALE = 0.2
    OFFSETS_MAX = 4
    N_CONNECTION_MAX = 10 # maximum number of images to look at to try and connect two consecutive components
    THR_PIX = 3
    MIN_N_IMG = 8
    N_CROSS_ACCEPT = 1
    RATIO = 0.75
    TOL = 0.1
    nfeatures = 0
    contrastThreshold = 0.05
    edgeThreshold = 10
    sigma = 3.6
    nOctaveLayers = 3
    clipLimit = 3
    tileGridSize = (4,4)

    # Type of images accepted
    IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

    # List img files
    img_files = [f for f in os.listdir(IMG_PATH) if f.lower().endswith(IMG_EXT)]
    stems = np.sort([Path(f).stem for f in img_files])
    N_STEMS = len(stems)

    # Get the intrinsics
    if Path(IN_PATH / "intrinsics.json").exists():
        with open(IN_PATH / "intrinsics.json") as fh:
            intr = json.load(fh)
        f_full = intr['f_full']
        k1 = intr['k1']
    else:
        print("I cannot find any intrinsic parameters. Assuming the images have no distortions.")
        f_full = 1.
        k1 = 0.

    img = cv.imread(IMG_PATH / f"{stems[0]}.JPG", cv.IMREAD_COLOR)
    H, W = img.shape[:2]
    K = np.array([[f_full, 0, W / 2], [0, f_full, H / 2], [0, 0, 1]])
    DIST = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    # MATCHING
    if os.path.exists(OUT_DIR_EDGES / "edges.pkl"):
        with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
            D = pickle.load(fh)
        edges = D['edges']
        info = D['info']
        failed = D['failed']
    else:
        edges, info, failed  = [], [], []

    done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
    done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

    for i in tqdm(range(len(stems) - 1), desc="Matching"):
               
        for off in range(1, OFFSETS_MAX+1):
            j = i + off
            if j >= len(stems):
                continue

            if abs(i - j) ==  1:
                _N_MIN = N_MIN_12
            else:
                _N_MIN = N_MIN

            if (i, j) in done: continue

            img_A = cv.imread(IMG_PATH / f"{stems[i]}.JPG", cv.IMREAD_COLOR)
            # img_A = cv.imread(IMG_PATH / f"PA131068.JPG", cv.IMREAD_COLOR)
            img_A = cv.undistort(img_A, K, DIST)
            img_A = cv.resize(img_A, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
            h, w = img_A.shape[:2]

            img_B = cv.imread(IMG_PATH / f"{stems[j]}.JPG", cv.IMREAD_COLOR)
            # img_B = cv.imread(IMG_PATH / f"PA131069.JPG", cv.IMREAD_COLOR)
            img_B = cv.undistort(img_B, K, DIST)
            img_B = cv.resize(img_B, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)

            pa, pb = xfeat.match_xfeat_star(img_A, img_B, top_k = 2000)

            pi = pa - np.array([w/2., h/2.]) # Centered coordinate
            pj = pb - np.array([w/2., h/2.])
            H, inl = cv.findHomography(pi, pj, cv.RANSAC, ransacReprojThreshold=THR_PIX, maxIters=10000, confidence=0.99)
            pi = pi[inl.ravel().astype(bool)]
            pj = pj[inl.ravel().astype(bool)]
            
            if H is None or inl.sum() < _N_MIN:
                
                if i in [inf[0] for inf in info]:continue
                
                pts_A, des_A = extract(IMG_PATH / f"{stems[i]}.JPG", OUT_DIR_FEATURES, 
                    nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                    sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                    scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                pts_B, des_B = extract(IMG_PATH / f"{stems[j]}.JPG", OUT_DIR_FEATURES, 
                    nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                    sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                    scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                A = {"pts":pts_A, "des":des_A}
                B = {"pts":pts_B, "des":des_B}
                res = match_pair(A, B, ratio = RATIO, n_min = _N_MIN, thr = THR_PIX)
                
                if res is None:
                    failed.append((i, j))
                    continue
                
                # print(f"{stems[i]} -- {stems[j]} NEW")
                H, pi, pj = res

            if len(pi) > MAX_PTS:
                sel = rng.choice(len(pi), MAX_PTS, replace=False)
                pi, pj = pi[sel], pj[sel]

            if plot:
                plot_homog(img_A, img_B, pi, pj, H, TEMP_PATH)                

            edges.append((i, j, pi, pj, H))
            info.append((i, j, len(pi)))

    edges = sorted(edges, key=lambda e: (e[0], e[1]))
    info = sorted(info, key=lambda e: (e[0], e[1]))
    failed = sorted(failed, key=lambda e: (e[0], e[1]))
    
    done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
    done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}
    
    comp, sizes, _, _, _ = get_graph(edges, N_STEMS)
    N_chains = sizes[sizes > MIN_N_IMG].shape[0]
    print(f"\n------\nN_chains (> {MIN_N_IMG} IMGS): {N_chains}, N_links: {len(edges)}")
    if len(edges) == 0:
        raise ValueError("Failed to create any edges...")
    with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: pickle.dump({"stems": stems, "edges": edges, "info": info, "failed": failed}, fh)
    
    # ------------------------
    # CLOSE LOOP ANGLE
    N_EDGES = -99.
    while len(edges) != N_EDGES:

        N_EDGES = len(edges)
        comp, sizes, _, _, _ = get_graph(edges, N_STEMS)

        valid_comp = [c for c in np.where(sizes > MIN_N_IMG)[0]]
        x_turn = []
        start = 0
        angc = None
        for c in np.sort(np.unique(valid_comp)):

            if angc is None:
                angc = {int(np.where(comp == c)[0][0]): 0.0}
            else:
                angc[int(np.where(comp == c)[0][0])] = list(angc.values())[-1]

            for e in edges:
                i, j, H = e[0], e[1], e[4]
                if comp[i] != c or i not in angc:
                    continue
                t = angc[i] + get_angle(np.linalg.inv(H), 0.0, 0.0)
                angc[j] = float(t) if j not in angc else float(np.arctan2(np.sin(angc[j]) + np.sin(t), np.cos(angc[j]) + np.cos(t)))

        xc = np.array(sorted(angc))
        ac = np.array([angc[k] for k in xc])
            
        events = detect_jumps(xc, ac)
        x_turn = [int(np.round(e['x_center'])) for e in events]
        labels = np.searchsorted(x_turn, xc)

        if plot:

            N = len(np.unique(labels))
            hues = [i / N for i in range(N)]
            colors = [colorsys.hsv_to_rgb(h, 0.7, 0.9) for h in hues]
            for i, lab in enumerate(np.unique(labels)):
                plt.plot(xc[labels == lab], ac[labels == lab], color = colors[i])
            for t in x_turn:
                plt.axvline(t, color='r', ls='--', lw=0.5)
            plt.xlabel('stem ID')
            plt.ylabel('angle')
            plt.savefig(TEMP_PATH / 'scan_angle.jpg', dpi = 300)
            plt.close('all')

        branches = {k:[f for f in xc[labels == k].tolist()] for k in range(labels.max()+1)}
        candidates = fraction_candidates(branches, tol=TOL, reverse=True)

        for cand in tqdm(candidates, desc = "Matching Candidates (angle)"):

            if cand in done: continue

            i, j = cand

            img_A = cv.imread(IMG_PATH / f"{stems[i]}.JPG", cv.IMREAD_COLOR)    
            img_A = cv.undistort(img_A, K, DIST)
            img_A = cv.resize(img_A, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
            h, w = img_A.shape[:2]

            img_B = cv.imread(IMG_PATH / f"{stems[j]}.JPG", cv.IMREAD_COLOR)
            img_B = cv.undistort(img_B, K, DIST)
            img_B = cv.resize(img_B, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)

            M = cv.getRotationMatrix2D((w / 2, h / 2), 180, 1.0)          # positive angle = counter-clockwise in OpenCV
            c, s = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
            M[0, 2] += nw / 2 - w / 2
            M[1, 2] += nh / 2 - h / 2
            img_B_rot = cv.warpAffine(img_B, M, (nw, nh), flags=cv.INTER_LINEAR)
            Minv = cv.invertAffineTransform(M)

            pa, pb = xfeat.match_xfeat_star(img_A, img_B_rot, top_k = 8000) # More precise beacuse there is rotation involved
            pb = cv.transform(pb.reshape(-1, 1, 2), Minv).reshape(-1, 2)
        
            pi = pa - np.array([w/2., h/2.]) # Centered coordinate
            pj = pb - np.array([w/2., h/2.])
            H, inl = cv.findHomography(pi, pj, cv.RANSAC, ransacReprojThreshold=THR_PIX, maxIters=10000, confidence=0.99)
            pi = pi[inl.ravel().astype(bool)]
            pj = pj[inl.ravel().astype(bool)]
            
            if H is None or inl.sum() < _N_MIN:
                
                pts_A, des_A = extract(IMG_PATH / f"{stems[i]}.JPG", OUT_DIR_FEATURES, 
                    nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                    sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                    scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                pts_B, des_B = extract(IMG_PATH / f"{stems[j]}.JPG", OUT_DIR_FEATURES, 
                    nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                    sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                    scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                A = {"pts":pts_A, "des":des_A}
                B = {"pts":pts_B, "des":des_B}
                res = match_pair(A, B, ratio = RATIO, n_min = _N_MIN, thr = THR_PIX)
                
                if res is None:
                    failed.append((i, j))
                    continue

                print(f"NEW PAIR: {stems[i]}--{stems[j]}")
                H, pi, pj = res

            else:
                print(f"NEW PAIR IA: {stems[i]}--{stems[j]}")

            if len(pi) > MAX_PTS:
                sel = rng.choice(len(pi), MAX_PTS, replace=False)
                pi, pj = pi[sel], pj[sel]

            if plot:
                plot_homog(img_A, img_B, pi, pj, H, TEMP_PATH)                
            
            edges.append((i, j, pi, pj, H))
            info.append((i, j, len(pi)))
        
        edges = sorted(edges, key=lambda e: (e[0], e[1]))
        info = sorted(info, key=lambda e: (e[0], e[1]))
        failed = sorted(failed, key=lambda e: (e[0], e[1]))

        done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
        done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

        comp, sizes, _, _, _ = get_graph(edges, N_STEMS)
        N_chains = sizes[sizes > MIN_N_IMG].shape[0]

        print(f"\n------\nN_chains (> {MIN_N_IMG} IMGS): {N_chains}, N_links: {len(edges)}")
        
        with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: pickle.dump({"stems": stems, "edges": edges, "info": info, "failed": failed}, fh)
    
    # -------------- 
    # CLOSE LOOP COMP
    valid_comp = [c for c in np.where(sizes > MIN_N_IMG)[0]]
    idx_imgs = np.arange(N_STEMS)
    angle = [0, 180]
    for k in range(len(valid_comp)-1):

        branch_i = idx_imgs[comp == valid_comp[k]]
        branch_j = idx_imgs[comp == valid_comp[k+1]]

        for ii in tqdm(range(N_CONNECTION_MAX), desc=f"Matching candidates comp.: {valid_comp[k]}--{valid_comp[k+1]}"):
            
            i = branch_i[::-1][ii]

            N_ATTEMPT_j = 0
            for j in branch_j:   

                N_ATTEMPT_j += 1
                if N_ATTEMPT_j > N_CONNECTION_MAX:
                    break

                if (i, j) in done: continue
                
                for ang in angle:

                    img_A = cv.imread(IMG_PATH / f"{stems[i]}.JPG", cv.IMREAD_COLOR)
                    img_A = cv.undistort(img_A, K, DIST)
                    img_A = cv.resize(img_A, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
                    h, w = img_A.shape[:2]

                    img_B = cv.imread(IMG_PATH / f"{stems[j]}.JPG", cv.IMREAD_COLOR)
                    img_B = cv.undistort(img_B, K, DIST)
                    img_B = cv.resize(img_B, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)

                    # Rotate image B
                    Minv = None
                    if ang != 0:
                        M = cv.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)          # positive angle = counter-clockwise in OpenCV
                        c, s = abs(M[0, 0]), abs(M[0, 1])
                        nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
                        M[0, 2] += nw / 2 - w / 2
                        M[1, 2] += nh / 2 - h / 2
                        img_B_rot = cv.warpAffine(img_B, M, (nw, nh), flags=cv.INTER_LINEAR)
                        Minv = cv.invertAffineTransform(M)
                    else:
                        img_B_rot = img_B.copy()

                    pa, pb = xfeat.match_xfeat_star(img_A, img_B_rot, top_k = 8000) # More precise beacuse there is rotation involved
                    if Minv is not None: # remove the artificial rotation: back to the ORIGINAL image B
                        pb = cv.transform(pb.reshape(-1, 1, 2), Minv).reshape(-1, 2)
                    
                    pi = pa - np.array([w/2., h/2.]) # Centered coordinate
                    pj = pb - np.array([w/2., h/2.])
                    H, inl = cv.findHomography(pi, pj, cv.RANSAC, ransacReprojThreshold=THR_PIX, maxIters=10000, confidence=0.99)
                    pi = pi[inl.ravel().astype(bool)]
                    pj = pj[inl.ravel().astype(bool)]

                    if inl.sum() > N_MIN:
                        break
                
                if H is None or inl.sum() < N_MIN:

                    pts_A, des_A = extract(IMG_PATH / f"{stems[i]}.JPG", OUT_DIR_FEATURES, 
                        nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                        sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                        scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                    pts_B, des_B = extract(IMG_PATH / f"{stems[j]}.JPG", OUT_DIR_FEATURES, 
                        nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                        sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                        scale = SCALE, f_full = f_full, k1 = k1, redo = False, imgs_tocheck=['B'])
                    A = {"pts":pts_A, "des":des_A}
                    B = {"pts":pts_B, "des":des_B}
                    res = match_pair(A, B, ratio = RATIO, n_min = _N_MIN, thr = THR_PIX)
                    
                    if res is None:
                        failed.append((i, j))
                        continue

                    print(f"NEW PAIR: {stems[i]}--{stems[j]}")
                    H, pi, pj = res
                else:
                    print(f"NEW PAIR IA: {stems[i]}--{stems[j]}")

                if len(pi) > MAX_PTS:
                    sel = rng.choice(len(pi), MAX_PTS, replace=False)
                    pi, pj = pi[sel], pj[sel]

                if plot:
                    plot_homog(img_A, img_B, pi, pj, H, TEMP_PATH)             
                
                edges.append((i, j, pi, pj, H))
                info.append((i, j, len(pi)))

                # Component is connected
                break

    edges = sorted(edges, key=lambda e: (e[0], e[1]))
    info = sorted(info, key=lambda e: (e[0], e[1]))
    failed = sorted(failed, key=lambda e: (e[0], e[1]))

    done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
    done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

    comp, sizes, _, _, _ = get_graph(edges, N_STEMS)
    N_chains = sizes[sizes > MIN_N_IMG].shape[0]

    print(f"\n------\nN_chains (> {MIN_N_IMG} IMGS): {N_chains}, N_links: {len(edges)}")
    
    with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: pickle.dump({"stems": stems, "edges": edges, "info": info, "failed": failed}, fh)


    comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)
    root = choose_root(nodes, comp_edges)
    P0, tree = init_poses(nodes, comp_edges, thr=100, root=root)
    T = np.linalg.inv(P0[nodes[0]])
    P0 = {k: T @ P0[k] for k in P0}
    if plot:
        plot_init(P0, tree, comp_edges, arrow=150)

    # ADD KNN

    pdb.set_trace()
    # CLOSE LOOP KNN        
    # get the component of the graph and the main component
    comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)

    # Get the tree and the position X, Y in this tree
    root = choose_root(nodes, comp_edges)
    P, tree = init_poses(nodes, comp_edges, thr = 100, root = root)   # the largest component, as in your else branch
    keys = np.array(sorted(P))
    XY = np.array([P[k][:2, 2] for k in keys])
    tree = cKDTree(XY)




















    

    
    



    pdb.set_trace()




    