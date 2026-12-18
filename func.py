import os
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import binary_dilation, label
from collections import deque
from tqdm import tqdm
from skimage import exposure
import json
from collections import Counter

import sys
sys.path.append('./accelerated_features')  # Path to the cloned folder

from modules.xfeat import XFeat

def match_cand(candidates, IMG_PATH, stems, OUT_DIR_FEATURES, N_MIN, N_MIN_12, K, DIST, SCALE, THR_PIX, RATIO, MAX_PTS,
    edges = [], failed = [], info = [], 
    nfeatures=0, contrastThreshold=0.05, edgeThreshold=10, sigma=3.6, top_k = 2000, star = False,
    nOctaveLayers=3, clipLimit=3, tileGridSize=(4,4), redo=False, imgs_tocheck=['B'], TQDM_DESC = None, ANGLE = [0]):

    rng = np.random.default_rng(0)
    xfeat = XFeat()

    for cand in tqdm(candidates, desc=TQDM_DESC):

        i, j = cand
        # print(f"{stems[i]}--{stems[j]}")

        if abs(i - j) ==  1:
            _N_MIN = N_MIN_12
        else:
            _N_MIN = N_MIN

        img_A = cv.imread(IMG_PATH / f"{stems[i]}.JPG", cv.IMREAD_COLOR)
        img_A = cv.undistort(img_A, K, DIST) # DO NOT REMOVE
        img_A = cv.resize(img_A, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
        h, w = img_A.shape[:2]

        img_B = cv.imread(IMG_PATH / f"{stems[j]}.JPG", cv.IMREAD_COLOR)
        img_B = cv.undistort(img_B, K, DIST)
        img_B = cv.resize(img_B, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)

        for ang in ANGLE:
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

            if star:
                pa, pb = xfeat.match_xfeat_star(img_A, img_B_rot, top_k = top_k) # IA matching
            else:
                pa, pb = xfeat.match_xfeat(img_A, img_B_rot, top_k = top_k) # IA matching

            if Minv is not None: # remove the artificial rotation: back to the ORIGINAL image B
                pb = cv.transform(pb.reshape(-1, 1, 2), Minv).reshape(-1, 2)

            pi = pa - np.array([w/2., h/2.]) # Centered coordinate
            pj = pb - np.array([w/2., h/2.])
            H, inl = cv.findHomography(pi, pj, cv.RANSAC, ransacReprojThreshold=THR_PIX, maxIters=10000, confidence=0.99)
            pi = pi[inl.ravel().astype(bool)]
            pj = pj[inl.ravel().astype(bool)]

            if inl.sum() > N_MIN:
                break

        if H is None or inl.sum() < _N_MIN:

            pts_A, des_A = extract(IMG_PATH / f"{stems[i]}.JPG", OUT_DIR_FEATURES, 
                nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                scale = SCALE, K = K, DIST = DIST, redo = False, imgs_tocheck=['B'])
            pts_B, des_B = extract(IMG_PATH / f"{stems[j]}.JPG", OUT_DIR_FEATURES, 
                nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
                sigma=sigma, nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, 
                scale = SCALE, K = K, DIST = DIST, redo = False, imgs_tocheck=['B'])
            A = {"pts":pts_A, "des":des_A}
            B = {"pts":pts_B, "des":des_B}
            res = match_pair(A, B, ratio = RATIO, n_min = _N_MIN, thr = THR_PIX)

            if res is None:
                # print(f"{stems[i]}--{stems[j]}: FAILED")
                failed.append((i, j))
                continue
            
            H, pi, pj = res
            # print(f"{stems[i]}--{stems[j]}: PASSED NON-IA")

        # else:
        #     print(f"{stems[i]}--{stems[j]}: PASSED IA")

        if len(pi) > MAX_PTS:
            sel = rng.choice(len(pi), MAX_PTS, replace=False)
            pi, pj = pi[sel], pj[sel]

        edges.append((i, j, pi, pj, H))
        info.append((i, j, len(pi)))

    return edges, info, failed

def get_graph(edges, N_STEMS):

    G = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(N_STEMS, N_STEMS))
    ncomp, comp = connected_components(G, directed=False)
    sizes = np.bincount(comp)

    comp_id = np.where(sizes == sizes.max())[0]
    nodes = sorted(np.where(comp == comp_id)[0].tolist())
    comp_edges = [e[:4] for e in edges if comp[e[0]] == comp_id]

    return comp, sizes, comp_id, nodes, comp_edges

def get_angle(H, x, y):
    p = H @ np.array([x, y, 1.0])
    u, v = p[0] / p[2], p[1] / p[2]
    J = (H[:2, :2] - np.outer([u, v], H[2, :2])) / p[2]
    a = (J[0, 0] + J[1, 1]) / 2          # s*cos(theta)
    b = (J[1, 0] - J[0, 1]) / 2          # s*sin(theta)
    return np.arctan2(b, a)

def fraction_candidates(branches, tol=0.10, reverse=True, N_MAX=None, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    candidates = []
    for k in range(len(branches) - 1):
        A, B = branches[k], branches[k + 1]
        if len(A) == 0 or len(B) == 0:
            continue
        tA, tB = branch_fraction(A), branch_fraction(B)
        B_arr = np.array(B)
        for i, t in zip(A, tA):
            target = 1 - t if reverse else t
            js = B_arr[np.abs(tB - target) <= tol]

            if len(js) == 0:
                continue
            if N_MAX is not None:
                if len(js) > N_MAX:
                    js = rng.choice(js, N_MAX, replace=False)

            candidates += [(i, int(j)) for j in js]
    return candidates

# def fraction_candidates(branches, tol=0.10, reverse=True):
#     candidates = []
#     for k in range(len(branches) - 1):
#         A, B = branches[k], branches[k + 1]
#         if len(A) == 0 or len(B) == 0:
#             continue
#         tA, tB = branch_fraction(A), branch_fraction(B)
#         for i, t in zip(A, tA):
#             target = 1 - t if reverse else t
#             for j in np.array(B)[np.abs(tB - target) <= tol]:

#                 import pdb
#                 pdb.set_trace()

#                 candidates.append((i, int(j)))
#     return candidates

def branch_fraction(frames):
    """Fraction (0..1) of each frame along its branch, by frame index (time), so gaps don't distort it."""
    f = np.array(frames, float)
    return (f - f[0]) / max(f[-1] - f[0], 1)

def detect_jumps(x, y, w=10, thresh=0.5, merge=10):
    """
    w      : half-window (points) used to estimate the level before/after
    thresh : minimum level change to count as a jump (tune to your data)
    merge  : flagged points closer than this are merged into one event
    """
    n = len(y)
    score = np.zeros(n)
    for i in range(w, n - w):
        before = np.median(y[i - w:i])
        after  = np.median(y[i + 1:i + 1 + w])
        score[i] = abs(after - before)

    flagged = score > thresh
    # merge neighbouring detections (the noisy transition points) into one blob
    blobs, n_blobs = label(binary_dilation(flagged, iterations=merge // 2))

    events = []
    for k in range(1, n_blobs + 1):
        idx = np.where((blobs == k) & flagged)[0]
        if idx.size:
            events.append({
                "x_start": x[idx[0]],
                "x_end":   x[idx[-1]],
                "x_center": x[idx].mean(),
                "amplitude": score[idx].max(),
            })
    return events

def choose_root(nodes, comp_edges, far=20, far_bonus=3.0):
    score = {k: 0.0 for k in nodes}
    for (i, j, pi, pj) in comp_edges:
        wgt = len(pi)
        if abs(i - j) >= far:
            wgt *= far_bonus
        score[i] += wgt
        score[j] += wgt
    return max(score, key=score.get)

def init_poses(nodes, comp_edges, thr = 3, root=None):
    """Chain a similarity along a BFS spanning tree (strongest edges first). Root = identity."""
    adj = {k: [] for k in nodes}
    for (i, j, pi, pj) in comp_edges:
        T, _ = cv.estimateAffinePartial2D(pj, pi, method=cv.RANSAC, ransacReprojThreshold=thr)
        if T is None:
            continue
        s = np.hypot(T[0, 0], T[1, 0])
        T[:2, :2] /= s  # Force initial scale = 1.0 along the spanning tree
        T3 = np.vstack([T, [0, 0, 1]])                  # centred pixel of j -> centred pixel of i
        adj[i].append((j, T3, len(pi)))
        adj[j].append((i, np.linalg.inv(T3), len(pi)))

    root = nodes[0] if root is None else root
    if root not in adj:
        raise ValueError(f"root {root} is not in nodes")

    P = {root: np.eye(3)}
    tree = []
    q = deque([root])
    while q:
        k = q.popleft()
        for new, M, _ in sorted(adj[k], key=lambda t: -t[2]):
            if new not in P:
                P[new] = P[k] @ M
                tree.append((k, new))
                q.append(new)
    return P, tree

def match_pair(a, b, ratio=0.75, n_min=50, thr = 3, img_a = None, img_b = None):
    '''Take the pairs and use the BF matcher'''
    #--------------------------------
    
    # BF matcher
    bf = cv.BFMatcher(cv.NORM_L2)

    ''' Match the features, keep only the good one (RANSAC) '''
    m = bf.knnMatch(a["des"], b["des"], k=2) # Match

    good = [x for x, y in m if x.distance < ratio * y.distance] # Ratio test

    if len(good) < n_min:
        # print(f'\nFailed at the good ratio: {len(good)}')
        return None

    pa = a["pts"][[g.queryIdx for g in good]]
    pb = b["pts"][[g.trainIdx for g in good]]
    
    H, inl = cv.findHomography(pa, pb, cv.RANSAC, ransacReprojThreshold=thr, maxIters=5000, confidence=0.99)

    if H is None or inl.sum() < n_min:
        # print(f'\nFailed at the INLIERS count: {inl.sum()}')
        return None

    return H/H[2,2], pa[inl.ravel().astype(bool)], pb[inl.ravel().astype(bool)]

def get_intrinsics(path, h, w, parms=["f_full", "k1"]):
    with open(path) as fh:
        intr = json.load(fh)
    
    f_full = intr[parms[0]]
    k1 = intr[parms[1]]

    k = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
    return k, dist

def transform_and_getKP(img, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, K = None, DIST = None):

        # Create a SIFT operator
    sift = cv.SIFT_create(contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
        sigma=sigma, nOctaveLayers=nOctaveLayers, nfeatures=nfeatures)

    # Create CLAHE Operator
    clahe = cv.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    # Intrinsics
    h, w = img.shape[:2]
    if K is None:
        K = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
        DIST = np.array([0, 0, 0, 0, 0], dtype=np.float64)

    # Undistort (single channel is fine)
    img = cv.undistort(img, K, DIST)

    # Resize
    img_down = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    # High-pass filter
    blur = cv.GaussianBlur(img_down, (0, 0), sigmaX=30, borderType=cv.BORDER_REFLECT) # Tune sigma based on scale
    img_down = cv.addWeighted(img_down, 1.0, blur, -1.0, 128)

    # Add gain
    gain = 3.0
    img_down = cv.addWeighted(img_down, gain, blur, -gain, 128)

    # CLAHE
    img_down = clahe.apply(img_down)

    # create a mask
    valid = cv.undistort(np.full((h, w), 255, np.uint8), K, DIST)   # 0 where there is no data
    mask = cv.resize(valid, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    mask = cv.erode((mask > 250).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    
    # Detect KP
    kp, des = sift.detectAndCompute(img_down, mask)

    h, w = img_down.shape
    pts = np.float32([k.pt for k in kp]) - [w / 2, h / 2]      # centred coordinates
    sizes = np.float32([k.size for k in kp])
    angles = np.float32([k.angle for k in kp])
    responses = np.float32([k.response for k in kp])
    octaves = np.int32([k.octave for k in kp])
    classes = np.int32([k.class_id for k in kp])

    return pts, sizes, angles, responses, octaves, classes, des

def extract(path, out_dir, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, K = None, DIST = None, redo = False, imgs_tocheck = ['B']):
    ''' extract and save the image features using SIFT (kp, des). Centered Coordinates'''

    if not redo:
        if os.path.exists(out_dir / (Path(path).stem + ".npz")):
            _D = np.load(out_dir / (Path(path).stem + ".npz"))
            return _D["pts"], _D["des"]

    pts, sizes, angles, responses, octaves, classes, des = [], [], [], [], [], [], []
    for img_type in imgs_tocheck:
        
        if img_type ==  'B':
            img = cv.imread(path, cv.IMREAD_COLOR)
            img = img[:, :, 0].copy()

        if img_type ==  'G':
            img = cv.imread(path, cv.IMREAD_COLOR)
            img = img[:, :, 1].copy()

        if img_type ==  'R':
            img = cv.imread(path, cv.IMREAD_COLOR)
            img = img[:, :, 2].copy()

        if img_type ==  'GW':
            img = cv.imread(path, cv.IMREAD_COLOR)
            avg_b, avg_g, avg_r = np.mean(img[:,:,0]), np.mean(img[:,:,1]), np.mean(img[:,:,2])
            avg = (avg_b + avg_g + avg_r) / 3.0

            img[:,:,0] = np.clip(img[:,:,0] * (avg / avg_b), 0, 255)
            img[:,:,1] = np.clip(img[:,:,1] * (avg / avg_g), 0, 255)
            img[:,:,2] = np.clip(img[:,:,2] * (avg / avg_r), 0, 255)

            img = cv.cvtColor(img.astype(np.uint8), cv.COLOR_BGR2GRAY)

        if img_type == 'GRAY':
            img = cv.imread(path, cv.IMREAD_GRAYSCALE)

        res = transform_and_getKP(img, nfeatures=nfeatures, 
            contrastThreshold=contrastThreshold, 
            edgeThreshold=edgeThreshold, sigma=sigma, nOctaveLayers=nOctaveLayers, 
            clipLimit=clipLimit, tileGridSize=tileGridSize, scale=scale, K = K, DIST = DIST)

        # Append directly (res elements should be np.arrays)
        pts.append(res[0])
        sizes.append(res[1])
        angles.append(res[2])
        responses.append(res[3])
        octaves.append(res[4])
        classes.append(res[5])
        des.append(res[6])

    # Concatenate all results
    pts = np.vstack(pts)
    sizes = np.concatenate(sizes)
    angles = np.concatenate(angles)
    responses = np.concatenate(responses)
    octaves = np.concatenate(octaves)
    classes = np.concatenate(classes)
    des = np.vstack(des)

    np.savez_compressed(out_dir / (Path(path).stem + ".npz"), pts=pts, des=des, sizes=sizes, 
        angles=angles, responses=responses, octaves=octaves, classes=classes)

    return pts, des

def tail_nodes(edges, chain_gap, cascade=False):
    nb = {}
    for e in edges:
        i, j = int(e[0]), int(e[1])
        nb.setdefault(i, set()).add(j)
        nb.setdefault(j, set()).add(i)

    def is_tail(k, s):
        if not s:                                     # lost all its links: unconstrained
            return True
        d = [j - k for j in s]
        one_sided = all(x < 0 for x in d) or all(x > 0 for x in d)
        return one_sided and max(abs(x) for x in d) <= chain_gap

    removed = set()
    stack = [k for k, s in nb.items() if is_tail(k, s)]
    while stack:
        k = stack.pop()
        if k in removed:
            continue
        removed.add(k)
        if cascade:                                   # the frame above may now be a tail too
            for n in nb[k]:
                if n not in removed:
                    nb[n].discard(k)
                    if is_tail(n, nb[n]):
                        stack.append(n)
    return sorted(removed)

def prune_isolated_nodes(nodes, edges, comp_edges, OFFSETS_MAX, N_STEMS):

    all_nodes = sorted([e[0] for e in comp_edges] + [e[1] for e in comp_edges])
    deg = Counter(all_nodes)
    isolated_first_nodes = [n for n, d in deg.items() if d == 1]

    nodes_to_prune = []
    for node in isolated_first_nodes:

        if node not in nodes_to_prune:
            nodes_to_prune.append(node)

        counter = 1
        found = None
        while not found:
            if nodes.index(node) + counter >= len(nodes):
                if counter <= 5:
                    nodes_to_prune = nodes_to_prune[:-counter]
                found = True
                continue

            node_j = nodes[nodes.index(node)+counter]

            if deg[node_j] > 2:
                # if the node has multiple edges, check that it is not just along the branch (would still drift).
                o = np.where(np.array([abs(e[0]-e[1]) for e in comp_edges if (e[0] == node_j) or (e[1] == node_j)]) > OFFSETS_MAX)[0]
                if len(o) > 0:
                    if counter <= 5:
                        nodes_to_prune = nodes_to_prune[:-counter]
                    found = True
                    continue
            
            if node_j not in nodes_to_prune:
                nodes_to_prune.append(node_j)

            counter += 1  

    prune = set(int(n) for n in nodes_to_prune)
    print(f"Branch-Pruning {len(prune)} nodes: {sorted(prune)}")

    edges = [e for e in edges if int(e[0]) not in prune and int(e[1]) not in prune]
    comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)
    
    # --------------------------
    seen = []
    while True:

        tails = tail_nodes(comp_edges, OFFSETS_MAX, cascade=False)      # only the single end nodes
        prune = set(int(n) for n in set(tails) if n not in seen)
        if len(prune) == 0:
            break
        print(f"Leaf-Pruning {len(prune)} nodes: {sorted(prune)}")

        edges = [e for e in edges if int(e[0]) not in prune and int(e[1]) not in prune]
        comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)
        seen += tails

    return edges







