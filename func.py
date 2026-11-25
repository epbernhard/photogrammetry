import os
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import binary_dilation, label
from collections import deque
from tqdm import tqdm

def match_cand(candidates, PATH, stems, done = [], MIN_PTS = 20, 
    THR_PIX = 3, RATIO = 0.75, MAX_PTS = 300, TQDM_LAB = 'Matching'):
    
    edges, info, failed  = [], [], []
    rng = np.random.default_rng(0)
    for cand in tqdm(candidates, desc=TQDM_LAB):

        i = cand[0]
        j = cand[1]

        if (min(i, j), max(i, j)) in done: continue

        _D = np.load(PATH / f"{stems[i]}.npz")
        _A = {"pts":_D["pts"], "des":_D["des"]}
        _D = np.load(PATH / f"{stems[j]}.npz")
        _B = {"pts":_D["pts"], "des":_D["des"]}

        res = match_pair(_A, _B, ratio = RATIO, n_min = MIN_PTS, thr = THR_PIX)

        if res is None:
            failed.append((i, j))
            continue

        H, pi, pj = res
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

def fraction_candidates(branches, tol=0.10, reverse=True):
    candidates = []
    for k in range(len(branches) - 1):
        A, B = branches[k], branches[k + 1]
        if len(A) == 0 or len(B) == 0:
            continue
        tA, tB = branch_fraction(A), branch_fraction(B)
        for i, t in zip(A, tA):
            target = 1 - t if reverse else t
            for j in np.array(B)[np.abs(tB - target) <= tol]:
                candidates.append((i, int(j)))
    return candidates

def branch_fraction(frames):
    """Fraction (0..1) of each frame along its branch, by frame index (time), so gaps don't distort it."""
    f = np.array(frames, float)
    return (f - f[0]) / max(f[-1] - f[0], 1)

def detect_jumps(x, y, w=8, thresh=0.5, merge=10):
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

def footprints(P, w, h):
    c = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]]).T
    return {k: (P[k] @ c)[:2].T.astype(np.float32) for k in P}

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

def match_pair(a, b, ratio=0.75, n_min=50, thr = 3):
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

def extract(path, out_dir, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, f_full = 1., k1 = 0., redo = False):
    ''' extract and save the image features using SIFT (kp, des). Centered Coordinates'''

    if not redo:
        if os.path.exists(out_dir / (Path(path).stem + ".npz")):
            return None

    # Create a SIFT operator
    sift = cv.SIFT_create(contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
        sigma=sigma, nOctaveLayers=nOctaveLayers, nfeatures=nfeatures)

    # Create CLAHE Operator
    clahe = cv.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    # Open image
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    h, w = img.shape

    # Intrinsics
    K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    # Undistort and resize
    img = cv.undistort(img, K, dist)
    img_down = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    # CLAHE
    img_down = clahe.apply(img_down)

    # create a mask
    valid = cv.undistort(np.full((h, w), 255, np.uint8), K, dist)   # 0 where there is no data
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

    np.savez_compressed(out_dir / (Path(path).stem + ".npz"), pts=pts, des=des, sizes=sizes, 
        angles=angles, responses=responses, octaves=octaves, classes=classes)