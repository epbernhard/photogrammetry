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

# module-level state so callbacks can mutate it
_state = {
    "pts_a": [], "pts_b": [], "pending": None,   # pending = (which, x, y)
    "cols": 0, "h": 0,
}

def _on_mouse(event, x, y, flags, param):
    if event != cv.EVENT_LBUTTONDOWN:
        return
    st = _state
    if x < st["cols"]:
        st["pending"] = ("a", x, y)          # clicked on image A
    else:
        # clicked on image B: only valid if we have an A point waiting
        if st["pending"] is None or st["pending"][0] != "a":
            return
        _, xa, ya = st["pending"]
        st["pts_a"].append((xa, ya))
        st["pts_b"].append((x - st["cols"], y))
        st["pending"] = None

def pick_correspondences(img_a, img_b, title="click: A then B | u=undo | r=reset | q=done"):
    """
    img_a, img_b : uint8 grayscale (or BGR) images, same height preferred.
    Returns (pts_a, pts_b) as float32 arrays of shape (n,2) in *pixel* coords.
    """
    st = _state
    st.update({"pts_a": [], "pts_b": [], "pending": None})

    # resize both to the same height so clicks line up nicely
    h = max(img_a.shape[0], img_b.shape[0])
    def fit(im):
        s = h / im.shape[0]
        return cv.resize(im, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    a, b = fit(img_a), fit(img_b)

    st["cols"] = a.shape[1]
    st["h"] = h

    cv.namedWindow(title, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(title, _on_mouse)

    while True:
        # draw overlay
        canvas = np.hstack([a, b])
        if canvas.ndim == 2:
            canvas = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)

        for k, (pa, pb) in enumerate(zip(st["pts_a"], st["pts_b"])):
            c = (0, 255, 0)
            cv.circle(canvas, (pa[0], pa[1]), 4, c, -1)
            cv.circle(canvas, (pb[0] + st["cols"], pb[1]), 4, c, -1)
            cv.putText(canvas, str(k), (pa[0] + 5, pa[1] - 5),
                       cv.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
            cv.putText(canvas, str(k), (pb[0] + st["cols"] + 5, pb[1] - 5),
                       cv.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)

        if st["pending"] is not None:
            _, xa, ya = st["pending"]
            cv.drawMarker(canvas, (xa, ya), (0, 0, 255),
                          cv.MARKER_CROSS, 12, 1)

        cv.putText(canvas, f"pairs: {len(st['pts_a'])}  |  {title}",
                   (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv.imshow(title, canvas)

        key = cv.waitKey(20) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("u") and st["pts_a"]:
            st["pts_a"].pop(); st["pts_b"].pop()
        elif key == ord("r"):
            st.update({"pts_a": [], "pts_b": [], "pending": None})

    cv.destroyWindow(title)

    # undo the fit() scaling so points are in the original image frames
    sa = img_a.shape[0] / h
    sb = img_b.shape[0] / h
    pa = np.array(st["pts_a"], np.float32) * sa
    pb = np.array(st["pts_b"], np.float32) * sb
    return pa, pb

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


    # ma, mb = pick_correspondences(img_a, img_b)
    # if len(ma) > 0:
    #     # IMPORTANT: your descriptors' pts are centred, so shift
    #     ha, wa = img_a.shape[:2]
    #     hb, wb = img_b.shape[:2]
    #     pa = ma - [wa / 2, ha / 2]
    #     pb = mb - [wb / 2, hb / 2]
    #     thr = 100
    #     n_min = 1
    #     # pa = np.vstack([pa, ma]).astype(np.float32)
    #     # pb = np.vstack([pb, mb]).astype(np.float32)
    #     print(f"[manual] {len(ma)} extra pairs injected "
    #           f"({len(pa)} total)")
    
    H, inl = cv.findHomography(pa, pb, cv.RANSAC, ransacReprojThreshold=thr, maxIters=5000, confidence=0.99)

    if H is None or inl.sum() < n_min:
        # print(f'\nFailed at the INLIERS count: {inl.sum()}')
        return None

    return H/H[2,2], pa[inl.ravel().astype(bool)], pb[inl.ravel().astype(bool)]

def transform_and_getKP(img, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, f_full = 1., k1 = 0.):

        # Create a SIFT operator
    sift = cv.SIFT_create(contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
        sigma=sigma, nOctaveLayers=nOctaveLayers, nfeatures=nfeatures)

    # Create CLAHE Operator
    clahe = cv.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    # Intrinsics
    h, w = img.shape[:2]
    K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    # Undistort (single channel is fine)
    img = cv.undistort(img, K, dist)

    # Resize
    img_down = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    # 3. High-Pass Filter (Suppress moving seagrass, enhance rocks)
    blur = cv.GaussianBlur(img_down, (0, 0), sigmaX=15, borderType=cv.BORDER_REFLECT) # Tune sigma based on scale
    img_down = cv.addWeighted(img_down, 1.5, blur, -0.5, 0)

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

    return pts, sizes, angles, responses, octaves, classes, des

def extract(path, out_dir, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, f_full = 1., k1 = 0., redo = False, imgs_tocheck = ['B']):
    ''' extract and save the image features using SIFT (kp, des). Centered Coordinates'''

    if not redo:
        if os.path.exists(out_dir / (Path(path).stem + ".npz")):
            return None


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
            clipLimit=clipLimit, tileGridSize=tileGridSize, scale=scale, f_full = f_full, k1 = k1)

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

def extract_bypair(path_A, path_B, out_dir, nfeatures=3000, contrastThreshold=0.05, edgeThreshold=3, sigma=2.3, nOctaveLayers=12, 
    clipLimit=2.0, tileGridSize=(8,8), scale=0.1, f_full = 1., k1 = 0., redo = False):
    ''' extract and save the image features using SIFT (kp, des). Centered Coordinates'''

    if not redo:
        if os.path.exists(out_dir / (Path(path_A).stem + ".npz")) and os.path.exists(out_dir / (Path(path_B).stem + ".npz")):
            return None

    # Create a SIFT operator
    sift = cv.SIFT_create(contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, 
        sigma=sigma, nOctaveLayers=nOctaveLayers, nfeatures=nfeatures)

    # Create CLAHE Operator
    clahe = cv.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)

    # Open image A
    img_A = cv.imread(path_A, cv.IMREAD_GRAYSCALE)
    h, w = img_A.shape

    # Intrinsics
    K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)

    # Undistort
    img_A = cv.undistort(img_A, K, dist)

    # Open image B
    img_B = cv.imread(path_B, cv.IMREAD_GRAYSCALE)
    # Undistort
    img_B = cv.undistort(img_B, K, dist)

    # Histo matching B to A
    img_A = exposure.match_histograms(img_A, img_B)
    img_A = img_A.astype('uint8')

    # Resize A
    img_down_A = cv.resize(img_A, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    # CLAHE
    img_down_A = clahe.apply(img_down_A)

    # Resize B
    img_down_B = cv.resize(img_B, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    # CLAHE
    img_down_B = clahe.apply(img_down_B)

    # create a mask
    valid = cv.undistort(np.full((h, w), 255, np.uint8), K, dist)   # 0 where there is no data
    mask = cv.resize(valid, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    mask = cv.erode((mask > 250).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    
    # Detect KP
    kp, des = sift.detectAndCompute(img_down_A, mask)

    h, w = img_down_A.shape
    pts = np.float32([k.pt for k in kp]) - [w / 2, h / 2]      # centred coordinates
    sizes = np.float32([k.size for k in kp])
    angles = np.float32([k.angle for k in kp])
    responses = np.float32([k.response for k in kp])
    octaves = np.int32([k.octave for k in kp])
    classes = np.int32([k.class_id for k in kp])

    np.savez_compressed(out_dir / (Path(path_A).stem + ".npz"), pts=pts, des=des, sizes=sizes, 
        angles=angles, responses=responses, octaves=octaves, classes=classes)

    pts_A = pts
    des_A = des

    # Detect KP
    kp, des = sift.detectAndCompute(img_down_B, mask)

    h, w = img_down_B.shape
    pts = np.float32([k.pt for k in kp]) - [w / 2, h / 2]      # centred coordinates
    sizes = np.float32([k.size for k in kp])
    angles = np.float32([k.angle for k in kp])
    responses = np.float32([k.response for k in kp])
    octaves = np.int32([k.octave for k in kp])
    classes = np.int32([k.class_id for k in kp])

    np.savez_compressed(out_dir / (Path(path_B).stem + ".npz"), pts=pts, des=des, sizes=sizes, 
        angles=angles, responses=responses, octaves=octaves, classes=classes)

    pts_B = pts
    des_B = des

    return pts_A, des_A, pts_B, des_B
