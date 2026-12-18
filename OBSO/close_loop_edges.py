import pdb
from pathlib import Path
import pickle
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np
import matplotlib.pyplot as plt
import colorsys
import cv2 as cv
import json
from tqdm import tqdm
from itertools import product

from func import match_cand, choose_root, init_poses, detect_jumps, fraction_candidates, get_angle, get_graph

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
    if W * Hc > 80 * max(w1 * h1, w2 * h2):
        print(f"Canvas {W}x{Hc} is implausibly large, the transform is probably degenerate for {W * Hc/max(w1 * h1, w2 * h2)}.")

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
                font_scale=0.7, color=(0, 255, 0), thickness=1, line_gap=28,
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

def plot_homog():
    '''Plot the linked images and homography'''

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

    img_i = cv.imread(IMG_PATH / (stems[i] + ".JPG"), cv.IMREAD_GRAYSCALE)
    h, w = img_i.shape[:2]
    K = np.array([[f_full, 0, w / 2], [0, f_full, h / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], dtype=np.float64)
    img_i = cv.undistort(img_i, K, dist)
    img_down_i = cv.resize(img_i, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)
    img_ii = cv.imread(IMG_PATH / (stems[j]+ ".JPG"), cv.IMREAD_GRAYSCALE)
    img_ii = cv.undistort(img_ii, K, dist)
    img_down_ii = cv.resize(img_ii, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_AREA)    
    h1, w1 = img_down_i.shape[:2]
    h2, w2 = img_down_ii.shape[:2]
    kp_a = [cv.KeyPoint(float(x + w1 / 2), float(y + h1 / 2), 8) for x, y in pi]
    kp_b = [cv.KeyPoint(float(x + w2 / 2), float(y + h2 / 2), 8) for x, y in pj]
    full = [cv.DMatch(i, i, 0.0) for i in range(len(kp_a))]
    _img = cv.drawMatches(img_down_i,kp_a,img_down_ii,kp_b,full,None,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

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

    C1 = np.array([[1, 0, -w1 / 2], [0, 1, -h1 / 2], [0, 0, 1]])   # pixel -> centred, image i
    C2 = np.array([[1, 0, -w2 / 2], [0, 1, -h2 / 2], [0, 0, 1]])   # pixel -> centred, image ii
    H_pix = np.linalg.inv(C2) @ H @ C1
    H_pix /= H_pix[2, 2]
    _img = build_mosaic(img_down_i, img_down_ii, H_pix, blend="average")

    TEMP_PATH_HOMOG = TEMP_PATH / "homog"
    TEMP_PATH_HOMOG.mkdir(parents=True, exist_ok=True)

    cv.imwrite(str((TEMP_PATH_HOMOG / f"{stems[i]}_{stems[j]}_mosaic").with_suffix(".jpg")), _img)

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    plot = True
    plt.ion()

    # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS_S2"
    OUT_PATH = PROJECT_PATH / f"OUT_S2"
    OUT_DIR_FEATURES = (OUT_PATH / "features")
    OUT_DIR_EDGES = (OUT_PATH / "edges")

    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    MIN_PTS = 50
    THR_PIX = 10
    RATIO = 0.75
    MAX_PTS = 100
    TOL = 0.1
    N_LEFT = 10
    OFF_JUMP_MAX = 5
    SCALE = 0.3

    # Get the edges
    with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
        D = pickle.load(fh)
    edges = D['edges']
    info = D['info']
    failed = D['failed']
    stems = D['stems']

    N_STEMS = len(stems)

    done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
    done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}


    pdb.set_trace()


    N_EDGES = -99.
    while len(edges) != N_EDGES:

        N_EDGES = len(edges)
        comp, sizes, _, _, _ = get_graph(edges, N_STEMS)

        # import pdb
        # pdb.set_trace()

        # CLOSE LOOP BY ANGLE
        # Get rid of shortest comp
        valid_comp_idx = np.where(sizes > 10)[0]
        valid_comp = [int(_comp) for _comp in comp if _comp in valid_comp_idx]

        # turns, found separately inside each component (each has its own angle gauge)
        x_turn = []
        start = int(np.where(comp == valid_comp[0])[0][0])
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

        _edges, _info, _failed = match_cand(candidates, OUT_DIR_FEATURES, stems, done = done, 
            MIN_PTS = MIN_PTS, THR_PIX = THR_PIX, RATIO = RATIO, MAX_PTS = MAX_PTS, TQDM_LAB = 'Matching (angle)')

        if plot:
            for i, j, pi, pj, H in tqdm(_edges, desc='Plotting Homog. cand'):
                plot_homog()

        edges = sorted(edges + _edges, key=lambda e: (e[0], e[1]))
        info = sorted(info + _info, key=lambda e: (e[0], e[1]))
        failed = sorted(failed + _failed, key=lambda e: (e[0], e[1]))
        done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
        done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

        # CLOSE CHAINS BY COMPONENTS
        comp, sizes, _, _, _ = get_graph(edges, N_STEMS)

        # Get rid of shortest comp
        valid_comp_idx = np.where(sizes > 10)[0]
        valid_comp = [int(_comp) for _comp in comp if _comp in valid_comp_idx]

        main_comp = int(np.bincount(valid_comp).argmax())
        second_comp = [int(idx) for idx in np.where(np.bincount(valid_comp) != 0)[0] if idx!=main_comp]
        is_main = comp == main_comp

        idx_main = np.where(is_main)[0]

        pairs = []
        _done = []
        for i in range(len(comp)):
            if is_main[i] or comp[i] not in second_comp: 
                continue
            if comp[i] in _done:
                continue
            
            n_left = 1
            n_id = 1
            while n_left != N_LEFT:
                if comp[i-n_id] == main_comp:
                    n_left += 1
                n_id += 1

            A = np.arange(i-n_id, i-n_id+N_LEFT).tolist()
            B = np.where(comp == comp[i])[0].tolist()

            pairs += list(product(A, B))
            _done += [int(comp[i])]

        candidates = [pp for pp in pairs if pp not in done]
        _edges, _info, _failed = match_cand(candidates, OUT_DIR_FEATURES, stems, done = done, 
            MIN_PTS = MIN_PTS, THR_PIX = THR_PIX, RATIO = RATIO, MAX_PTS = MAX_PTS, TQDM_LAB = 'Matching (comp. jump)')

        if plot:
            for i, j, pi, pj, H in tqdm(_edges, desc='Plotting Homog. cand'):
                plot_homog()

        edges = sorted(edges + _edges, key=lambda e: (e[0], e[1]))
        info = sorted(info + _info, key=lambda e: (e[0], e[1]))
        failed = sorted(failed + _failed, key=lambda e: (e[0], e[1]))
        done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
        done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

        # CLOSE LOOP KNN        
        # get the component of the graph and the main component
        comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)

        # Get the tree and the position X, Y in this tree
        root = choose_root(nodes, comp_edges)
        P, tree = init_poses(nodes, comp_edges, thr = 100, root = root)   # the largest component, as in your else branch
        keys = np.array(sorted(P))
        XY = np.array([P[k][:2, 2] for k in keys])
        tree = cKDTree(XY)

        # get images with only edges along the branch (weak)
        strong = {int(x) for e in edges if abs(e[0] - e[1]) > OFF_JUMP_MAX for x in (e[0], e[1])}
        in_graph = {int(x) for e in edges for x in (e[0], e[1])}
        weak_imgs = sorted(k for k in (in_graph - strong) if k in P and stems[k])

        # build a KNN neighbour candidate of weak images
        candidates = []
        for i in weak_imgs:
            _, idx = tree.query(P[i][:2, 2], k=min(60, len(keys)))

            j = [k for k in map(int, keys[idx]) if k != i and (min(i, k), max(i, k)) not in done][:10]
            
            if len(j) == 0:
                continue

            candidates += list(product([int(i)], j))
        candidates = sorted({(min(a, b), max(a, b)) for a, b in candidates})

        if plot:
            plt.plot(XY[:, 0], XY[:, 1], '.')
            for i, j in candidates:
                xi, yi = P[i][:2, 2]
                xj, yj = P[j][:2, 2]
                plt.plot([xi, xj], [yi, yj], 'g-', lw=0.5)
                plt.plot(xi, yi, 'rx')

            plt.savefig(TEMP_PATH / 'KNN_neigh.jpg', dpi = 300)
            plt.close('all')


        _edges, _info, _failed = match_cand(candidates, OUT_DIR_FEATURES, stems, done = done, 
            MIN_PTS = MIN_PTS, THR_PIX = THR_PIX, RATIO = RATIO, MAX_PTS = MAX_PTS, TQDM_LAB = 'Matching (KNN tree)')

        if plot:
            for i, j, pi, pj, H in tqdm(_edges, desc='Plotting Homog. cand'):
                plot_homog()

        edges = sorted(edges + _edges, key=lambda e: (e[0], e[1]))
        info = sorted(info + _info, key=lambda e: (e[0], e[1]))
        failed = sorted(failed + _failed, key=lambda e: (e[0], e[1]))
        done = {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in info}
        done |= {(min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in failed}

    comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)
    N_chains = len(sizes[sizes > 10])
    print(f"\n------\nN_chains: {N_chains}, Size group ignore: {10}, N_links: {len(edges)}")

    if plot:
        root = choose_root(nodes, comp_edges)
        P0, tree = init_poses(nodes, comp_edges, thr = 100, root = root)
        plot_init(P0, tree, comp_edges, arrow=150)

    with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: 
        pickle.dump({"stems": stems, "edges": edges, "info": info, 
            "failed": failed}, fh)



    

  

        