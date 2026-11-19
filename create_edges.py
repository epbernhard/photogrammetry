from pathlib import Path
import numpy as np
import os
import json
from tqdm import tqdm
import cv2 as cv
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import pickle

from func import extract, match_pair


import pdb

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
    if W * Hc > 35 * max(w1 * h1, w2 * h2):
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

    # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS"
    OUT_PATH = PROJECT_PATH / f"OUT"
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    OUT_DIR_FEATURES = (OUT_PATH / "features")
    OUT_DIR_FEATURES.mkdir(parents=True, exist_ok=True)
    OUT_DIR_EDGES = (OUT_PATH / "edges")
    OUT_DIR_EDGES.mkdir(parents=True, exist_ok=True)

    # INIT
    N_chains = None
    rng = np.random.default_rng(0)
    
    plot = True
    if plot:
        TEMP_PATH = OUT_PATH / "TEMP"
        TEMP_PATH.mkdir(parents=True, exist_ok=True)

    # Type of images accepted
    IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    
    # List img files
    img_files = [f for f in os.listdir(IMG_PATH) if f.lower().endswith(IMG_EXT)]
    stems = np.sort([Path(f).stem for f in img_files])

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
    
    # Params matching
    MIN_PTS = 50
    MIN_PTS_12 = 20
    SCALE = 0.2
    OFFSETS_MAX = 4
    OFF_JUMP_MAX = 5
    ISOL_NUMBER_MAX = 10
    THR_PIX = 3
    RATIO = 0.75
    MAX_PTS = 300
    nfeatures = 5000
    contrastThreshold = 0.05
    edgeThreshold = 3
    sigma = 2.3
    nOctaveLayers = 12
    clipLimit = 2
    tileGridSize = (8,8)

    # Extract and save the features using SIFT    
    [extract(IMG_PATH / img, OUT_DIR_FEATURES, 
        nfeatures=nfeatures, contrastThreshold=contrastThreshold, edgeThreshold=edgeThreshold, sigma=sigma, 
        nOctaveLayers=nOctaveLayers, clipLimit=clipLimit, tileGridSize=tileGridSize, scale = SCALE, 
        f_full = f_full, k1 = k1, redo = False) for img in tqdm(img_files, desc="Feature Extraction")]


    # MATCHING
    if os.path.exists(OUT_DIR_EDGES / "edges.pkl"):
        with open(OUT_DIR_EDGES / "edges.pkl", "rb") as fh:
            D = pickle.load(fh)
        edges = D['edges']
        info = D['info']
        failed = D['failed']
    else:
        edges, info, failed  = [], [], []

    iso_stems = []
    OFF_JUMP = None # counter, leave it to zero

    while N_chains is None or N_chains > 1:

        for i in tqdm(range(len(stems) - 1), desc="Matching"):
                
            if stems[i] in iso_stems:
                continue

            D = np.load(OUT_DIR_FEATURES / f"{stems[i]}.npz")
            A = {"pts":D["pts"], "des":D["des"]}
               
            for off in range(1, OFFSETS_MAX+1):
                j = i + off
                if j >= len(stems):
                    continue

                if stems[j] in iso_stems:
                    while stems[j] in iso_stems:
                        j += 1
                    j += OFF_JUMP
                    if j >= len(stems):
                        continue
                    # print(i, j, stems[i], stems[j])
                    # pdb.set_trace()
                
                if (i, j) in [_info[:2] for _info in info]: continue
                if (i, j) in failed: continue

                D = np.load(OUT_DIR_FEATURES / f"{stems[j]}.npz")
                B = {"pts":D["pts"], "des":D["des"]}

                if abs(np.diff([i,j])) == 1:
                    MIN_PTS = MIN_PTS_12
                else:
                    MIN_PTS = MIN_PTS

                res = match_pair(A, B, ratio = RATIO, n_min = MIN_PTS, thr = THR_PIX)

                if res is None:
                    # print(f"{stems[i]} -- {stems[j]}: FAILED")
                    failed.append((i, j))
                    continue

                H, pi, pj = res
                if len(pi) > MAX_PTS:
                    sel = rng.choice(len(pi), MAX_PTS, replace=False)
                    pi, pj = pi[sel], pj[sel]

                # if plot:
                #     plot_homog()

                edges.append((i, j, pi, pj, H))
                info.append((i, j, len(pi)))


        # Construct a Graph
        G = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), 
            shape=(len(stems), len(stems)))
        ncomp, labels = connected_components(G, directed=False)
        sizes = np.bincount(labels)
        print(f"{len(edges)} links, {(sizes > 1).sum()} connected groups (sizes {sizes[sizes > 1].tolist()}), " f"{(sizes == 1).sum()} isolated images")

        if OFF_JUMP is None:
            OFF_JUMP = 0
            isol_number = 0
        else:
            OFF_JUMP += 1

        if OFF_JUMP == OFF_JUMP_MAX:
            OFF_JUMP = 0
            isol_number +=1

            if np.unique(sizes)[isol_number] > ISOL_NUMBER_MAX:
                print("LAST CHANCE")
                pdb.set_trace()

            iso = np.where(sizes[labels] == np.unique(sizes)[isol_number])[0]
            iso_stems += [str(stems[i]) for i in iso]

        # Get a list of isolated images to skip them
        if len(iso_stems) == 0:
            iso = np.where(sizes[labels] == 1)[0]
            iso_stems = [str(stems[i]) for i in iso]

        N_chains = sizes[sizes > np.unique(sizes)[isol_number]].shape[0]

        
    pdb.set_trace()



        # edges = sorted(edges, key=lambda e: (e[0], e[1]))
        # info = sorted(info, key=lambda e: (e[0], e[1]))
        # failed = sorted(failed, key=lambda e: (e[0], e[1]))
        # # save for the second pass (overlap_map.py / re-matching)
        # with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: pickle.dump({"stems": stems, "edges": edges, "info": info, "failed": failed}, fh)




        #             if res is None:
        #                 if (OFFSETS == OFFSETS_MAX or OFFSETS == len(stems_j)) and off != OFFSETS:
        #                     continue
                        
        #                 if (OFFSETS == OFFSETS_MAX or OFFSETS == len(stems_j)) and success == 0:
        #                     continue
        #                 break

        #             H, pi, pj = res
        #             if len(pi) > MAX_PTS:
        #                 sel = rng.choice(len(pi), MAX_PTS, replace=False)
        #                 pi, pj = pi[sel], pj[sel]

        #             if plot:
        #                 plot_homog()

        #             edges.append((int(i_real), int(j_real), pi, pj, H))
        #             info.append((int(i_real), int(j_real), len(pi)))
                    
        #             success +=1
        #             if success >= OFFSETS:
        #                 break

        #     # Construct a Graph
        #     G = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(len(stems), len(stems)))
        #     ncomp, labels = connected_components(G, directed=False)

        #     if ncomp == 0:
        #         raise ValueError(f"Could not build a continuous chain.")

        #     sizes = np.bincount(labels)
        #     print(f"{len(edges)} links, {(sizes > 1).sum()} connected groups (sizes {sizes[sizes > 1].tolist()}), " f"{(sizes == 1).sum()} isolated images")

        #     idx = [int(_idx) for _idx in np.where(sizes >= 2)[0] if _idx not in c_treated][0]

        #     if N_chains is None:
        #         N_chains = ncomp - (sizes == 1).sum()
        #         N_chains_new = N_chains - 1
        #     else:
        #         N_chains_new = ncomp - (sizes == 1).sum()

        #         if N_chains_new >= N_chains:

        #             c_treated.append(idx)
        #             if np.where(sizes >= 2)[0].tolist() == c_treated:
        #                 N_chains = -99
        #             else:
        #                 idx = [int(_idx) for _idx in np.where(sizes >= 2)[0] if _idx not in c_treated][0]
        #         else:
        #             N_chains = N_chains_new

        #     # Check if the graph is continuous
        #     if N_chains > 1:
        #         start = max(0, int(np.where(labels == idx)[0][-1]) - LOOKBACK)
        #         stems_i = stems[start:start + LOOKBACK+2].tolist()
        #         stems_j = stems[start:start + LOOKBACK + OFFSETS_MAX+2].tolist()
        #         OFFSETS = OFFSETS_MAX

        # edges = sorted(edges, key=lambda e: (e[0], e[1]))
        # info = sorted(info, key=lambda e: (e[0], e[1]))
        # failed = sorted(failed, key=lambda e: (e[0], e[1]))
        # # save for the second pass (overlap_map.py / re-matching)
        # with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh:
        #     pickle.dump({"stems": stems, "edges": edges, "info": info, "failed": failed}, fh)



    pdb.set_trace()

print("DONE")
pdb.set_trace()



