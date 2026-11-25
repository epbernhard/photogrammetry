import pickle
import pdb
import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv


def dlt_cond(pi, pj, w, h):
    # Normalize
    Pi = np.column_stack([(pi[:,0]-w/2)/(w/2), (pi[:,1]-h/2)/(h/2), np.ones(len(pi))])
    Pj = np.column_stack([(pj[:,0]-w/2)/(w/2), (pj[:,1]-h/2)/(h/2), np.ones(len(pj))])
    A = np.zeros((2*len(pi), 9))
    for k, (a, b) in enumerate(zip(Pi, Pj)):
        X, Y, W = a
        x, y, wv = b
        A[2*k]   = np.array([-X, -Y, -W,   0,  0,  0,  x*X,  x*Y,  x*W])
        A[2*k+1] = np.array([  0,  0,  0, -X, -Y, -W,  y*X,  y*Y,  y*W])
    s = np.linalg.svd(A, compute_uv=False)
    # s[-1] ~ 0 by construction (the null vector is the homography).
    # The conditioning is s[0] / s[-2]; but we want the SMALLEST informative direction,
    # which is exactly s[-2]. Normalize it:
    return float(s[-2] / s[0])         # 0 for degenerate, ~1 for well-conditioned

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

    pdb.set_trace()
    img = cv.imread(IMG_PATH / D['stems'][0])




# # --- score all edges and split into strong / weak -----------------------
# SCORE_THR = 0.03   # tune once on your data

# def edge_score(pi, pj, w, h):
#     P = pi.copy()
#     P[:, 0] /= w; P[:, 1] /= h
#     P -= P.mean(axis=0)
#     lmin, lmax = np.linalg.eigvalsh(P.T @ P / len(P))
#     return float(lmin)

# scores = []
# for (i, j, pi, pj, H) in edges:
#     # use image size of image i; you can cache it per stem
#     h_i, w_i = img_size[stems[i]]
#     scores.append(edge_score(pi, pj, w_i, h_i))

# scores = np.array(scores)
# strong_mask = scores > SCORE_THR
# edges_strong = [e for e, m in zip(edges, strong_mask) if m]
# edges_weak   = [e for e, m in zip(edges, strong_mask) if not m]

# # --- ensure the strong subgraph spans every node ------------------------
# node_ids = np.unique([int(k) for e in edges for k in e[:2]])
# def connected(edge_list):
#     adj = {int(k): set() for k in node_ids}
#     for e in edge_list:
#         i, j = int(e[0]), int(e[1])
#         adj[i].add(j); adj[j].add(i)
#     seen, stack = set(), [int(node_ids[0])]
#     while stack:
#         n = stack.pop()
#         if n in seen: continue
#         seen.add(n); stack.extend(adj[n] - seen)
#     return seen == set(int(k) for k in node_ids)

# if not connected(edges_strong):
#     # re-add weak edges, best score first, until connected
#     for e in sorted(edges_weak, key=lambda e: -scores[edges.index(e)]):
#         edges_strong.append(e)
#         if connected(edges_strong):
#             break
#     # rebuild edges_weak from what remains in `edges` but not in edges_strong

# # --- solve global fit on strong edges -----------------------------------
# P, tree = init_poses(nodes, comp_edges_strong, thr=THR_PIX, root=root)

# # --- validate weak edges against the solution ---------------------------
# for (i, j, pi, pj, H) in edges_weak:
#     if i not in P or j not in P: continue
#     Pij = np.linalg.inv(P[j]) @ P[i]     # same convention as H
#     err = reprojection_error(Pij, H, pi, pj)   # your function
#     print(f"{stems[i]} - {stems[j]}: score={score}, err={err:.1f}px")
#     # optionally re-add if err < small