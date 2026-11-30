import pickle
import pdb
import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv
from pathlib import Path
from collections import Counter

from func import init_poses, get_graph, choose_root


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
    sc = ax.scatter(*XY.T, c=[depth[k] for k in keys], cmap='viridis', s=10, zorder=3)
    plt.colorbar(sc, label='steps from root')

    # label 
    # step = 1
    # labelled = sorted((k for k in keys if depth[k] % step == 0), key=depth.get)
    # for k in labelled:
    #     ax.annotate(str(k), pos[k], xytext=(4, 4), textcoords='offset points',
    #                 fontsize=6, zorder=4,
    #                 bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.7, lw=0))

    # orientation of each image (its x axis in the root frame)
    ax.quiver(XY[:, 0], XY[:, 1],
              [np.cos(ang[k]) for k in keys], [np.sin(ang[k]) for k in keys],
              angles='xy', scale_units='xy', scale=1/arrow, width=0.002, color='tab:blue', zorder=2)

    ax.plot(*pos[tree[0][0]], 's', mfc='none', mec='r', ms=12)   # root
    plt.savefig(TEMP_PATH / "init_pos_pruned.jpg", dpi = 300)
    plt.close('all')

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

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    plot = True
    plt.ion()

     # PATH
    PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
    IN_PATH = PROJECT_PATH / "IN"
    IMG_PATH = IN_PATH / "IMGS_S3"
    OUT_PATH = PROJECT_PATH / f"OUT_S3"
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
    
    N_STEMS = len(stems)
    THR_PIX = 3
    OFFSETS_MAX = 4

    comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)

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
    

    if plot:
        comp, sizes, comp_id, nodes, comp_edges = get_graph(edges, N_STEMS)
        root = choose_root(nodes, comp_edges)
        P0, tree = init_poses(nodes, comp_edges, thr=THR_PIX, root=root)
        T = np.linalg.inv(P0[nodes[0]])
        P0 = {k: T @ P0[k] for k in P0}
        plot_init(P0, tree, comp_edges, arrow=150)


    edges = sorted(edges, key=lambda e: (e[0], e[1]))
    # save for the second pass (overlap_map.py / re-matching)
    with open(OUT_DIR_EDGES / "edges.pkl", "wb") as fh: 
        pickle.dump({"stems": stems, "edges": edges, "info": D["info"], "failed": D["failed"], 
            "ignored": D["ignored"], "valid_group_min":D["valid_group_min"]}, fh)


  