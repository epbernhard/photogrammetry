import os
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from collections import deque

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