
def footprints(P, w, h):
    c = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]]).T
    return {k: (P[k] @ c)[:2].T.astype(np.float32) for k in P}


import cv2
import numpy as np
from pathlib import Path
import pdb

# PATH
PROJECT_PATH = PROJECT_PATH = Path(__file__).resolve().parent
IN_PATH = PROJECT_PATH / "IN"

# 1. Read images (ensure both images have the same dimensions, or at least the same ROI)
# It is recommended to convert to grayscale for processing, as ECC is sensitive to color
img1 = cv2.imread(IN_PATH / "IMGS_TEST/PA130913.JPG", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(IN_PATH / "IMGS_TEST/PA161851.JPG", cv2.IMREAD_GRAYSCALE)



# 2. Define motion model and initial matrix
# MOTION_TRANSLATION (translation), MOTION_EUCLIDEAN (rigid: translation+rotation), MOTION_AFFINE (affine), MOTION_HOMOGRAPHY (homography)
warp_mode = cv2.MOTION_TRANSLATION
# If not homography, use 2x3 matrix; if homography, use 3x3 matrix
if warp_mode == cv2.MOTION_HOMOGRAPHY:
    warp_matrix = np.eye(3, 3, dtype=np.float32)
else:
    warp_matrix = np.eye(2, 3, dtype=np.float32)

# 3. Set termination criteria (maximum iterations and convergence threshold)
# Increasing the number of iterations appropriately can improve the success rate, but will increase time
criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000, 1e-10)

# 4. Execute ECC alignment
# Note: The cc returned by findTransformECC is the correlation coefficient, closer to 1 is better
try:
    cc, warp_matrix = cv2.findTransformECC(
        img1,               # templateImage (reference image)
        img2,               # inputImage (image to be aligned)
        warp_matrix,        # Initial transformation matrix (usually identity matrix)
        warp_mode,          # Motion model
        criteria,           # Termination criteria
        None,               # inputMask (if some regions need to be ignored, a mask can be passed)
        5                   # gaussFiltSize (Gaussian filter size, default is 5)
    )
    print(f"ECC correlation coefficient: {cc}")
    print(f"Transformation matrix:\n{warp_matrix}")
except cv2.error as e:
    print(f"ECC alignment failed (may not have converged): {e}")
    # This may be due to excessive initial displacement, try using phase correlation (cv2.phaseCorrelate) to get an initial offset and then pass it to warp_matrix

# 5. Apply transformation and align the image
# Important: To obtain an image aligned with img1, WARP_INVERSE_MAP must be used
if warp_mode == cv2.MOTION_HOMOGRAPHY:
    img2_aligned = cv2.warpPerspective(
        img2, warp_matrix, (img1.shape[1], img1.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    )
else:
    img2_aligned = cv2.warpAffine(
        img2, warp_matrix, (img1.shape[1], img1.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    )

# Display or save
cv2.imshow("Aligned Image 2", img2_aligned)
cv2.waitKey(0)