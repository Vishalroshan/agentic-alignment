import cv2
import numpy as np

from skimage.morphology import skeletonize
from scipy.ndimage import binary_fill_holes, distance_transform_edt


def estimate_tool_tip(tool_mask, fov_mask):
    """
    tool_mask: HxW binary instrument mask
    fov_mask: HxW binary valid endoscopic field mask

    Returns:
        (x, y) or None
    """

    mask = tool_mask.astype(np.uint8)

    # Keep largest connected component
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    if n <= 1:
        return None

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = labels == largest

    # Extract instrument centerline
    skeleton = skeletonize(mask).astype(np.uint8)

    # Count neighboring skeleton pixels
    kernel = np.ones((3, 3), dtype=np.int16)

    neighbors = cv2.filter2D(
        skeleton.astype(np.int16),
        -1,
        kernel,
        borderType=cv2.BORDER_CONSTANT
    ) - skeleton

    # A simple endpoint has exactly one neighbor
    endpoints = np.argwhere(
        (skeleton > 0) & (neighbors == 1)
    )

    if len(endpoints) < 2:
        return None

    # Distance from FOV boundary
    fov_distance = distance_transform_edt(
        fov_mask.astype(bool)
    )

    distances = fov_distance[
        endpoints[:, 0],
        endpoints[:, 1]
    ]

    # Every endpoint where the instrument crosses the scope rim sits at
    # distance ~0. A slender shaft crosses at one point, but a wide blade
    # crosses along an arc and so produces several such endpoints, and
    # picking one as the entry leaves another as the farthest point from it
    # -- which is how the tip used to flip to the opposite rim. Only the
    # working tip is deep inside the field, so take the deepest endpoint.
    tip = endpoints[np.argmax(distances)]

    # Convert row/column to x/y
    return int(tip[1]), int(tip[0])


def compute_fov_mask(frame, thresh=18):
    """
    Binary mask of the circular endoscopic field of view.

    The scope image sits on a black letterbox, so the valid field is the
    largest bright connected component. Specular highlights and dark tissue
    can punch holes in it, which are filled so the distance transform in
    `estimate_tool_tip` measures distance to the true field boundary rather
    than to an interior hole.

    frame: HxWx3 BGR image
    thresh: grayscale level separating the black surround from the field

    Returns:
        HxW bool array
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    filled = binary_fill_holes(gray > thresh)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        filled.astype(np.uint8), connectivity=8
    )

    if n <= 1:
        return np.ones(gray.shape, dtype=bool)

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    return labels == largest
