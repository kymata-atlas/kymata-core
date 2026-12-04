from logging import getLogger
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from kymata.entities.contours import PredictedContourSet
from kymata.io.file import PathType


_logger = getLogger(__file__)


def load_stimulisig_mat(location: PathType) -> PredictedContourSet:
    """
    Loads a (legacy) <stimulisig>.mat file as a ContourSet.
    """
    location = Path(location)

    mat = loadmat(str(location))["stimulisig"]
    trans_dict = dict()
    shapes = set()
    for key in mat.dtype.names:
        if key == "name":
            continue
        trans_dict[key] = np.array(mat[key][0, 0], dtype=np.float16)
        shapes.add(trans_dict[key].shape)
        trans_dict[key] = trans_dict[key].reshape((1, -1))  # Unwrap if it's a split Matlab stimulisig

    if len(shapes) > 1:
        _logger.warning(f"Not all stimulisigs had the same shape. Examples include: {sorted(shapes)}")

    return PredictedContourSet(contour_dict=trans_dict)
