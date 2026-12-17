"""
The relative L2 error.
"""

import numpy as np


def relative_l2(estimate, reference) -> float:
    """
    Compute the relative L2 error of `estimate` against `reference`, over all paths, times and components.

    Args:
        estimate (np.ndarray): Estimated values.
        reference (np.ndarray): Reference values, of the same shape.

    Returns:
        float: The relative L2 error.
    """
    return float(np.sqrt(np.mean((estimate - reference) ** 2) / np.mean(reference ** 2)))

