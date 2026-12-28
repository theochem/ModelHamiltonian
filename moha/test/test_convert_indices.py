"""Tests for moha.utils.convert_indices."""

import numpy as np
import pytest

from moha.utils import convert_indices


def test_convert_indices_valid():
    """Verify 4D-to-2D and 2D-to-4D index conversions."""
    assert convert_indices(4, 0, 0, 0, 0) == [0, 0]
    assert convert_indices(4, 1, 2, 3, 0) == [6, 12]
    assert convert_indices(4, 6, 12) == [1, 2, 3, 0]


@pytest.mark.parametrize(
    "args",
    [
        (-1, 2, 0, 0),
        (0, -1, 0, 0),
        (0, 0, -1, 0),
        (0, 0, 0, -1),
        (np.int64(-1), 0, 0, 0),
        (np.int32(-2), 0, 0, 0),
    ],
)
def test_convert_indices_4d_rejects_negative(args):
    """Reject negative indices in the 4-argument branch."""
    with pytest.raises(ValueError, match="non-negative"):
        convert_indices(4, *args)


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0),
        (0, -1),
        (-5, -2),
        (np.int32(-1), 0),
    ],
)
def test_convert_indices_2d_rejects_negative(args):
    """Reject negative indices in the 2-argument branch."""
    with pytest.raises(ValueError, match="non-negative"):
        convert_indices(4, *args)


def test_convert_indices_upper_bound_unchanged():
    """Preserve upper-bound checks on both branches."""
    with pytest.raises(TypeError, match="greater than size"):
        convert_indices(4, 4, 0, 0, 0)
    with pytest.raises(TypeError, match="greater than size"):
        convert_indices(4, 16, 0)
