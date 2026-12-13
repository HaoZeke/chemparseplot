"""The derivative along a projected path must reproduce measured work."""

import numpy as np
import pytest

from chemparseplot.parse.representation import from_path_forces


def test_work_along_two_nonuniform_bands():
    length = np.array([0.0, 0.1, 0.45, 0.9, 1.0, 1.4])
    step = np.repeat([2, 3], len(length))
    s = np.tile(length, 2)
    dx = np.where(step == 2, 0.3, -1.5)
    dy = np.where(step == 2, 0.4, 2.0)
    x = s * dx + step
    y = s * dy - step
    path = from_path_forces(
        x, y, 2 * s**2, -4 * s, path_length=s, step=step, smooth=False
    )
    np.testing.assert_allclose(path.grad_x * dx + path.grad_y * dy, 4 * s, atol=1e-13)
    np.testing.assert_allclose(path.grad_x * dy - path.grad_y * dx, 0, atol=1e-13)
    np.testing.assert_array_equal(path.f_para, -4 * s)


def test_separate_bands_keep_their_own_tangents():
    s = np.arange(6.0)
    x = np.r_[s, s * 0]
    y = np.r_[s * 0, s]
    path = from_path_forces(
        x, y, x + y, -np.ones(12), step=np.repeat([0, 1], 6)
    )
    np.testing.assert_allclose(path.grad_x, np.repeat([1.0, 0.0], 6), atol=1e-14)
    np.testing.assert_allclose(path.grad_y, np.repeat([0.0, 1.0], 6), atol=1e-14)


def test_collapsed_projection_cannot_determine_a_gradient():
    path = from_path_forces([0, 0], [1, 1], [1, 2], [-1, -1], path_length=[0, 1])
    assert np.isnan(path.grad_x).all() and np.isnan(path.grad_y).all()


@pytest.mark.parametrize("s", [[0, 1], [0, np.nan, 2], [0, 0, 1], [2, 1, 0]])
def test_invalid_path_length(s):
    with pytest.raises(ValueError, match="path_length"):
        from_path_forces([0, 1, 2], [0, 0, 1], [0, 1, 3], [-1, -1, -1], path_length=s)
