"""Tiny cases captured from mtldiffrast and FlexGEMM on the original Metal route.

The CPU-tensor native modules were a4d51647 (raster) and 26526b44 (sample),
SHA-256 prefixes. The installed rasterizer keeps the last equal-depth triangle.
"""
import mlx.core as mx
import numpy as np
import pytest

from trellmlx.finishing.bake import _rasterize, _sample, bake


@pytest.mark.parametrize("face", [[0, 1, 2], [0, 2, 1]])
def test_half_open_triangle_both_windings(face):
    uv = mx.array([[0., 0.], [1., 0.], [0., 1.]])
    mask = _rasterize(uv, mx.array([face]), 4) > 0
    np.testing.assert_array_equal(np.asarray(mask), [
        [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])


def test_sparse_center_renormalization_and_unsupported_texels():
    coords = mx.array([[1, 1, 1], [2, 1, 1]])
    attrs = mx.array([[1., 0., 0., .2, .4, .6], [0., 1., 1., .6, .8, 1.]])
    grid = mx.array([[1.5, 1.5, 1.5], [1.75, 1., 1.], [0., 0., 0.], [4., 1., 1.]])
    sampled = _sample(grid / 4 - .5, coords, attrs, 4)
    np.testing.assert_allclose(np.asarray(sampled), [
        [1., 0., 0., .2, .4, .6], [.75, .25, .25, .3, .5, .7],
        [0.] * 6, [0.] * 6], atol=1e-6)


def test_overlap_winner_and_subpixel_coverage():
    uv = mx.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    ids = _rasterize(uv, mx.array([[0, 1, 2], [3, 2, 1], [0, 2, 1]]), 4)
    np.testing.assert_array_equal(np.asarray(ids), [
        [3, 3, 3, 2], [3, 3, 2, 2], [3, 2, 2, 2], [2, 2, 2, 2]])
    for offset, hit in [(.001, 1), (.002, 0)]:
        x = (.5 + offset) / 4
        shifted = mx.array([[x, 0.], [1., 0.], [x, 1.]])
        assert _rasterize(shifted, mx.array([[0, 1, 2]]), 4)[0, 0].item() == hit


class _Plane:
    """Project the rasterized +.25 plane onto z=0 in the original mesh."""

    def unsigned_distance(self, positions, *, return_uvw):
        assert isinstance(positions, mx.array) and return_uvw
        self.queries = np.asarray(positions)
        x, y, _ = positions.T
        u, v = 2 * x + .5, 2 * y + .5
        return (mx.full((len(x),), .25), mx.ones((len(x),), dtype=mx.int32),
                mx.stack([1 - u - v, u, v], axis=-1))


def _bake_plane(bvh, *, uv=None, phase=None, bad_attr=False):
    if uv is None:
        uv = mx.array([[0., 0.], [1., 0.], [0., 1.]])
    out = mx.array([[-.25, -.25, .25], [.25, -.25, .25], [-.25, .25, .25]])
    original = mx.array([[.25, -.25, 0.], [-.25, .25, 0.], [-.25, -.25, 0.],
                         [-.25, -.25, -.25]])
    coords = mx.array([[x, y, z] for z in [1, 0] for y in [0, 1] for x in [1, 0]])
    x, y, z = coords.T.astype(mx.float32)
    attrs = mx.stack([x, y, z, x * y, y * z, mx.full(x.shape, .75)], axis=1)
    if bad_attr:
        attrs[0, 0] = float("nan")
    return bake(out, mx.array([[0, 1, 2]]), uv, original,
                mx.array([[0, 3, 1], [2, 0, 1]]), bvh, attrs, coords,
                grid_size=2, texture_size=4, phase=phase)


def test_bake_projects_interpolated_covered_positions_before_sampling():
    phases = []
    plane = _Plane()
    texels, mask = _bake_plane(plane, phase=phases.append)
    assert phases == ["raster", "original_surface_transfer", "attribute_sample"]
    assert isinstance(texels, mx.array) and texels.dtype == mx.float32
    assert isinstance(mask, mx.array) and mask.dtype == mx.bool_
    assert texels.shape == (4, 4, 6) and mask.shape == (4, 4)
    v, u = (np.indices((4, 4)) + .5) / 4
    covered = u + v < 1
    np.testing.assert_array_equal(np.asarray(mask), covered)
    query = np.stack([u * .5 - .25, v * .5 - .25, u * 0 + .25], axis=-1)
    np.testing.assert_allclose(plane.queries, query[covered], atol=1e-6)
    expected = np.stack([u, v, u * 0 + .5, u * v, v * .5, u * 0 + .75], axis=-1)
    np.testing.assert_allclose(np.asarray(texels), expected * covered[..., None], atol=1e-6)


def test_bake_rejects_empty_raster_invalid_hit_and_nonfinite_sample():
    with pytest.raises(RuntimeError, match="no covered texels"):
        _bake_plane(_Plane(), uv=mx.zeros((3, 2)))

    class Miss(_Plane):
        def unsigned_distance(self, positions, *, return_uvw):
            d, ids, bary = super().unsigned_distance(positions, return_uvw=return_uvw)
            return d, -ids, bary

    with pytest.raises(RuntimeError, match="BVH"):
        _bake_plane(Miss())
    with pytest.raises(RuntimeError, match="nonfinite baked texture"):
        _bake_plane(_Plane(), bad_attr=True)
