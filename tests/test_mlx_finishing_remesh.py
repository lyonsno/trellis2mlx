"""Exercise on Metal with analytic distances, independent of the BVH kernel."""
from itertools import product
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="requires Apple Metal")


def _check_point_shell(vertices, faces, center, radius):
    # One strictly negative corner, surrounded by zero or positive samples.
    # The three intersections in each adjacent voxel average to radius / 3.
    expected = center + np.array(list(product((-1, 1), repeat=3))) * radius / 3
    np.testing.assert_allclose(vertices, expected, atol=2e-7)
    # mtlmesh cell-major, axis-minor output and the two winding branches.
    np.testing.assert_array_equal(faces, [
        [0, 1, 3], [0, 3, 2], [0, 4, 5], [0, 5, 1], [0, 2, 6], [0, 6, 4],
        [1, 7, 3], [1, 5, 7], [2, 7, 6], [2, 3, 7], [4, 7, 5], [4, 6, 7],
    ])


def _point_shell(resolution, band, project_back, *, bad_face=False):
    import mlx.core as mx
    from trellmlx.finishing.remesh import remesh_narrow_band_dc

    origin = mx.array([.125, -.25, .5])
    queries = []

    class Point:
        def unsigned_distance(self, points, return_uvw=False):
            assert points.dtype == mx.float32 and points.shape[1] == 3
            queries.append((len(points), return_uvw))
            distances = mx.sqrt(mx.sum(mx.square(points - origin), axis=1))
            ids = mx.ones(len(points), dtype=mx.int32)
            weights = None
            if return_uvw:
                if bad_face:
                    ids = -ids
                weights = mx.broadcast_to(mx.array([.25, .5, .25]), points.shape)
            return distances, ids, weights

    # Only the second triangle's barycentric combination gives origin.
    source = origin + mx.array([[-1., 0, 0], [0, 1, 0], [1, -2, 0]])
    vertices, faces = remesh_narrow_band_dc(
        source, mx.array([[0, 2, 1], [0, 1, 2]]), center=origin, scale=1.,
        resolution=resolution, band=band, project_back=project_back, bvh=Point())
    assert isinstance(vertices, mx.array) and vertices.dtype == mx.float32
    assert isinstance(faces, mx.array) and faces.dtype == mx.int32
    _check_point_shell(np.asarray(vertices), np.asarray(faces), np.asarray(origin),
                       band / resolution * (1 - project_back))
    return queries


def test_zero_is_outside_and_projection_uses_original_face():
    queries = _point_shell(4, 1., 0.)
    assert not any(project for _, project in queries)
    assert _point_shell(4, .75, .5)[-1] == (8, True)


def test_sparse_refinement_at_full_grid_resolution():
    queries = _point_shell(512, 1., 0.)
    assert [n for n, _ in queries[:-1]] == [32**3, 64, 64, 64, 64]


def test_missing_projection_hit_cannot_index_the_last_face():
    with pytest.raises(RuntimeError, match="invalid projection"):
        _point_shell(4, 1., .5, bad_face=True)


def test_plane_at_domain_edges_does_not_wrap_row_boundaries():
    import mlx.core as mx
    from trellmlx.finishing.remesh import remesh_narrow_band_dc

    class Plane:
        def unsigned_distance(self, points):
            return mx.abs(points[:, 0]), mx.zeros(len(points), mx.int32), None

    v, f = remesh_narrow_band_dc(
        mx.array([[0., -3, -3], [0., 3, -3], [0., 0, 3]]), mx.array([[0, 1, 2]]),
        center=mx.zeros(3), scale=1.5, resolution=6, bvh=Plane())
    # Two 6x6 sheets, each with 5x5 complete quads. All normals face outward.
    v, f = np.asarray(v), np.asarray(f)
    assert v.shape == (72, 3) and f.shape == (100, 3)
    np.testing.assert_allclose(np.abs(v[:, 0]), .25, atol=1e-7)
    a, b, c = v[f].transpose(1, 0, 2)
    np.testing.assert_allclose(np.cross(b - a, c - a)[:, 0], np.sign(a[:, 0]) / 16, atol=1e-7)


def test_missing_corner_cannot_silently_erase_intersections():
    import mlx.core as mx
    from trellmlx.finishing.remesh import _surface

    cells = mx.array([0, 1, 3, 4, 9, 10, 12, 13])
    corners = mx.arange(1, 27)  # first cell has no (0, 0, 0) sample
    with pytest.raises(RuntimeError, match="missing corner"):
        _surface(cells, corners, mx.where(corners == 13, -1., 1.), 3, mx.zeros(3), 1.)
