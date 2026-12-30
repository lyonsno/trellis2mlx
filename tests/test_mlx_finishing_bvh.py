"""Small numerical checks for the saved-checkpoint distance and projection queries."""
import numpy as np
import pytest


def _layers():
    # Input face order deliberately differs from spatial order. Exact closest
    # points cover a face interior, an edge, a vertex and a distant query.
    levels = np.array([9, 5, 2, 3, 6, 0, 1, 8, 4, 7], dtype=np.float32)
    vertices = np.tile(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], np.float32),
                       (len(levels), 1))
    vertices[:, 2] = levels.repeat(3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    queries = np.array([[.25, .5, 3.25], [1.25, 1.25, 7.875], [-.25, -.5, 1],
                        [.5, .5, 2010]], np.float32)
    return vertices, faces, queries


def _check_layers(distances, ids, uvw):
    np.testing.assert_allclose(distances, [.25, .375, np.sqrt(.3125), 2001], atol=1e-6)
    np.testing.assert_array_equal(ids, [3, 7, 6, 0])
    np.testing.assert_allclose(uvw, [[.625, .125, .25], [0, .5, .5], [1, 0, 0],
                                     [.5, .25, .25]], atol=1e-6)


def test_unsigned_distance_and_source_projection():
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    vertices, faces, points = map(mx.array, _layers())
    tree = BVH(vertices, faces)
    distances, ids, uvw = tree.unsigned_distance(points, return_uvw=True)
    assert all(isinstance(x, mx.array) for x in (distances, ids, uvw))
    assert (distances.dtype, ids.dtype, uvw.dtype) == (mx.float32, mx.int32, mx.float32)
    _check_layers(*map(np.asarray, (distances, ids, uvw)))
    projected = (vertices[faces[ids]] * uvw[:, :, None]).sum(axis=1)
    np.testing.assert_allclose(np.asarray(projected),
                               [[.25, .5, 3], [1, 1, 8], [0, 0, 1], [.5, .5, 9]])
    d, f, weights = tree.unsigned_distance(points)
    assert weights is None
    np.testing.assert_array_equal(np.asarray(d), np.asarray(distances))
    np.testing.assert_array_equal(np.asarray(f), np.asarray(ids))


def test_multilevel_strided_input_against_independent_closest_points():
    import igl
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    rng = np.random.default_rng(73)
    vertices = rng.uniform(-1, 1, (3 * 137, 3)).astype(np.float32)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    points = rng.uniform(-1.5, 1.5, (47, 3)).astype(np.float32)
    ref_sq, ref_ids, ref_points = igl.point_mesh_squared_distance(
        points.astype(np.float64), vertices.astype(np.float64), faces)
    # Both the ctypes builder and the Metal query must honour strided inputs.
    v, f, p = [mx.array(x.T.copy()).T for x in (vertices, faces, points)]
    d, ids, uvw = BVH(v, f).unsigned_distance(p, return_uvw=True)
    np.testing.assert_allclose(np.asarray(d), np.sqrt(ref_sq), atol=2e-6)
    np.testing.assert_array_equal(np.asarray(ids), ref_ids)
    projected = (v[f[ids]] * uvw[:, :, None]).sum(axis=1)
    np.testing.assert_allclose(np.asarray(projected), ref_points, atol=1e-5)


def test_single_leaf_and_source_barycentric_cutoff():
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    # mtlbvh uses a centroid for the texture transfer when the squared
    # cross-product is below 1e-12. Keep its distance separate from that rule.
    v = mx.array([[0., 0., 0.], [.0005, 0., 0.], [0., .0005, 0.]])
    tree = BVH(v, mx.array([[0, 1, 2]]))
    d, ids, uvw = tree.unsigned_distance(v[:1], return_uvw=True)
    assert d.item() == 0 and ids.item() == 0
    np.testing.assert_allclose(np.asarray(uvw), [[1 / 3] * 3])
    d, ids, uvw = tree.unsigned_distance(v[:0], return_uvw=True)
    assert (d.shape, ids.shape, uvw.shape) == ((0,), (0,), (0, 3))


def test_invalid_geometry_or_query_cannot_be_reported_as_a_hit():
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    v, f, q = map(mx.array, _layers())
    with pytest.raises(ValueError, match="indices"):
        BVH(v, mx.array([[0, 1, -1]]))
    with pytest.raises(ValueError, match="indices"):
        BVH(v, mx.array([[0, 1, len(v)]]))
    with pytest.raises(ValueError, match="empty"):
        BVH(v, f[:0])
    with pytest.raises(ValueError, match="finite"):
        BVH(v * float("nan"), f)
    with pytest.raises(ValueError, match="int32"):
        BVH(v, f.astype(mx.float32))
    tree = BVH(v, f)
    with pytest.raises(ValueError, match="shape"):
        tree.unsigned_distance(q[:, :2])
    with pytest.raises(ValueError, match="finite"):
        tree.unsigned_distance(mx.array([[0., 0., float("nan")]]))
    with pytest.raises(RuntimeError, match="hit"):
        tree.unsigned_distance(mx.array([[1e30, 0., 0.]]))


def test_stack_overflow_fails_instead_of_dropping_subtrees(monkeypatch):
    import mlx.core as mx
    from trellmlx.finishing import bvh

    v, f, q = map(mx.array, _layers())
    # Force the first four-child expansion to overflow an undersized stack.
    monkeypatch.setattr(bvh, "_STACK_SIZE", 3)
    with pytest.raises(RuntimeError, match="stack overflow"):
        bvh.BVH(v, f).unsigned_distance(q)


def test_extension_of_opposite_edge_transfers_from_closest_endpoint():
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    v = mx.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    tree = BVH(v, mx.array([[0, 1, 2]]))
    d, _, weights = tree.unsigned_distance(mx.array([[2., -1., 0.]]), return_uvw=True)
    assert d.item() == pytest.approx(np.sqrt(2))
    np.testing.assert_array_equal(np.asarray(weights), [[0., 1., 0.]])


def test_roundoff_in_nearly_collinear_faces_cannot_extrapolate():
    import mlx.core as mx
    from trellmlx.finishing.bvh import BVH

    v = mx.array([[.03, .3, .9], [.01, .1, .3], [.02, .2, .6]])
    tree = BVH(v, mx.array([[0, 1, 2]]))
    d, _, weights = tree.unsigned_distance(mx.zeros((1, 3)), return_uvw=True)
    assert d.item() == pytest.approx(np.linalg.norm([.01, .1, .3]))
    np.testing.assert_allclose(np.asarray(weights), [[1 / 3] * 3])
