"""Small, real Metal operations on the same topology as the saved cube."""
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='requires Apple Metal')


def _cube():
    import mlx.core as mx
    import trimesh
    box = trimesh.creation.box()
    return mx.array(box.vertices, mx.float32), mx.array(box.faces, mx.int32)


def test_fill_only_small_loops_and_leave_inputs_intact():
    v, f = _cube()
    from trellmlx.finishing.mesh import prefill
    # A tiny open cube has one square loop shorter than .03.
    open_faces = f[np.flatnonzero(np.asarray(v)[np.asarray(f), 2].min(1) < 0).tolist()]
    before = np.asarray(open_faces).copy()
    big_v, big_f = prefill(v, open_faces)
    assert (len(big_v), len(big_f)) == (8, 10)
    little_v, little_f = prefill(v * .005, open_faces)
    assert (len(little_v), len(little_f)) == (9, 14)
    np.testing.assert_allclose(np.asarray(little_v)[-1], [0, 0, .0025], atol=1e-8)
    np.testing.assert_array_equal(open_faces, before)


def test_real_reduction_and_seam_mapping():
    import mlx.core as mx
    import trimesh
    from trellmlx.finishing.mesh import simplify, unwrap
    sphere = trimesh.creation.icosphere(subdivisions=2)
    v, f = mx.array(sphere.vertices, mx.float32), mx.array(sphere.faces, mx.int32)
    sv, sf = simplify(v, f, 180)
    assert 0 < len(sf) <= 180 < len(f)
    assert sv.dtype == mx.float32 and sf.dtype == mx.int32
    np.testing.assert_array_equal(np.unique(sf), np.arange(len(sv)))
    ov, of, uv, vm, normals = unwrap(sv, sf)
    np.testing.assert_allclose(ov, np.asarray(sv)[np.asarray(vm)])
    assert len(of) == len(sf)
    assert uv.shape == (len(ov), 2) and np.isfinite(uv).all()
    assert normals.shape == sv.shape
    assert np.isfinite(normals).all()
    # Packed chart order may differ. Every oriented triangle must survive.
    def oriented(rows):
        return sorted(tuple(np.roll(row, -np.argmin(row))) for row in rows)
    assert oriented(np.asarray(vm)[np.asarray(of)]) == oriented(np.asarray(sf))


def test_out_of_range_never_reaches_metal():
    v, f = _cube()
    from trellmlx.finishing.mesh import prefill
    with pytest.raises(ValueError, match="indices"):
        prefill(v, f - 1)


def test_simplify_rejects_self_edges_before_dispatch(monkeypatch):
    import mlx.core as mx
    from trellmlx.finishing import mesh

    v, _ = _cube()
    f = mx.array([[0, 1, 2], [0, 2, 2]], mx.int32)
    monkeypatch.setattr(mesh, "_backend", lambda: pytest.fail("submitted a self-edge to Metal"))
    with pytest.raises(ValueError, match="repeated"):
        mesh.simplify(v, f, 1)


def test_uv_preserves_source_ids_across_unused_vertices_and_degenerate_removal():
    import mlx.core as mx
    from trellmlx.finishing.mesh import unwrap

    vertices, faces = _cube()
    header = mx.array([[9., 9., 9.], [0., 1., 2.], [0., 2., 2.], [0., 3., 2.]])
    v = mx.concatenate([header, vertices])
    f = mx.concatenate([mx.array([[1, 2, 3]]), faces + len(header)])
    ov, of, _, vm, normals = unwrap(v, f)
    vm = np.asarray(vm)
    np.testing.assert_array_equal(ov, np.asarray(v)[vm])
    oriented = lambda rows: sorted(tuple(np.roll(r, -np.argmin(r))) for r in rows)
    assert oriented(vm[np.asarray(of)]) == oriented(np.asarray(f)[1:])
    assert normals.shape == v.shape
    np.testing.assert_array_equal(np.asarray(normals)[:len(header)], 0.)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(normals)[vm], axis=1), 1., atol=1e-6)


def test_outer_shell_gets_more_faces_than_occluded_copy():
    import mlx.core as mx
    import trimesh
    from trellmlx.finishing.mesh import simplify

    # Slightly smaller concentric copy. Both surfaces start at 1280 faces.
    ball = trimesh.creation.icosphere(subdivisions=3, radius=.4)
    v = np.concatenate([ball.vertices, ball.vertices * .98])
    f = np.concatenate([ball.faces, ball.faces + len(ball.vertices)])
    sv, sf = simplify(mx.array(v, mx.float32), mx.array(f, mx.int32), 1400)
    mesh = trimesh.Trimesh(np.asarray(sv), np.asarray(sf), process=False)
    inner, outer = sorted(mesh.split(only_watertight=False), key=lambda m: m.area)
    assert len(outer.faces) > 2 * len(inner.faces)
    assert len(sf) <= 1400


def test_a_fine_span_keeps_its_middle_sections():
    import mlx.core as mx
    import trimesh
    from trellmlx.finishing.mesh import simplify

    # A skinny stem between two wide hubs. Measure true cross sections.
    profile = [(0., -.36), (.06, -.36), (.06, -.31)]
    profile.extend((.0025, t) for t in np.linspace(-.30, .30, 31))
    profile += [(.06, .31), (.06, .36), (0., .36)]
    stem = trimesh.creation.revolve(profile, sections=8)
    ball = trimesh.creation.icosphere(subdivisions=3, radius=.15)
    ball.apply_translation([.25, .25, 0])
    mesh = stem + ball
    v = mx.array(mesh.vertices, mx.float32)
    f = mx.array(mesh.faces, mx.int32)
    stats = {}
    sv, sf = simplify(v, f, 850, stats=stats)
    assert stats["span_vertices"] > 0
    assert stats["reduction"] == "visibility_and_spans"
    unchanged = {}
    simplify(v, f, len(f), stats=unchanged)
    assert unchanged == {"reduction": "none", "span_vertices": None}
    reduced = trimesh.Trimesh(np.asarray(sv), np.asarray(sf), process=False)
    assert 0 < len(sf) <= 850
    for z in (-.17, -.01, .17):
        section = trimesh.intersections.mesh_plane(reduced, [0, 0, 1], [0, 0, z])
        stem_pts = section[np.linalg.norm(section[:, 0, :2], axis=1) < .06]
        assert len(stem_pts) >= 8
        assert np.linalg.norm(stem_pts[:, :, :2], axis=2).min() > .002
