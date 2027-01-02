"""Consumer check for original surface rebuilding without a Torch installation."""
import sys
import subprocess

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='requires Apple Metal')


def test_saved_cube_avoids_torch_and_exports_a_textured_mesh(tmp_path):
    import trimesh
    from trellmlx.checkpoint import save_checkpoint
    mesh = trimesh.creation.box(extents=[.5] * 3)
    save_checkpoint(tmp_path, "mesh_raw", mesh_grid_size=16,
                    vertices=np.array(mesh.vertices, np.float32), faces=np.array(mesh.faces, np.int32))
    coords = np.indices((16, 16, 16), dtype=np.int32).reshape(3, -1).T
    attrs = np.tile(np.array([.2, .5, .7, .3, .8, 1], np.float32), (len(coords), 1))
    save_checkpoint(tmp_path, "texture", tex_coords_spatial=coords, tex_np=attrs, mesh_grid_size=16)
    output = tmp_path / 'cube.glb'
    run = subprocess.run([sys.executable, '-c', """
import runpy, sys
class BlockTorch:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'torch', 'cumesh', 'mtlbvh', 'mtldiffrast', 'mtlgemm', 'mtlmesh', 'flex_gemm'}:
            raise RuntimeError('tried to load reference dependency ' + name)
sys.meta_path.insert(0, BlockTorch())
runpy.run_module('trellmlx.finishing', run_name='__main__')
""", str(tmp_path), str(output), '--target-faces', '500', '--texture-size', '64'],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = trimesh.load(output, force='mesh', process=False)
    assert 0 < len(result.faces) <= 500
    material = result.visual.material
    assert material.alphaMode == "OPAQUE" and not material.doubleSided
    assert material.baseColorTexture.size == material.metallicRoughnessTexture.size == (64, 64)
    np.testing.assert_allclose(np.median(material.baseColorTexture, axis=(0, 1)),
                               [51, 127, 178, 255], atol=2)
    np.testing.assert_allclose(np.median(material.metallicRoughnessTexture, axis=(0, 1)),
                               [0, 204, 76], atol=2)


def test_preflight_stops_before_rebuilding_on_missed_surface(monkeypatch):
    from trellmlx.finishing import pipeline

    def miss():
        raise RuntimeError("deep source-surface BVH preflight failed")

    monkeypatch.setattr(pipeline, "verify_deep_bvh", miss)
    monkeypatch.setattr(pipeline, "prefill", lambda *_: pytest.fail("started mesh work"))
    with pytest.raises(RuntimeError, match="deep source-surface BVH"):
        pipeline.to_glb(np.eye(3, dtype=np.float32), [[0, 1, 2]], np.ones((1, 6)),
                        [[0, 0, 0]], grid_size=16)


def test_checkpoint_grid_conflict_and_missing_grid(tmp_path):
    from trellmlx.finishing.pipeline import finish_checkpoints
    np.savez(tmp_path / "mesh_raw.npz")
    np.savez(tmp_path / "texture.npz")
    with pytest.raises(ValueError, match="--grid-size"):
        finish_checkpoints(tmp_path)
    np.savez(tmp_path / "mesh_raw.npz", mesh_grid_size=512)
    np.savez(tmp_path / "texture.npz", mesh_grid_size=768)
    with pytest.raises(ValueError, match="conflicting"):
        finish_checkpoints(tmp_path)


def test_generator_sidecars_resolve_grid_and_conflicts(tmp_path, monkeypatch):
    from trellmlx.checkpoint import save_checkpoint
    from trellmlx.finishing import pipeline
    save_checkpoint(tmp_path, 'mesh_raw', vertices=np.eye(3), faces=np.array([[0, 1, 2]]),
                    mesh_grid_size=512)
    save_checkpoint(tmp_path, 'texture', tex_np=np.ones((1, 6)),
                    tex_coords_spatial=np.zeros((1, 3), np.int32), mesh_grid_size=512)
    monkeypatch.setattr(pipeline, 'to_glb', lambda *data, **kw: kw['grid_size'])
    assert pipeline.finish_checkpoints(tmp_path) == 512
    (tmp_path / 'texture.json').write_text('{"mesh_grid_size": 768}')
    with pytest.raises(ValueError, match="conflicting"):
        pipeline.finish_checkpoints(tmp_path)
    (tmp_path / 'texture.json').write_text('{"mesh_grid_size": 512}')
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    for name in ('mesh_raw.npz', 'texture.npz'):
        (legacy / name).write_bytes((tmp_path / name).read_bytes())
    assert pipeline.finish_checkpoints(legacy, grid_size=512) == 512
    with pytest.raises(ValueError, match="conflicting"):
        pipeline.finish_checkpoints(tmp_path, grid_size=768)
    np.savez(tmp_path / "texture.npz", mesh_grid_size=768)
    with pytest.raises(ValueError, match="conflicting"):
        pipeline.finish_checkpoints(tmp_path)
    (tmp_path / "mesh_raw.json").write_text('{"mesh_grid_size": true}')
    with pytest.raises(ValueError, match="positive integer"):
        pipeline.finish_checkpoints(tmp_path)


def test_default_resume_uses_rebuilt_surface_and_records_source(tmp_path):
    import json
    import trimesh
    from trellmlx.checkpoint import save_checkpoint

    source, saved = tmp_path / 'source', tmp_path / 'saved'
    mesh = trimesh.creation.box(extents=[.5] * 3)
    save_checkpoint(source, 'mesh_raw', vertices=mesh.vertices.astype('f4'),
                    faces=mesh.faces.astype('i4'), mesh_grid_size=16)
    coords = np.indices((16, 16, 16), dtype=np.int32).reshape(3, -1).T
    color = np.tile(np.array([.2, .5, .7, .3, .8, 1], 'f4'), (len(coords), 1))
    save_checkpoint(source, 'texture', tex_coords_spatial=coords, tex_np=color, mesh_grid_size=16)
    output = tmp_path / 'model.glb'
    run = subprocess.run([sys.executable, 'generate.py', '--resume', str(source),
                          '--output', str(output), '--save-checkpoints', str(saved),
                          '--target-faces', '500', '--texture-size', '64'],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    result = trimesh.load(output, force='mesh', process=False)
    assert 12 < len(result.faces) <= 500
    assert not result.visual.material.doubleSided
    assert result.visual.material.baseColorTexture.size == (64, 64)
    with np.load(saved / 'final_glb.npz') as data:
        route = json.loads(data['postprocess_route_json'].item())
        assert route['finish'] == 'rebuild' and route['project_back'] == 0
        assert route['reduction'] == 'visibility'
        assert route['span_vertices'] == 0
        assert 'mesh_raw.npz' in json.loads(data['resume_source_identity_json'].item())['files']
    with np.load(saved / 'mesh_uv.npz') as uv:
        assert len(uv['vmapping']) == len(uv['uvs'])
    with np.load(saved / 'mesh_clean.npz') as geom:
        assert len(geom['faces']) >= len(result.faces)


def test_direct_cleanup_is_explicit_or_selected_by_legacy_options():
    import generate
    from argparse import Namespace

    original = dict(finish=None, target_faces=200000, texture_size=1024,
                    uv_method="auto", texture_backend="gpu",
                    no_cleanup=False, simplify_first=False, keep_largest=False, no_hole_fill=False,
                    reference_cleanup=False, qem_simplify=False, repair_exterior_surface=False)
    assert generate._resolve_finish(Namespace(**original)) == 'rebuild'
    assert generate._resolve_finish(Namespace(**{**original, 'finish': 'direct'})) == 'direct'
    for key, value in dict(no_cleanup=True, keep_largest=True, simplify_first=True,
                           repair_exterior_surface=True, reference_cleanup=True, target_faces=0,
                           texture_backend="cpu", uv_method="cube", qem_simplify=True,
                           no_hole_fill=True).items():
        args = Namespace(**{**original, key: value})
        assert generate._resolve_finish(args) == 'direct'
        args.finish = "rebuild"
        with pytest.raises(ValueError, match="direct"):
            generate._resolve_finish(args)


@pytest.mark.parametrize("flags,needs_native", [
    ([], True),
    (["--stop-after-stage", "mesh_clean"], True),
    (["--stop-after-stage", "mesh_raw"], False),
    (["--finish", "direct"], False),
])
def test_native_build_precedes_inference_only_for_rebuild(monkeypatch, tmp_path, flags, needs_native):
    import generate
    from trellmlx import production_model_loader
    from trellmlx.finishing import mesh, bvh

    attempts = []

    def stop_at_weights():
        raise RuntimeError("reached weights")

    def unavailable(directory, sources):
        attempts.append(directory)
        raise RuntimeError("missing compiler")

    monkeypatch.setattr(production_model_loader, "build_trellis_production_default_checkpoint_paths",
                        stop_at_weights)
    monkeypatch.setattr(mesh, "native_library", unavailable)
    monkeypatch.setattr(bvh, "native_library", unavailable)
    mesh._backend.cache_clear()
    monkeypatch.setattr(sys, "argv", ["generate.py", "--image", "unused.png",
                                     "--save-checkpoints", str(tmp_path), *flags])
    with pytest.raises(RuntimeError, match="missing compiler" if needs_native else "reached weights"):
        generate.main()
    assert bool(attempts) == needs_native


@pytest.mark.parametrize("kind,message", [
    ("texture", "six finite appearance"),
    ("coords", "appearance coordinates"),
    ("grid", "conflicting mesh_grid_size"),
    ("missing", "python -m trellmlx.finishing"),
    ("bound", "entered rebuild"),
])
def test_resume_checks_bound_appearance_before_rebuilding(monkeypatch, tmp_path, kind, message):
    import generate
    from trellmlx.finishing import pipeline
    from trellmlx.checkpoint import save_checkpoint

    fields = {} if kind == "missing" else {"mesh_grid_size": 16}
    save_checkpoint(tmp_path, "mesh_raw", vertices=np.eye(3), faces=np.array([[0, 1, 2]]),
                    **fields)
    save_checkpoint(tmp_path, "texture",
                    tex_coords_spatial=np.array([[0, 0, 16 if kind == "coords" else 1]]),
                    tex_np=np.zeros((1, 5 if kind == "texture" else 6)), **fields)
    if kind == "grid":
        np.savez(tmp_path / "mesh_raw.npz", vertices=np.eye(3), faces=np.array([[0, 1, 2]]),
                 mesh_grid_size=32)
    opens = []
    load = np.load

    def once(path, *args, **kwargs):
        assert path not in opens and len(opens) < 2
        opens.append(path)
        return load(path, *args, **kwargs)

    def reached(*args, **kwargs):
        raise ValueError("entered rebuild")

    monkeypatch.setattr(np, "load", once)
    monkeypatch.setattr(pipeline, "rebuild_geometry", reached)
    monkeypatch.setattr(sys, "argv", ["generate.py", "--resume", str(tmp_path)])
    with pytest.raises(ValueError, match=message):
        generate.main()


def test_invalid_texture_size_does_not_load_weights(monkeypatch, capsys):
    import generate
    from trellmlx import production_model_loader

    monkeypatch.setattr(production_model_loader, "build_trellis_production_default_checkpoint_paths",
                        lambda: pytest.fail("attempted to load model"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "--image", "unused.png", "--texture-size", "0"])
    with pytest.raises(SystemExit):
        generate.main()
    assert "--texture-size must be positive" in capsys.readouterr().err
