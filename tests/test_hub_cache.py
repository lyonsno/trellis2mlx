"""Cache discovery is local and follows the same settings as hf download."""

import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("override", [False, True])
def test_hub_cache_settings_and_cached_main(tmp_path, override):
    env = dict(os.environ, HF_HOME=str(tmp_path / "home"), HF_HUB_OFFLINE="1")
    env.pop("HUGGINGFACE_HUB_CACHE", None)
    env.pop("HF_HUB_CACHE", None)
    root = tmp_path / "home" / "hub"
    if override:
        root = tmp_path / "separate"
        env["HF_HUB_CACHE"] = str(root)

    snapshots = {}
    for role, repo, file in [
        ("sparse_structure_flow", "microsoft--TRELLIS.2-4B",
         "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"),
        ("sparse_structure_decoder", "microsoft--TRELLIS-image-large",
         "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"),
        ("dinov3_image_encoder", "facebook--dinov3-vitl16-pretrain-lvd1689m",
         "model.safetensors"),
    ]:
        model = root / f"models--{repo}"
        (model / "refs").mkdir(parents=True)
        (model / "refs" / "main").write_text("b" * 40)
        for rev in ("a" * 40, "b" * 40):
            snapshot = model / "snapshots" / rev
            (snapshot / file).parent.mkdir(parents=True)
            (snapshot / file).touch()
        snapshots[role] = str(snapshot if role == "dinov3_image_encoder" else snapshot / file)

    # Hub constants read the environment at import time, as in a fresh CLI process.
    code = """
import json
from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths
print(json.dumps(build_trellis_production_default_checkpoint_paths()))
"""
    paths = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env))
    assert {role: paths[role] for role in snapshots} == snapshots


def test_single_snapshot_without_ref_and_explicit_root(tmp_path):
    from trellmlx.production_model_loader import build_trellis_production_default_checkpoint_paths

    snapshots = tmp_path / "models--microsoft--TRELLIS.2-4B" / "snapshots"
    ckpts = snapshots / ("c" * 40) / "ckpts"
    ckpts.mkdir(parents=True)
    paths = build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path)
    assert paths["shape_decoder"] == str(ckpts / "shape_dec_next_dc_f16c32_fp16.safetensors")


def test_incomplete_pin_does_not_shadow_downloaded_checkpoint(tmp_path):
    from trellmlx.production_model_loader import (
        TRELLIS_IMAGE_LARGE_SNAPSHOT,
        build_trellis_production_default_checkpoint_paths,
    )

    repo = tmp_path / "models--microsoft--TRELLIS-image-large"
    (repo / "snapshots" / TRELLIS_IMAGE_LARGE_SNAPSHOT / "ckpts").mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("d" * 40)
    path = repo / "snapshots" / ("d" * 40) / "ckpts" / "ss_dec_conv3d_16l8_fp16.safetensors"
    path.parent.mkdir(parents=True)
    path.touch()
    paths = build_trellis_production_default_checkpoint_paths(hf_cache_root=tmp_path)
    assert paths["sparse_structure_decoder"] == str(path)
