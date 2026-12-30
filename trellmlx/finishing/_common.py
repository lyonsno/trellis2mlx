"""Geometry fixture and GLB conventions shared by both original-remesh paths.

Material packing and orientation follow TRELLIS.2 5565d240,
o-voxel/o_voxel/postprocess.py (MIT).
"""
import numpy as np


def deep_bvh_fixture(n):
    xs, ys = np.meshgrid(np.linspace(-1, 1, n).astype(np.float32),
                         np.linspace(-1, 1, n).astype(np.float32), indexing="ij")
    zs = (0.3 * np.sin(4 * xs) * np.cos(4 * ys)).astype(np.float32)
    vertices = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    v00, v01 = (i * n + j).ravel(), (i * n + j + 1).ravel()
    v10, v11 = ((i + 1) * n + j).ravel(), ((i + 1) * n + j + 1).ravel()
    faces = np.concatenate([np.stack([v00, v10, v11], axis=1),
                            np.stack([v00, v11, v01], axis=1)]).astype(np.int32)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(vertices), size=2000, replace=False)
    return vertices, faces, sample


def textured_mesh(out_v, out_f, uv, normals, texels, mask):
    import cv2
    from PIL import Image
    import trimesh

    baked = np.clip(texels * 255, 0, 255).astype(np.uint8)
    missing = (~mask).astype(np.uint8)
    rgb = cv2.inpaint(baked[..., :3], missing, 3, cv2.INPAINT_TELEA)
    metallic, roughness, alpha = [
        cv2.inpaint(baked[..., channel], missing, 1, cv2.INPAINT_TELEA)[..., None]
        for channel in (3, 4, 5)]
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([rgb, alpha], axis=-1)),
        baseColorFactor=np.array([255] * 4, dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate(
            [np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1., roughnessFactor=1., alphaMode="OPAQUE", doubleSided=False)
    v_np, f_np, uv_np, n_np = [np.array(x, copy=True) for x in (out_v, out_f, uv, normals)]
    v_np[:, 1], v_np[:, 2] = v_np[:, 2].copy(), -v_np[:, 1].copy()
    n_np[:, 1], n_np[:, 2] = n_np[:, 2].copy(), -n_np[:, 1].copy()
    uv_np[:, 1] = 1 - uv_np[:, 1]
    return trimesh.Trimesh(vertices=v_np, faces=f_np, vertex_normals=n_np,
                          process=False,
                          visual=trimesh.visual.TextureVisuals(uv=uv_np, material=material))
