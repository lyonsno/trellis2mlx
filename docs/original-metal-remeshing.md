# Rebuild a saved surface on Apple Silicon

## MLX and Metal

Keep geometry in the original TRELLIS unit box through reduction. The error and thin-span thresholds assume this scale. Scale the exported GLB for your scene afterward.

The final checkpoint from `generate.py` records the effective method in `postprocess_route_json`. On Rebuild, `reduction` is `none` when the shell already fits the budget, `visibility` for exterior weighting alone, or `visibility_and_spans` when it also marks vertices on narrow connections. The reducer checks for spans once, at the first reduction step that starts at or below 200,000 triangles. A null `span_vertices` means it skipped the check. Zero means it found none. A positive count measures vertices marked at that step, before further collapses.

Start with a [saved preview](../README.md#quick-start). Use the directory containing `mesh_raw.npz` and `texture.npz` from the **same generation**. Keep the accompanying JSON files. The command checks grid size agreement between those files, the arrays and any explicit setting. A matching grid alone cannot establish that two files came from the same run.

```bash
python -m trellmlx.finishing checkpoints/preview-01 rebuilt.glb \
  --target-faces 200000 --texture-size 1024 --project-back 0
```

This example requests 200K faces and 1K maps. [See the two finishes on the same warrior](after-your-first-preview.md#rebuild-at-the-same-target). For a comparison against another finish, match its target and map size. The output must be a new GLB path. For older checkpoint pairs that omit the grid, supply the original decode resolution with e.g. `--grid-size 512`. The texture size is the width and height of the baked maps. The target is a triangle budget. Parallel edge collapses can finish below it.

At zero projection, the exporter fills small loops, builds a new shell around the surface and simplifies that shell. Higher `--project-back` values move vertices toward their nearest point on the filled original before simplification. Try `0.9` to recover small grooves and compare thin features and edges for roughness. Both settings sample color, metalness and roughness from the original. The rebuilt surface can bridge narrow gaps and soften corners. Inspect it from both sides, especially at open edges and junctions.

The regular Python install includes the native sources. Install Apple's Command Line Tools (`xcode-select --install`) if needed. On first use the exporter builds two small host libraries with `clang++` and caches them under `~/Library/Caches/trellis2mlx` or `$XDG_CACHE_HOME/trellis2mlx`. It compiles the shaders at runtime. This path uses MLX kernels for distance queries, contouring and texture transfer, native Metal for mesh operations, CPU code for hierarchy construction and compaction, xatlas for UVs, OpenCV for filling unused texels and trimesh for export. It needs neither PyTorch nor separately built CuMesh extensions. It checks a deep test hierarchy and the input surface before reconstruction. An error stops export. This is the default finish in `generate.py`, its `--resume` mode and the browser. Use `--finish direct` for the earlier cleanup path.

The native mesh and contouring code adapts [mtlmesh](https://github.com/pedronaugusto/mtlmesh) and the hierarchy adapts [mtlbvh](https://github.com/pedronaugusto/mtlbvh). See the [mesh license](../trellmlx/finishing/mesh_native/LICENSE) and [BVH license](../trellmlx/finishing/bvh_native/LICENSE.txt).

## Torch-facing Metal comparison runner (experimental)

This separate saved-checkpoint command reproduces the **stage order** of
TRELLIS.2's original remeshing exporter: prefill holes, retain the original
surface/BVH, rebuild with narrow-band dual contouring, project back, reduce
directly to the face target, unwrap, transfer normals through UV vertex maps,
and bake attributes sampled from the original surface. It does not run the
additional post-reconstruction cleanup used by the historical Mac exporter.

This separate comparison option
uses the existing **Torch-facing Metal** CuMesh, MtlBVH, mtldiffrast and
FlexGEMM modules; they are optional and are not installed by the core package.
CPU host tensors orchestrate custom Metal kernels. This is not a pure-MLX or
Swift remesher, and stage-order agreement does not establish numerical or visual
CUDA parity. A backend failure stops the command rather than selecting a
different exporter or dense sampling fallback.

Run with an interpreter containing those modules and put this checkout and
the selected compiled CuMesh package on `PYTHONPATH`:

```bash
python -u scripts/source_metal_remesh_finishing.py \
  --checkpoints /path/to/saved/checkpoints \
  --output-dir /path/to/new/finishing-attempt \
  --mesh-sha256 RAW_NPZ_SHA --texture-sha256 TEXTURE_NPZ_SHA \
  --backend-manifest /path/to/recorded-metal-runtime.json \
  --expected-revision CLEAN_CHECKOUT_SHA --grid-size 768 \
  --target-faces 1000000 --texture-size 4096 --band 1 --project-back 0.9
```

The checkpoint must contain `mesh_raw.npz` and `texture.npz` with decoded six
channel appearance. A recorded `mesh_grid_size` must match; older checkpoints
without that field use the explicitly declared grid, labeled as such in the
report. Recover that setting from the original run, not the mesh bounds. The output directory
must be new or empty (a completion supervisor may create its parent directory).
An atomic ownership marker prevents two producers from claiming the same empty
directory; any previous state is refused without overwrite. The explicit backend manifest maps every module returned by
`load_backend().identity` to its resolved path and SHA256 and lists selected
native `.so` and `.metallib` files under `binaries`, also with path and SHA256.
Use the same manifest for the small `scripts/source_metal_remesh_smoke.py`
composition witness and the natural input runs. Record its bytes with the
execution request. The runtime validates these identities before computation.
Imported native extensions are bound through their effective module paths;
shader-library hashes are labeled adjacent-file provenance, not authentication
of the runtime's loaded library object. For automatic sequential runs, add
`--require-composition-report /path/to/smoke/finishing/report.json` to gate a
natural-input command on the same source revision, backend manifest, complete
small-witness configuration/stages and still-matching output digest. Failed or
missing composition stops before backend dispatch and leaves a failure report.

The runner now also builds the upstream regression's 498,002-face nonplanar
grid with the selected Metal BVH and checks 2,000 deterministic on-surface
queries **before** dispatching either the small composition exporter or a
natural-input exporter. The known stale 24-slot traversal shader fails this
preflight; the isolated current 64-slot shader passes. The phase-bearing report
records the effective backend identity and the maximum observed distance.
This is a targeted dependency admission check, not a general BVH certificate.
Immediately after building the natural input's original-surface BVH, the runner queries every
face-referenced vertex against that same BVH and refuses reconstruction if
any unsigned distance exceeds `1e-6`, is nonfinite, or the result is incomplete.
Unreferenced vertices are excluded because they need not lie on a triangle.
That second check is a guard against positive-distance misses at source vertices, not a
general BVH correctness check: this backend can also return a zero-distance
sentinel after failing to find a triangle, and the guard does not test
off-surface queries or projected coordinates. It is not a claim that the
rebuilt mesh is watertight or CUDA-equivalent. It adds an all-referenced-vertex
distance query before remeshing; cost depends on input size. The check was
motivated by an installed mtlbvh shader whose 24-entry traversal stack missed
more than 4.6 million referenced vertices on the saved 768 warrior while a current
64-entry build missed none. Keep the effective backend manifest and this
natural-input check together; an old manifest can faithfully attest an old,
broken shader.

Outputs include all six mesh/UV/normal stages, an opaque one-sided PBR GLB,
and a phase-bearing `report.json`, including on failure. A nonempty existing output
is preserved and refusal is recorded in a separate sibling failure report.
Reopen/texture checks are structural admission, not visual-quality acceptance;
inspect the GLB in the same viewer and camera as its comparison.

Algorithm source: Microsoft TRELLIS.2 `5565d240c4a494caaf9ece7a554542b76ffa36d3`,
`o-voxel/o_voxel/postprocess.py` (MIT). Metal primitives: Pedro Augusto's
mtlmesh and trellis2-apple. The source's 100,000-face raster chunks consume
every face; this is memory tiling, not a face-count cap.
