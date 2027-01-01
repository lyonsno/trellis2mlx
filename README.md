# trellis2mlx

**Turn an image into a textured 3D model on your Mac.**

An [MLX](https://github.com/ml-explore/mlx)-native port of
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) for Apple Silicon.
It runs image conditioning, shape and material generation locally, then
simplifies the mesh, unwraps it, bakes PBR textures, and exports a GLB.
No NVIDIA GPU or PyTorch is required for the native route.

<table>
<tr>
<td><img src="assets/examples/warrior-768.png" width="320" alt="Textured warrior with braided beard, fur cloak, metal armor and lantern, generated at 768 resolution"></td>
<td><img src="assets/examples/bear-512-front.png" width="320" alt="Textured spiked bear on a circular base, generated at 512 resolution"></td>
<td><img src="assets/examples/kiln-500k.png" width="320" alt="Textured steel kiln with open refractory-lined door and articulated side pipework, generated at 768 resolution"></td>
</tr>
<tr>
<td align="center">Warrior · 768 · 4K maps</td>
<td align="center">Bear · 512 · 1K maps</td>
<td align="center">Kiln · 768 · 4K maps</td>
</tr>
</table>

Actual GLBs rendered in Kaminos, without geometry retouching. The warrior and
bear use the surface-preservation experiment that became the current cleanup
rule; the kiln uses the landed implementation. [Settings and provenance](docs/examples.json).

## Quick start

You need an Apple Silicon Mac, Python 3.11 or newer, and
[uv](https://docs.astral.sh/uv/). A complete textured shoe has been generated on
a **16 GB M2 Pro**; complex high-resolution objects can need considerably more
memory. See the [measured runtimes](#runtime-and-memory) below.

```bash
git clone https://github.com/lyonsno/trellis2mlx.git
cd trellis2mlx
uv venv .venv --python python3.11
source .venv/bin/activate
uv pip install -e .
```

The model weights are about 14 GB more. One of the models, DINOv3, is gated: [request access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), then log in with `hf auth login`. The page downloads the weights for you; from the command line, [download them first](#from-the-command-line).

### In your browser

```bash
python app.py
```

Open the address it prints, normally `http://127.0.0.1:7860`. The first time, press **Download missing weights** and let it finish. Then add an image or pick the example shoe, choose **Preview** or **Detailed**, and press **Generate**. [More about the page](#web-interface).

### From the command line

Download the weights, unless the page already has:

```bash
hf download microsoft/TRELLIS.2-4B \
  ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors \
  ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors \
  ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors \
  ckpts/shape_dec_next_dc_f16c32_fp16.safetensors \
  ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors \
  ckpts/tex_dec_next_dc_f16c32_fp16.safetensors
hf download microsoft/TRELLIS-image-large ckpts/ss_dec_conv3d_16l8_fp16.safetensors
hf download facebook/dinov3-vitl16-pretrain-lvd1689m
```

These name the files the generator loads, which is about 7 GB less than the whole repositories. The first run that removes an image's background fetches one more model by itself, about 176 MB.

Start with a single-object image and an eight-step preview:

```bash
PYTHONPATH=. python generate.py \
  --image your_image.png --output preview.glb \
  --seed 42 --steps 8 --no-cascade \
  --target-faces 100000 --texture-size 512 \
  --simplify-first --no-hole-fill --repair-exterior-surface \
  --save-checkpoints checkpoints/preview-01
```

Open `preview.glb` in a GLB viewer or Blender. Keep the checkpoint directory:
it lets you change simplification and texture-map resolution after a successful
run without paying for inference again. Four-step runs are useful for checking
the pipeline, but were too destructive to use as a visual quality baseline.

See [After your first TRELLIS preview](docs/after-your-first-preview.md) for side-by-side examples of when to try another seed, keep more triangles, or rebake the texture. It also shows how to check whether a hole was present before cleanup.

### Rebuild a surface from a saved preview

If the raw mesh has rounded features that turn angular after simplification, try rebuilding the surface before reducing it. [Compare the warrior’s beard and helmet at the same face target](docs/after-your-first-preview.md#rebuild-at-the-same-target). This experimental MLX and Metal command reuses the saved shape and appearance from the preview above. It needs Apple's Command Line Tools on first use.

```bash
python -m trellmlx.finishing checkpoints/preview-01 rebuilt.glb \
  --target-faces 100000 --texture-size 512 --project-back 0
```

Match the camera, triangle target and texture size. The preview displays both sides of a triangle. The rebuild exports an opaque, single-sided surface. For a fair geometry comparison, enable backface culling on both models in your viewer. Rebuilding can soften fine grooves or join surfaces that are close together. [Projection, requirements and limitations](docs/original-metal-remeshing.md).

## Web interface

`python app.py` ([install and start](#in-your-browser)) drives the same commands this README describes. **Preview** is the eight-step command above and **Detailed** is the 768 recipe below; **Settings** holds the other controls. The page shows which stage a run has reached, its log, the finished model in a 3D viewer and a download button. The **Refinish** tab changes the face count or texture size of a finished run, or rebuilds its surface, without running the models again. It starts from the settings that run was made with, so two finishes of one run differ only in what you change. A rebuild makes its own surface: it takes the face target and texture size and has no cleanup switches. A finished model's own face count is shown beside the target it was given; the two often differ.

Runs go one at a time, each as its own process: memory is returned when a run ends, and **Stop** ends one straight away. Every run keeps its image, exact command, log, checkpoints and GLB in `runs/<time>-<name>/`, so anything started in the page can be repeated or continued from a terminal. If the app is closed with Ctrl-C, the run in progress stops with it. If the app is killed outright, that run carries on by itself and keeps the runs folder; the app will not start there again until it ends.

**Download missing weights** runs the `hf download` commands above for whatever is not there yet, one run per repository, in the same queue and with the same log. The page moves on to the next as each finishes, and **Stop downloading** ends them all. Pressing the button again fetches what is still missing. It uses the login `hf` already has; the page never asks for a token. Without access to DINOv3 that one download fails and the other weights still arrive: request access, run `hf auth login`, and press the button again. Generating becomes possible as soon as the files are there, with no reload.

`python app.py --help` lists the options. The page is served to this Mac only and is never given a public share link. `--host 0.0.0.0` makes it reachable by anyone on your network, with no password: they can start runs, read everything in the runs folder and point **Refinish** at folders on this Mac.

## More detail, then cheaper iteration

For a detailed 768 cascade with 4K texture maps:

```bash
PYTHONPATH=. python generate.py \
  --image your_image.png --output detailed.glb \
  --seed 42 --resolution 768 --steps 12 \
  --target-faces 500000 --texture-size 4096 \
  --simplify-first --no-hole-fill --repair-exterior-surface \
  --save-checkpoints checkpoints/detail-01
```

Then try a smaller export from the **same saved raw mesh and appearance**:

```bash
PYTHONPATH=. python generate.py \
  --resume checkpoints/detail-01 --output detailed-200k.glb \
  --target-faces 200000 --texture-size 4096 \
  --simplify-first --no-hole-fill --repair-exterior-surface \
  --save-checkpoints checkpoints/detail-200k
```

Use a completed checkpoint set containing raw mesh **and decoded texture
attributes**. A directory with only conditioning or sparse coordinates is not
a supported finishing resume: `--resume` stops there with an error and never
starts a new generation. Keep each run's outputs in a separate directory.

The recipes above deliberately select simplify-first and skip hole filling.
Without overrides, the CLI requests a 1024 cascade, 12 steps, a 200K face
target, 1K maps, and hole filling. Check `python generate.py --help` for all
options; the token budget can reduce the effective cascade resolution.

### Which control changes what?

| Control | What it buys |
|---|---|
| `--no-cascade` | Single-pass 512 generation; useful for previewing an input or seed. |
| `--resolution 768` / `1024` | Higher-resolution cascade geometry and appearance. More inference work and memory. |
| `--steps` | Sampling work per stage. Start at 8 for previews; the detailed recipe uses 12. |
| `--target-faces` | Detail retained during simplification. Increasing it does not rerun or improve inference. |
| `--texture-size` | Baked atlas resolution. 4K maps can improve surface appearance, but cannot restore deleted geometry. |
| `--no-hole-fill` | Avoids adding filling triangles. Omit it to fill small openings, at the cost of a potentially much larger mesh. |
| `--repair-exterior-surface` | Enables the exterior-orientation repair used in the examples. It is separate from surface retention. |
| `--save-checkpoints` / `--resume` | Save inference products and reuse them for finishing experiments. |

A face target is **not a strict final face-count ceiling**. Filling can add
substantial geometry: the saved warrior grows from 962K faces / 103 MB without
filling to 1.66M faces / 148 MB with filling, with only a subtle visible change
in the inspected views. Million-face, UV-expanded exports can also be heavy
in a browser. Start below that budget unless the object's detail warrants it.

## Runtime and memory

These are measured examples, not fixed completion times. Object complexity,
resolution, thermal state and competing workloads matter.

| Machine and case | Scope | Measured time |
|---|---|---:|
| M4 Max, mechanical object, 512 / 8 steps / 100K / 512 maps | Full generation, historical preview matrix | ~3m07s |
| M4 Max, textured shoe, cascade | Full generation, historical reference run | ~8m36s |
| M2 Pro, 16 GB, textured shoe, cascade | Full generation; 6.75 GB peak RSS | 21m05s |
| M4 Max, saved warrior 768 / 1M / 4K, no fill | Finishing only, surface-preservation experiment | 3m49s |
| M4 Max, saved bear 512 / 200K / 1K, no fill | Finishing only, surface-preservation experiment | 37s |

The shoe demonstrates a useful 16 GB route, not a memory ceiling for every
asset. A separate 768 warrior generation reached **63.8 GiB peak process
footprint**. Serialize heavy GPU work; this is not a background workload to
assume will leave the machine unaffected. [Benchmark details and limits](docs/validation.md).

Experimental `--quantize 4` reduces flow-model weight memory by about 6.4×.
It did **not** speed up the measured M2 Pro flow-stage benchmark.
[Quantization measurements and rerun command](docs/validation.md#quantization-experimental).

## What changed in mesh quality

Fine beard and fur surfaces were being lost during cleanup, even when the raw
model output contained them. Repairing non-manifold edges split attached
surfaces into small pieces; a later small-component filter mistook those pieces
for removable debris.

The local cleanup now decides which small components to remove **before**
splitting and preserves that decision through later passes. This recovered
visible surfaces on the warrior and both bear resolutions, without rerunning
inference. Hole filling remains a separate choice: keeping existing detail and
patching openings are different operations.

[Before/after counts, filled/unfilled costs, and the reference-policy distinction](docs/validation.md#surface-preservation).

## Limits and useful next checks

- A coherent output is not guaranteed for every image or seed. Inspect a preview
  before spending on higher resolution.
- Higher face budgets preserve more detail but increase file size, UV work and
  viewer cost. Inspect the exported GLB, not just the requested target.
- Cleanup, inference resolution and texture-map size affect different parts of
  quality. Saved checkpoints let you test finishing changes independently.
- Metal command-buffer failures have occurred on complex runs. Preserve completed
  checkpoints and the failure log; an interrupted directory is not automatically
  resumable.
- `--qem-simplify` remains an experimental alternative. The explicit
  `--reference-cleanup` comparison retains reference split-then-filter behavior
  and cannot be combined with `--no-hole-fill`.

## How it works

Native MLX DINOv3 conditioning → sparse structure → low-resolution shape flow
→ optional high-resolution cascade → mesh extraction and cleanup → texture
flow/decode → UV unwrap, PBR bake and GLB export.

The technical investigation separated numerical differences from damage
introduced after inference. A rough final mesh was not, by itself, evidence of
a broken model port. See the
[cross-runtime causal-forensics case study](docs/cross-runtime-causal-forensics.md),
[historical porting map](docs/architecture-map.md) and [UV unwrap notes](docs/uv-unwrap.md).

## Tests

```bash
uv run --with pytest python -m pytest tests/ -v
```

Test suite covers core modules, onboarding contracts, and witness renderer behavior.
The [validation guide](docs/validation.md#witness-renderer) also includes a
GLB witness renderer that does not rerun inference.

## Credits

- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft Research — the model.
- [trellis-mac](https://github.com/shivampkumar/trellis-mac) by Shivam Kumar — the earlier PyTorch MPS route that proved Mac viability.
- [trellis2-apple](https://github.com/pedronaugusto/trellis2-apple) by Pedro Naugusto — Metal modules.
- [MLX](https://github.com/ml-explore/mlx) by Apple — the inference framework.

## License

MIT for the porting code. Model weights retain their respective upstream
licenses; see the model repositories linked in the installation instructions.
