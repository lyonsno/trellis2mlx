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

These earlier GLBs were rendered in Kaminos without geometry retouching. [Settings and provenance](docs/examples.json).

**New in 0.2.0** · The default finisher rebuilds the surface, spends more triangles on visible detail and transfers the original materials. This warrior came out at **13,877 triangles** with 2K maps. Look at the two fine strands above the lantern and the folds across the back.

![A 512 warrior, a close view of both lantern wires and the back of the fur cloak. All three views use the same textured GLB.](assets/examples/warrior-14k-textured.png)

[Compare the previous Preview with the new default](docs/after-your-first-preview.md#what-changes-in-preview). On a second seed, the same 100K request produced **473,927 triangles with Direct and 95,123 with Rebuild**.

[See the geometry beside the earlier 29,976-triangle result and the full surface](docs/after-your-first-preview.md#how-low-can-you-go). Rebuilding costs time and memory. At a 200K target on an M4 Max, the new reduction took about **21 seconds longer** than the earlier rebuild on this warrior. [Timings and tradeoffs](#runtime-and-memory).

## Quick start

You need an Apple Silicon Mac, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and Apple’s Command Line Tools. Run `xcode-select --install` if the tools are missing. The first rebuild compiles two small native libraries locally. Start with Preview. Even at 512, a detailed subject can use tens of gigabytes of memory. See [runtime and memory](#runtime-and-memory) before a large run.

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
  --save-checkpoints checkpoints/preview-01
```

Open `preview.glb` in a GLB viewer or Blender. Keep the checkpoint directory:
it lets you change simplification and texture-map resolution after a successful
run without paying for inference again. Four-step runs are useful for checking
the pipeline, but were too destructive to use as a visual quality baseline.

See [After your first TRELLIS preview](docs/after-your-first-preview.md) for side-by-side examples of when to try another seed, keep more triangles, or rebake the texture. It also shows how to check whether a hole was present before cleanup.

### Rebuild a surface from a saved preview

Try the same shape and materials at a smaller budget. Give each export its own filename.

```bash
python generate.py --resume checkpoints/preview-01 --output small.glb \
  --target-faces 15000 --texture-size 512
```

Rebuild exports an opaque, single-sided surface. Inspect thin parts, deep openings and grooves from more than one angle. If a gap closes or a groove disappears, [compare the two finishes](docs/after-your-first-preview.md#rebuild-at-the-same-target) or [adjust projection](docs/original-metal-remeshing.md).

## Web interface

`python app.py` ([install and start](#in-your-browser)) runs `generate.py` for new models. **Preview** uses the eight-step recipe above and **Detailed** uses the 768 recipe below. Both start with Rebuild. Follow the stages and log, orbit the result and download the GLB. Check the actual triangle count beside the requested target.

**Refinish** reuses a saved run’s raw mesh and material predictions. Pick a target, a texture size and a method. Rebuild starts at zero projection. It runs `python -m trellmlx.finishing`, shows progress in the log and writes a GLB. It uses the original checkpoints without writing a second set. For new intermediate checkpoints, use `generate.py --resume` with `--save-checkpoints` and a fresh directory. **Direct** exposes the older cleanup controls. For new generations you can find it under **Settings → Surface**.

Runs go one at a time, each in its own process. **Stop** ends the active process. New generations keep their input, exact command, log, checkpoints and GLB in `runs/<time>-<name>/` so you can repeat them from a terminal. If the app is closed with Ctrl-C, the run in progress stops with it. If the app is killed outright, that run carries on by itself and keeps the runs folder; the app will not start there again until it ends.

**Download missing weights** runs the `hf download` commands above for whatever is not there yet, one run per repository, in the same queue and with the same log. The page moves on to the next as each finishes, and **Stop downloading** ends them all. Pressing the button again fetches what is still missing. It uses the login `hf` already has; the page never asks for a token. Without access to DINOv3 that one download fails and the other weights still arrive: request access, run `hf auth login`, and press the button again. Generating becomes possible as soon as the files are there, with no reload.

`python app.py --help` lists the options. The page is served to this Mac only and is never given a public share link. `--host 0.0.0.0` makes it reachable by anyone on your network, with no password: they can start runs, read everything in the runs folder and point **Refinish** at folders on this Mac.

## More detail, then cheaper iteration

For a detailed 768 cascade with 4K texture maps:

```bash
PYTHONPATH=. python generate.py \
  --image your_image.png --output detailed.glb \
  --seed 42 --resolution 768 --steps 12 \
  --target-faces 500000 --texture-size 4096 \
  --save-checkpoints checkpoints/detail-01
```

Then try a smaller export from the **same saved raw mesh and appearance**:

```bash
PYTHONPATH=. python generate.py \
  --resume checkpoints/detail-01 --output detailed-200k.glb \
  --target-faces 200000 --texture-size 4096 \
  --save-checkpoints checkpoints/detail-200k
```

Use a completed checkpoint set containing raw mesh **and decoded texture
attributes**. A directory with only conditioning or sparse coordinates is not
a supported finishing resume: `--resume` stops there with an error and never
starts a new generation. Keep each run's outputs in a separate directory.

With no overrides the CLI requests a 1024 cascade, 12 steps, a 200K face target, 1K maps and Rebuild. The token budget can reduce effective cascade resolution. Check `python generate.py --help` for details.

### Which control changes what?

| Control | What it buys |
|---|---|
| `--no-cascade` | Single-pass 512 generation; useful for previewing an input or seed. |
| `--resolution 768` / `1024` | Higher-resolution cascade geometry and appearance. More inference work and memory. |
| `--steps` | Sampling work per stage. Start at 8 for previews; the detailed recipe uses 12. |
| `--target-faces` | Detail retained during simplification. Increasing it does not rerun or improve inference. |
| `--texture-size` | Baked atlas resolution. 4K maps can improve surface appearance, but cannot restore deleted geometry. |
| `--finish rebuild` | Default. Reconstruct a shell, reduce it and rebake materials from the original. |
| `--finish direct` | Work on the decoded mesh. Useful for comparing small openings or running an older recipe. |
| `--save-checkpoints` / `--resume` | Save inference products and reuse them for finishing experiments. |

Parallel edge collapses can undershoot the target. On Direct, filling can also add substantial geometry. For compatibility, a zero face target, direct cleanup flags such as `--simplify-first` or `--no-hole-fill`, a non-auto UV choice or CPU baking select Direct when the method is omitted. Remove those overrides to use Rebuild. Explicitly requesting Rebuild alongside them gives an error.

## Runtime and memory

The [warrior Preview](docs/after-your-first-preview.md#what-changes-in-preview) took **5m18s** from a background-removed image to a textured GLB on an M4 Max with 128 GB of unified memory. Peak process footprint was **44.3 GiB** and peak resident size was **16.1 GiB**. These are different measurements. This 512 prediction started with 12 million triangles. The final 100K target controls export detail, so lowering it alone may do little for peak memory.

On an M4 Max, a 512 warrior from an RGBA image to a textured GLB took **8m45s** with Rebuild at 12 steps, seed 80301, no cascade, a 200K target and 1K maps. It exported 198,543 triangles. An earlier build of the weighted finisher took **1m08s** to finish saved predictions and exported 197,951 triangles. The two runs used different MLX versions. Times include process startup and exclude queueing. They are single observations.

With predictions already saved, the 768 warrior took **3m27s** to finish at a 500K target with 4K maps (496,068 triangles). A 1024 sneaker took **1m08s** at a 200K target with 1K maps (190,378 triangles). These timings exclude inference. Object complexity matters as well as resolution.

In a separate comparison of the reduction step on the same 6.73M-triangle shell, the earlier reducer took 32.5s at 200K and visibility weighting took 53.7s. At 500K it took 30–31s and 50–52s respectively. This measures reduction alone, with the native libraries cached. See [the details at each budget](docs/after-your-first-preview.md#how-low-can-you-go).

The following measurements used earlier finishing paths. Treat them as historical examples. Total time and peak memory depend on the object, resolution, thermal state and other workloads.

| Machine and case | Scope | Measured time |
|---|---|---:|
| M4 Max, mechanical object, 512 / 8 steps / 100K / 512 maps | Full generation, historical preview matrix | ~3m07s |
| M4 Max, textured shoe, cascade | Full generation, historical reference run | ~8m36s |
| M2 Pro, 16 GB, textured shoe, cascade | Full generation; 6.75 GB peak RSS | 21m05s |
| M4 Max, saved warrior 768 / 1M / 4K, no fill | Finishing only, surface-preservation experiment | 3m49s |
| M4 Max, saved bear 512 / 200K / 1K, no fill | Finishing only, surface-preservation experiment | 37s |

The historical 16 GB result used a different finish. We haven't measured the new default on a 16 GB Mac. A separate 768 warrior generation reached **63.8 GiB peak process footprint**. Run one heavy GPU job at a time. [Benchmark details and limits](docs/validation.md).

Experimental `--quantize 4` reduces flow-model weight memory by about 6.4×.
It did **not** speed up the measured M2 Pro flow-stage benchmark.
[Quantization measurements and rerun command](docs/validation.md#quantization-experimental).

## What changed in mesh quality

Rebuild scores the shell from 26 directions. Edges on visible surfaces cost more to collapse. At low face counts it also checks for thin spans with two distinct ends. This can preserve a handle or a wire even when it occupies very few pixels. Deep recesses get less protection, so inspect the inside of a vessel before committing to a small budget.

The older Direct route keeps the [surface-preservation fix](docs/validation.md#surface-preservation) for beard and fur fragments. [Compare both routes on one saved warrior](docs/after-your-first-preview.md#rebuild-at-the-same-target).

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
