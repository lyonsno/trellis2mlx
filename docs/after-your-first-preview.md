# After your first TRELLIS preview

Orbit the model once at the distance you plan to use it. Pick one detail that has to work from that view. For a character it might be the eyes. For a furnace it might be the open door and the space behind it. That choice tells you what to spend the next run on.

| What you see | First thing to try |
| --- | --- |
| The pose, proportions or opening are wrong | [Try another seed at 512](#choose-a-shape). |
| Curves look too angular and you can afford more triangles | [Export more faces from the same checkpoints](#keep-more-of-the-surface). |
| The raw mesh has detail that disappears during cleanup | [Compare Rebuild and Direct](#rebuild-at-the-same-target). |
| The edges are smooth, but the painted detail looks soft | [Increase the texture size alone](#sharpen-the-surface). |
| You can see through an eye or a wall | [Find out where the gap appears](#check-a-hole). |

## Choose a shape

Run the [quick start](../README.md#quick-start) first. If the first result misses something important, keep the same image and change just the seed. Give the new run its own output and checkpoint directory. `--no-cascade` keeps this at 512.

```bash
PYTHONPATH=. python generate.py \
  --image your_image.png --output preview-43.glb \
  --seed 43 --steps 8 --no-cascade \
  --target-faces 100000 --texture-size 512 \
  --save-checkpoints checkpoints/preview-43
```

<table>
<tr>
<td width="50%"><img src="../assets/examples/warrior-80301.png" alt="Warrior with an open mouth, a pale lantern and a beard that divides below the chin"></td>
<td width="50%"><img src="../assets/examples/warrior-80302.png" alt="Warrior with a closed mouth, a darker lantern frame and two more distinct beard braids"></td>
</tr>
<tr><td>Seed 80301 · 553,757 triangles</td><td>Seed 80302 · 372,298 triangles</td></tr>
</table>

Look at the mouth, the split in the beard and the frame around the lantern. These two earlier exports started with the same warrior image at 768, 12 steps and 4K textures. They illustrate the choice between two finished characters. The first had a separate texture bake and the triangle counts differ, so the seed alone may not explain every change.

If the subject works and you want finer geometry, try the [768 recipe](../README.md#more-detail-then-cheaper-iteration). The cascade samples again. Even with the same seed, a favorite detail can change. Keep the good 512 export until you have compared both. Reserve 1024 for a specific detail worth the [extra memory and time](../README.md#runtime-and-memory).

## What changes in Preview

Follow the wires from the lantern up to the glove. Then look at the rim of the helmet and the split in the moustache. The new Preview holds those curves with **80% fewer triangles** on this warrior.

![Left, Direct at 473,927 triangles with a fragmented glove and helmet. Right, Rebuild at 95,123 triangles with two lantern wires and a rounded moustache.](../assets/examples/warrior-preview-finishes.png)

Both runs used the same foreground image, seed 42, eight steps at 512, no cascade, a 100K target and 512-pixel maps. The saved raw mesh and texture predictions matched byte for byte. Direct used the earlier simplify-first recipe with exterior repair and no hole filling. Rebuild used zero projection. Each GLB is shown as exported under matching cameras and lights, with both sides visible on Direct and one side on Rebuild.

The target is approximate. Direct stopped well above it here. A repeat of Rebuild yielded 94,429 triangles. If a recessed detail gets softer, [compare the two finishes on the same checkpoints](#rebuild-at-the-same-target) before spending time on another prediction.

## How low can you go?

Try 15K for a distant character, 200K for a closer look and 500K if the camera gets close to fine details. Use the same saved prediction each time. In **Refinish**, leave **Rebuild** selected and change **Target faces**. Keep texture size fixed. Compare silhouettes first, then look at the actual prop or expression you need to read in the shot.

![Untextured details of the lantern, beard and cloak on the dense shell, earlier 29,976-triangle rebuild and new 13,877-triangle export.](../assets/examples/warrior-14k.png)

The right column uses **54% fewer triangles** than the middle one. Both lantern wires survive. The cloak has broader facets. See the [same small export with textures](../README.md).

![The same 512 warrior before reduction and with the earlier 500K, weighted 200K and weighted 500K reductions.](../assets/examples/warrior-budgets.png)

One 512 prediction, seed 80301, 12 steps, no cascade. The reference is the rebuilt shell before simplification. Each column has the same cameras, untextured shading and backface culling. The reduced meshes here are intermediate geometry before UVs. The two reduced columns of the lantern comparison above use geometry from finished GLBs.

At 198,380 triangles the visible depth of the face and coat was close to the earlier 492,304-triangle result. The hand was slightly less accurate. At 497,898 triangles the new version stayed closer to the shell in all three close-ups. These are results for this character. One of the lantern wires already stops short of the glove in the raw prediction. Reducing the shell can preserve that wire but cannot attach the missing end.

For a numerical check, we rendered the shell and each reduction from seven exterior angles at 768 × 768. We counted a pixel if the silhouette differed or the first visible surface moved by at least four cells of the 512 grid. We divided by the union of both silhouettes and took the median across views.

| Reducer | 200K target | 500K target |
| --- | ---: | ---: |
| Earlier rebuild | 3.78% | 1.86% |
| Visibility weighted | 1.96% | 0.68% |

This test measures what the exterior cameras see. Check cavities separately. In a bell kiln reduced to 7.5K, the exterior improved, but a cutaway showed a more angular floor inside the chamber.

## Keep more of the surface

<table>
<tr>
<td width="50%"><img src="../assets/examples/kiln-pipes-200k.png" alt="Kiln with faceted pipe bends and a buckled top rail at a 200,000 face target"></td>
<td width="50%"><img src="../assets/examples/kiln-pipes-500k.png" alt="The same kiln with rounder bends and a straighter top rail at a 500,000 face target"></td>
</tr>
<tr><td>200K target · 179,624 triangles</td><td>500K target · 485,111 triangles</td></tr>
</table>

These are earlier Direct exports. Trace the top rail from left to right, then look at the row of pipe elbows. Both exports use the **same saved 768 mesh and appearance**, the same camera, 4K maps and hole filling off. Only the face target changed. The higher target keeps the bends rounder. The small valves under the pipes still look ragged. If you can barely see those valves in your shot, the smaller export may be enough.

To repeat that Direct comparison, run this after creating the [detailed checkpoint](../README.md#more-detail-then-cheaper-iteration). Both exports reuse `mesh_raw.npz` and `texture.npz`. The target is approximate because cleanup can remove more triangles.

```bash
for faces in 200000 500000; do
  PYTHONPATH=. python generate.py \
    --resume checkpoints/detail-01 --output "mesh-${faces}.glb" \
    --target-faces "$faces" --texture-size 4096 \
    --finish direct --simplify-first --no-hole-fill --repair-exterior-surface \
    --save-checkpoints "checkpoints/mesh-${faces}"
done
```

## Rebuild at the same target

Look at the curve of the horns and the two ties in the beard. The left export lost those shapes even though it kept nearly twice as many triangles. On the right, an earlier version of the MLX and Metal finisher built a new surface around the original before reducing it. The two braids stay distinct, though the grooves in the fur are softer.

![Warrior with a faceted moustache and broken horn silhouettes on the left, and rounded braids and continuous horns on the right. The top row shows geometry and the bottom row shows the textured exports.](../assets/examples/warrior-rebuild.png)

Both exports used **one saved 512 prediction** (seed 80301, 12 steps, no cascade), a 200K target and 1024-pixel maps. The simplify-first export ended at 384,702 triangles and the rebuild at 195,023. Both views use backface culling. The target is approximate, so check the count in the exported file.

To compare the two finishes on your own [quick start](../README.md#quick-start) prediction, use the same checkpoint directory for both commands. These commands leave the preview intact and reuse its shape and appearance. Rebuild is now the default and weights visible detail. Expect counts to vary from this earlier example.

```bash
PYTHONPATH=. python generate.py \
  --resume checkpoints/preview-01 --output simplified-200k.glb \
  --target-faces 200000 --texture-size 1024 \
  --finish direct --simplify-first --no-hole-fill --repair-exterior-surface

python -m trellmlx.finishing checkpoints/preview-01 rebuilt-200k.glb \
  --target-faces 200000 --texture-size 1024 --project-back 0
```

Start at zero projection to keep the new shell smooth. Check narrow openings and neighboring parts for gaps that closed. If you need sharper grooves, try [projecting the shell toward the original](original-metal-remeshing.md#mlx-and-metal) with `--project-back 0.9` and a new output filename. Compare both models from the same angle, with backface culling enabled.

## Sharpen the surface

If lettering, grain or brick lines blur while the outline stays crisp, repeat the export at a fixed face target and change only `--texture-size`. Try 1024 and 4096. In the [eight-step test](validation.md#preview-measurements), both the 512 and 4096 maps covered the same 107,216 triangles. The file grew from about 6 MB to 35 MB. A larger map can show finer color and roughness detail already present in the prediction. It cannot add a missing pipe.

## Check a hole

1. **Orbit with a bright background.** If the background shows through, switch to solid shading and try double-sided display. A face that reappears from the other side suggests an orientation issue. On Direct, `--repair-exterior-surface` handles a dominant inverted exterior sheet.
2. **Compare exports from the same checkpoint.** Keep the method fixed and raise the face target. If the gap closes, you can keep the prediction and change the export. If the gap survives, check the raw mesh before blaming the model.
3. **Distinguish a patch from a new prediction.** On Direct, try filling a small opening by omitting `--no-hole-fill`. Inspect nearby intentional openings too. Filling adds triangles and can [increase file size](validation.md#surface-preservation). For a missing feature in the raw shape, try a different seed or a view that shows it clearly.

You can inspect the shape before simplification with the packages installed for the [quick start](../README.md#quick-start). Open `raw.ply` beside the finished GLB in a mesh viewer. The PLY has no material and may open in a different orientation.

```bash
python - <<'PY'
import numpy as np
import trimesh

with np.load('checkpoints/detail-01/mesh_raw.npz', allow_pickle=False) as m:
    mesh = trimesh.Trimesh(vertices=m['vertices'], faces=m['faces'], process=False)
    mesh.export('raw.ply')
PY
```
