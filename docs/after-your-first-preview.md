# After your first TRELLIS preview

Orbit the model once at the distance you plan to use it. Pick one detail that has to work from that view. For a character it might be the eyes. For a furnace it might be the open door and the space behind it. That choice tells you what to spend the next run on.

| What you see | First thing to try |
| --- | --- |
| The pose, proportions or opening are wrong | [Try another seed at 512](#choose-a-shape). |
| The shape works, but curves break into facets | [Export more faces from the same checkpoints](#keep-more-of-the-surface). |
| The edges are smooth, but the painted detail looks soft | [Increase the texture size alone](#sharpen-the-surface). |
| You can see through an eye or a wall | [Find out where the gap appears](#check-a-hole). |

## Choose a shape

Run the [quick start](../README.md#quick-start) first. If the first result misses something important, keep the same image and change just the seed. Give the new run its own output and checkpoint directory. `--no-cascade` keeps this at 512.

```bash
PYTHONPATH=. python generate.py \
  --image your_image.png --output preview-43.glb \
  --seed 43 --steps 8 --no-cascade \
  --target-faces 100000 --texture-size 512 \
  --simplify-first --no-hole-fill --repair-exterior-surface \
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

## Keep more of the surface

<table>
<tr>
<td width="50%"><img src="../assets/examples/kiln-pipes-200k.png" alt="Kiln with faceted pipe bends and a buckled top rail at a 200,000 face target"></td>
<td width="50%"><img src="../assets/examples/kiln-pipes-500k.png" alt="The same kiln with rounder bends and a straighter top rail at a 500,000 face target"></td>
</tr>
<tr><td>200K target · 179,624 triangles</td><td>500K target · 485,111 triangles</td></tr>
</table>

Trace the top rail from left to right, then look at the row of pipe elbows. Both exports use the **same saved 768 mesh and appearance**, the same camera, 4K maps and hole filling off. Only the face target changed. The higher target keeps the bends rounder. The small valves under the pipes still look ragged. If you can barely see those valves in your shot, the smaller export may be enough.

To make that comparison yourself, run this after creating the [detailed checkpoint](../README.md#more-detail-then-cheaper-iteration). Both exports reuse `mesh_raw.npz` and `texture.npz`. The target is approximate because cleanup can remove more triangles.

```bash
for faces in 200000 500000; do
  PYTHONPATH=. python generate.py \
    --resume checkpoints/detail-01 --output "mesh-${faces}.glb" \
    --target-faces "$faces" --texture-size 4096 \
    --simplify-first --no-hole-fill --repair-exterior-surface \
    --save-checkpoints "checkpoints/mesh-${faces}"
done
```

## Sharpen the surface

If lettering, grain or brick lines blur while the outline stays crisp, repeat the export at a fixed face target and change only `--texture-size`. Try 1024 and 4096. In the [eight-step test](validation.md#preview-measurements), both the 512 and 4096 maps covered the same 107,216 triangles. The file grew from about 6 MB to 35 MB. A larger map can show finer color and roughness detail already present in the prediction. It cannot add a missing pipe.

## Check a hole

1. **Orbit with a bright background.** If the background shows through, switch to solid shading and try double-sided display. A face that reappears from the other side suggests an orientation issue. `--repair-exterior-surface` handles a dominant inverted exterior sheet.
2. **Compare exports from the same checkpoint.** Keep filling off and raise the face target. If the gap closes, you can keep the prediction and change the export. If the gap survives, check the raw mesh before blaming the model.
3. **Distinguish a patch from a new prediction.** For a small unwanted opening, repeat the export without `--no-hole-fill`. Inspect nearby intentional openings too. Filling adds triangles and can [increase file size](validation.md#surface-preservation). For a missing feature in the raw shape, try a different seed or a view that shows it clearly.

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

The kiln comparison uses the local simplify-first path. The [experimental Metal remesher](original-metal-remeshing.md) rebuilds the surface, so treat that as a separate comparison.
