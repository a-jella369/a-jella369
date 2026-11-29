# RefGrade: reference image → real DaVinci Resolve nodes

Give RefGrade a reference image (a film still, a screenshot, a frame you like)
and pick your camera. It analyses your current frame against the reference
and builds an editable node tree on the clip:

| Node | Label   | What it holds |
|------|---------|---------------|
| 1    | CST     | Camera log → Rec.709 LUT for the camera you picked |
| 2    | Balance | ASC CDL primaries (slope / offset / power / saturation) fitted to the reference. You can adjust these wheels like any primary correction |
| 3    | Look    | A residual 3D LUT holding only what the CDL can't express: contrast curve shape, shadow/highlight split toning, hue shifts |

Node 3 is computed as "the target look with node 2 undone", so nodes 1 + 2 + 3
together reproduce the match exactly, and adjusting node 2 behaves like a
normal correction feeding into the look. A `Strength` slider sets how far
toward the reference it goes.

All of the matching code and camera transforms here are written from scratch,
with no third-party looks or LUTs. The camera LUTs come from the
manufacturers' published log curves and gamuts (via `colour-science`).

## How the match works

1. Both images are converted to Oklab (a perceptual colour space).
2. **Tone:** the brightness distribution of your frame is mapped onto the
   reference's with a smoothed, monotonic, slope-limited curve. This carries
   over the reference's contrast, crushed or lifted blacks, and highlight
   roll-off without banding.
3. **Colour:** it's split into shadows, mids and highlights (soft bands). In
   each band the colour cloud of your frame is moved onto the reference's with
   a linear optimal-transport map (Monge–Kantorovich). This carries over the
   tint, saturation and hue bias per tonal range, so teal shadows with orange
   highlights come through as they are.
4. Out-of-gamut results are rolled off smoothly (no seams), then an ASC CDL is
   least-squares-fitted for node 2 and the remainder is baked into node 3.

## Requirements

- DaVinci Resolve **18.5 or newer** (19 / 20 recommended). Free or Studio.
- **Python 3** installed on the system. Resolve uses it for scripting.
- `numpy` and `Pillow` for that Python (the installer does this).

## Install

Download this `refgrade` folder, then in a terminal:

```bash
cd refgrade
```

```bash
python3 install.py
```

On Windows use `py install.py`. On macOS, if it says it has no permission
for the LUT folder:

```bash
sudo python3 install.py --skip-pip
```

Then restart Resolve, or open **Project Settings → Color Management → Lookup
Tables → Update Lists**.

What gets installed:
- `RefGrade.py` → Resolve's `Fusion/Scripts/Color` folder
- camera LUTs → `<Resolve LUT folder>/RefGrade/Cameras`
- generated looks are saved in `<Resolve LUT folder>/RefGrade/Looks`

## Use

1. Go to the **Color** page and put the playhead on the clip.
2. Make sure the clip has **3 serial nodes**: press `Alt+S` (Windows) or
   `Option+S` (Mac) until there are 3. Tip: grab a still of an empty 3-node
   tree once and apply it to all clips.
3. **Workspace → Scripts → Color → RefGrade**
4. Pick the reference image and your camera, set the strength (start around
   70–80%), then click **Create Grade**.
5. Optional: tick **Apply to every clip** to put the same 3 nodes (camera LUT
   + CDL + look) on every clip in the timeline that has 3 nodes.

Each run also saves `<name>_full.cube`, the whole look in one LUT without the
CDL split, plus a `.json` with the CDL numbers, in the `Looks` folder.

## Without Resolve (offline)

```bash
python3 RefGrade.py --offline my_frame.png reference.jpg out_folder --strength 80
```

This writes `look_full.cube`, `look_residual.cube` and `cdl.json`.
`my_frame.png` should already be in Rec.709 (camera LUT applied).

## Things to check when you test it in Resolve

These are the parts I couldn't run here (no Resolve in the build environment):

- **Frame export includes the grade.** The script puts the camera LUT on node 1,
  then calls `ExportCurrentFrameAsStill`. If the status shows *"the frame still
  looks flat/log"*, the still was exported ungraded. Workaround: Grab Still →
  export it from the Gallery as PNG → paste the path into **Source frame**.
- **Window type.** Resolve's own UI is used when available. If your Resolve
  build hides it (some free versions), a basic Tk window opens instead.
- **CDL mapping.** Node 2's values are set through `SetCDL`. If node 2 looks
  different from the `_full.cube` result, compare against that file and tell me.
- **Node labels** (`CST`, `Balance`, `Look`) are only set if your Resolve
  version's API supports it. If not, they stay unlabelled.

## Troubleshooting

| Message | Fix |
|---|---|
| `needs numpy and Pillow` | Run `install.py` with the Python Resolve uses (Preferences → System → General shows it) |
| `Camera LUTs not found` | Run `install.py`, then **Update Lists** in Project Settings |
| `Resolve refused the camera LUT` | Same as above: Resolve hasn't scanned the LUT folder yet |
| `clip has 1 node(s)` | Add serial nodes until there are 3 |
| `Could not export the current frame` | Use the **Source frame** field (see above) |

## Development

```bash
pip install numpy pillow pytest colour-science
```

```bash
python -m pytest refgrade/tests -q
```

```bash
python refgrade/tools/build_camera_luts.py
```

The last command rebuilds the camera LUTs.
