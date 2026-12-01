Note from Roberto: This was pretty quickly thrown together with Claude and I, hadnt been expecting as much attention as it got on twitter. I provided some procedural clouds in the repo but it really will look better with .vdb files, though you will need Blender downloaded for that. Have fun! feel free to modify just maybe throw me a cite if you build on it.

# Neural volumetric clouds

A from-scratch reimplementation of Charles Grassi's
[*Neural Shaders, Explained With Clouds*](https://charlesgrassi.dev/blog/neural-volumetric-clouds/), extended in a
few places. A volumetric ray marcher renders a cloud. At every step, a tiny neural network (two hidden layers of 16)
predicts how much sun, sky and ground light the point scatters toward the camera. It reads a handful of mip-mapped
density lookups around the point and toward the sun. The network is trained on a path tracer and renders in real
time in a browser.

The author's renderer, path tracer and weights are not public. Everything here (path tracer, data generation,
training, CUDA renderer and WebGL viewer) is written from the article's description.

![Neural render vs path-traced reference](docs/hero_neural_vs_pathtraced.jpg)

What's here:

* **Path tracer and training pipeline:** numba-CUDA and PyTorch. Bakes a procedural cloud, path-traces training
  targets, trains the network and renders comparisons.
* **Interactive WebGL viewer** (`viewer/`). It runs the network in a fragment shader, and you can sculpt the cloud
  with a brush while it renders. It also loads clouds converted from OpenVDB files and renders fly-around movies.
* **Trained networks** in `weights/`, so the viewer and renderer work without retraining.
* **Optional comparison** with [MRPNN](https://github.com/What-a-stupid-username/MRPNN) (Hu et al., SIGGRAPH 2023).

## Requirements

* An NVIDIA GPU with a CUDA toolkit that numba can find, and Python 3.10+.
* `pip install -r requirements.txt`. Install the CUDA build of PyTorch from pytorch.org.
* For OpenVDB conversion and movie encoding: [Blender](https://www.blender.org/) 4.x. Its bundled Python provides
  `openvdb`, and its sequencer provides FFmpeg.

The viewer alone needs only a WebGL2 browser and a static file server.

## Quick start: the viewer

```
python -m http.server 8765 --directory viewer
```

Open http://localhost:8765. The page bakes the cloud on the GPU, then ray-marches it with the network.

* **Sculpt panel (left):**
  * Brush tool: left-drag adds or carves soft spheres. Hold Ctrl or press X to switch between add and carve, and use
    `[` `]` to resize. Undo and redo work per stroke.
  * Shape presets (Cumulus, Tower, Clay ball), with erosion, body, anvil and lobe controls.
  * An optional picker for converted OpenVDB clouds (see below).
  * Bake resolution: 3.125 m or 6.25 m.
  * Shape JSON export.
* **View panel (right):**
  * Method: our network, the dark-weighted variant, or MRPNN when it is installed.
  * Sky and ground light on or off (off is sun only, on black).
  * Debug views of each network input and output.
  * Sun direction, camera presets, resolution, step size and exposure.
* **Controls:** drag to orbit, Shift- or right-drag to pan, scroll to zoom, WASDQE to fly.

The viewer reads `viewer/weights.json`, which `export_viewer.py` writes from the trained networks.

## Pipeline

| step | file | what it does |
|---|---|---|
| shape | `cloud.py` | The article's `Sample(p)` signed distance field: welded spheres, wind shear, an anvil, a flat base and fBm erosion, plus brush strokes. Baked to a 640×384×512 grid of 3.125 m voxels with a 7-level mip pyramid. |
| truth | `kernels.py` | Delta-tracking path tracer. Henyey–Greenstein phase with g = 0.8, albedo 0.99, extinction 0.08 /m. Sun next-event estimation uses ratio tracking. Lighting is a sun plus two environment bands: sky above the horizon, ground below. |
| inputs | `kernels.descriptor` | The 14 network inputs, described below. |
| data | `gen_multi.py` (`gen_data.py`) | Camera-like rays find first-collision points, and each point is path-traced with 1024 paths that record sun, sky and ground light separately. `gen_multi.py` combines the cumulus with 40 random scenes (`scenes.py`), some with detached balls and walls of cloud. |
| net | `train.py` | 14→16→16→3 with squared-ReLU activations, standardised inputs and squared outputs. Outputs are multiply scattered sunlight, sky light and ground light. Squared-error loss, each output scaled by its mean. Training runs as a CUDA graph: 60k steps take about 8 s on an RTX 5090. |
| render | `render.py` | The article's ray-march loop with the network as `ShadeSample`, as hand-written multiply-adds in a CUDA kernel. Also renders path-traced references, debug views and a sun-angle sweep. |
| viewer | `export_viewer.py`, `viewer/index.html` | Writes the networks, lighting and presets to `viewer/weights.json`. The page is a single self-contained HTML file. |

### Running it

About 10 minutes on an RTX 5090. `gen_data.py` is the single-cloud alternative to `gen_multi.py`:

```
python gen_multi.py        # training data: cumulus + 40 random scenes, 1024 paths per sample
python train.py 60000      # writes out/weights.npy and out/weights_meta.json
python render.py           # neural and path-traced renders, comparisons, debug views, sun sweep -> out/
python render_solid.py     # clay render of the shape
python diagram.py          # descriptor figure on a slice of the cloud
python export_viewer.py    # viewer/weights.json
```

Scripts load `out/weights.npy` when it exists and fall back to the shipped `weights/weights.npy`. So `render.py`
and the other renderers work straight after cloning. To try a new shape against the network, path-traced side by
side:

```
python try_new_cloud.py tower            # a preset from cloud.py
python try_new_cloud.py shape.json       # a shape exported from the viewer ("Copy shape")
python try_new_cloud.py vdb:<name>       # a converted OpenVDB cloud
```

## Network inputs

Each input is a mean density, read as a single mip lookup at level log2(radius / voxel). Radii are in metres, so the
inputs mean the same thing at any bake resolution.

| inputs | what |
|---|---|
| 0–5 | Mean density around the point, at radii 6, 12, 24, 48, 96 and 192 m. |
| 6–11 | The same six regions, centred at p + sun · 1.5 r. Together they tile the ray toward the sun from 6 to 384 m. |
| 12 | cos(view, sun). |
| 13 | Optical depth along the ray to the sun: 48 thin point samples at mip 0, out to 1536 m, spaced densely near the point. |

Regions of 48 m and larger are read with a cubic B-spline built from 8 trilinear taps. Plain trilinear filtering of
100–200 m texels creases along the texel grid. The bake box is padded so the coarsest mip's edge texels are empty,
which makes CUDA (zero outside the box) and WebGL (clamp to edge) agree.

## Shipped networks (`weights/`)

| file | what |
|---|---|
| `weights.npy`, `weights_meta.json` | The default network: 14 inputs, the shadow gate below, plain loss, trained on the multi-scene data. Also embedded in `viewer/weights.json`. |
| `weights_dark.npy`, `weights_dark_meta.json` | The same, trained with a loss that weights dark samples more (`DARK_C=0.3 DARK_REF=net DARK_CH=0`). Shadowed regions come out darker, closer to the path tracer, at some cost in bright back-lit sunlight. It is the viewer's "Ours · dark-weighted" method. |

Each `.npy` is a flat float32 array: input mean and scale, the three layers' weights and biases, and output clamps.
The `_meta.json` records the training settings the renderers need: input count, sun-march length and gate strength.

## Differences from the article

The article publishes the ray-march loop, the 13 inputs and the network shape, but not the body of `ShadeSample`,
the weights or the training setup. Where it leaves a choice open, this repository picks one, as follows.

* **A 14th input.** The network also gets the optical depth to the sun, so it is 14→16→16→3 rather than
  13→16→16→3. The renderer computes this value anyway for the exact first bounce, so it adds no texture reads.
  `NINPUTS=13 python train.py` trains the article's 13-input version.
* **The first bounce of sunlight is computed exactly.** It is albedo × phase × exp(−optical depth), and the network
  predicts only sunlight that has scattered more than once. In the article, the network predicts all sunlight. The
  article itself suggests this split. It removes a dark contour just inside back-lit silhouettes and reduces error
  when looking into the sun.
* **A shadow gate for separate pieces of cloud.** The network learns diffuse light from the cloud around each
  point, so it can't see a separate cloud shading that point from far away.
  * While marching toward the sun, the renderer also adds up τ_ext: optical depth met only after the ray has
    crossed at least 60 m of clear air. That is, cloud that isn't the point's own cloud.
  * The network's multiply scattered sunlight is multiplied by 1 / (1 + k·τ_ext). This is the two-stream estimate
    of how much diffuse light passes through a slab, which falls off more gently than exp(−τ).
  * k is learned during training: 0.13 for the default network, close to the two-stream value of 0.15.
  * Direct light, sky light and ground light are unaffected.
* **Cost per step.** The article quotes 12 independent texture reads plus 512 multiply-adds per step. Here a step
  costs about 100 reads: the 48-sample sun march and the 8-tap cubic B-spline lookups for the large regions, plus
  528 multiply-adds.
* **Training data.** The data is a cumulus plus 40 random scenes, some with detached balls and walls of cloud, with
  1024 paths per sample. Half of the sun directions are chosen so one piece shades another.
* **Choices the article leaves open:**
  * the sun probes sit at 1.5 × their radius toward the sun;
  * radii map to mip levels by log2(r / voxel), with interpolation between levels;
  * outputs are radiance per unit of sun irradiance, sky radiance or ground radiance;
  * squared-error loss, each output scaled by its dataset mean.
* **Physics and assets.** The constants, light colours and the cloud are this repository's own. The default cloud
  resembles the article's but is not the same asset.
* **No analytic baseline.** The article's multiple-scattering "octaves" baseline is not implemented.
* **Rendering.** It uses float32 throughout. The viewer averages up to 64 jittered frames (progressive
  accumulation), and the step size is a setting (5 m by default).

## Results

Neural ÷ path-traced energy (2048 spp reference) as the sun moves from behind the camera (0°) to behind the cloud
(180°), with pixel RMSE (`render.py` → `out/sweep.txt`):

```
sun angle   neural/reference energy   rmse
    0 deg   1.053                     0.1786
   15 deg   1.046                     0.1778
   30 deg   1.038                     0.1711
   45 deg   1.032                     0.1643
   60 deg   1.035                     0.1588
   75 deg   1.046                     0.1515
   90 deg   1.057                     0.1418
  105 deg   1.049                     0.1300
  120 deg   1.011                     0.1165
  135 deg   0.991                     0.1151
  150 deg   0.980                     0.1194
  165 deg   0.982                     0.1415
  180 deg   0.989                     0.1469
```

![Back-lit: path traced vs neural](docs/compare_back.jpg)

![Side-lit: path traced vs neural](docs/compare_side.jpg)

Sky and ground light are the network's weakest outputs, as in the article. The inputs carry no "up" direction
except through the sun direction.

## Loading OpenVDB clouds

No `.vdb` files are included. Use your own, or public sets such as the
[Walt Disney Animation Studios cloud](https://disneyanimation.com/resources/clouds/) (CC BY-SA 3.0). Conversion runs
in Blender's Python, which bundles OpenVDB:

```
"<blender>/4.x/python/bin/python.exe" vdb_info.py <folder or files>          # list grids, voxel sizes, bounds
"<blender>/4.x/python/bin/python.exe" vdb_convert.py cloud.vdb --name mycloud
"<blender>/4.x/python/bin/python.exe" vdb_batch.py <folder>                  # convert every recognised file
```

`vdb_convert.py` reads the `density` grid and:
1. scales the cloud to `--width` metres across (default 1300), keeping it inside the bake box;
2. centres it, with its base at y = 10 m;
3. block-averages the source to about 3.125 m, then resamples it trilinearly;
4. divides density by the 99th percentile of non-zero voxels (`--norm`) and clips at 1;
5. optionally blurs it (`--soften`).

For very wide grids, such as storm-cell fields tens of kilometres across, `--crop auto` keeps a box-shaped window
centred on the cloudiest region. Cut faces fade out over the window's outer 8%.

It writes two files:
* `out/vdb/<name>.npz`, for the path tracer and renderers: `Scene(volume=name)`, `try_new_cloud.py vdb:<name>`;
* `viewer/volumes/<name>.png` plus an entry in `viewer/volumes/index.json`. The PNG is a lossless greyscale atlas of
  z-slices (`vol_png.py`).

`vdb_batch.py` recognises a few common layouts:
* the Disney cloud;
* folders of `cloud-*.vdb` or `cloud_*.vdb` files;
* time sequences of the form `<Seq>/fNNN/<Seq>.fNNN.quarter.vdb`. Each is converted with one crop window and scale
  for every frame, plus the whole last frame.

In the viewer, converted clouds appear under **Start from**, grouped by collection:
* A loaded cloud becomes the base of the bake. It is turned back into a signed distance field, so the brush can add
  to it and carve it.
* A **Density** slider (×0.25 to ×16) scales it before the bake.
* Time sequences get a **Frame** slider and a **Play** button.

The network was trained on clouds that are solid density 1 inside. It renders hard-edged clouds well and clouds with
soft interiors somewhat too dark:

| cloud | energy vs path tracer | RMSE |
|---|---|---|
| nearly solid, hard edges | 0.93–0.99 | 0.13–0.17 |
| Disney cloud (median density 0.5) | 0.83–0.92 | 0.17–0.22 |

## Movies (`movie/`)

Fly-around movies are rendered by the viewer itself, then encoded by Blender:

1. `python movie/frame_server.py` serves `viewer/` on port 8766 and saves uploaded frames to `out/movie/<run>/`.
2. Open http://localhost:8766, paste `movie/render_movie.js` into the browser console, and call:
   ```js
   renderMovie({ run: "clouds", spp: 64, clouds: ["<volume>", ...] })
   ```
   * Each cloud gets 5 s at 30 fps, with sky light for the first half and sun only for the second.
   * The camera and sun orbit in opposite directions; `camRev` and `sunRev` set the seconds per revolution.
   * `dist` and `camEl` set the framing.
   * Frames are 1920×1080, accumulated with `cloudViewer.pump`, so rendering continues while the tab is hidden.
3. `blender -b -P movie/encode.py -- out/movie/<run> out.mp4 30` encodes H.264.

## Comparison with MRPNN (optional)

[MRPNN](https://github.com/What-a-stupid-username/MRPNN) (Hu et al., SIGGRAPH 2023) is a neural cloud renderer for
sunlight. Its sources and weights are GPL-3.0 and aren't bundled. Two files here derive from it and are GPL-3.0
themselves: `viewer/mrpnn.js`, the viewer's WebGL port, and `mrpnn/bench_mrpnn.cu`, the benchmark harness. To set it
up:

```
git clone https://github.com/What-a-stupid-username/MRPNN mrpnn/upstream
mrpnn\build.bat                          # CUDA 11.8 + MSVC 2019 (it uses texture references, removed in CUDA 12)
python eval_inputs.py                    # caches the path-traced references
python mrpnn/compare_mrpnn.py            # out/diag/mrpnn/compare.png, results.json
mrpnn\bench_mrpnn.exe lut 0.8 out/diag/mrpnn/hglut_0.8.bin
python mrpnn/export_mrpnn.py             # viewer/mrpnn.json: enables the MRPNN method in the viewer
```

`build.bat` expects Visual Studio 2019 Build Tools and CUDA 11.8 in their default locations. It compiles for sm_86
with PTX, so newer GPUs JIT-compile it. `mrpnn/bench_mrpnn.cu` runs their `NNPredict` on our camera rays. Our cloud
maps into their unit cube at 3.125 m per voxel, and their own path tracer matches ours to 0.1%.

Sun only, relative RMSE against our path tracer (energy in brackets; MRPNN accumulated over 1024 frames):

| view | ours | MRPNN |
|---|---|---|
| cumulus front-lit | 0.163 (1.07) | **0.112** (1.03) |
| cumulus sun 90° | 0.263 (1.11) | **0.232** (1.15) |
| cumulus sun 150–180° | **0.28** (1.02–1.03) | 0.30–0.32 (1.19–1.22) |
| cumulus back-lit rim | **0.500** (1.20) | 0.718 (1.55) |
| tower hero / back-lit | **0.288 / 0.255** | 0.323 / 0.266 |
| tower into-sun | **0.277** (1.00) | 0.403 (1.30) |

On an RTX 5090, our full march takes 19–37 ms per converged-quality frame. MRPNN takes about 1.2 ms per frame, but
each frame is one noisy sample per pixel and needs hundreds of frames to converge on back-lit views. MRPNN handles
the sun only. The viewer's MRPNN mode adds sky and ground light the way their renderer handles an environment map:
each frame is lit either by the sun or by one random environment direction.

The MRPNN method appears in the viewer only when both `viewer/mrpnn.js` and `viewer/mrpnn.json` are present. Delete
`mrpnn.js` for a viewer that is MIT throughout.

## Other scripts

| script | what |
|---|---|
| `eval_inputs.py` | Scores networks on a fixed set of views (cumulus sun sweep, back-lit rim, tower, a sculpted shape in `shapes/`, a wall case) against cached 1024 spp references. Set `VARIANTS="label=name,..."` to compare several. |
| `eval_quick.py` | Quick energy and RMSE check of the current network. |
| `diagnose_*.py` | Focused checks: back-lit rims (`diagnose_rim.py`), the underside (`diagnose_below.py`), single-scatter accuracy (`diagnose_ss.py`), far shadows (`diagnose_far_shadow.py`), a wall behind the cloud (`diagnose_wall.py`), per-output images (`diagnose_components.py`), looking into the sun (`diagnose_into_sun.py`). |
| `bench_train.py` | Training speed: CUDA graph vs plain loop. |
| `mrpnn/error_by_brightness.py`, `mrpnn/convergence.py`, `mrpnn/validate_webgl.py` | Error by pixel brightness, MRPNN convergence, and the WebGL MRPNN port checked against CUDA. |
| `mrpnn/dark_loss_images.py` | Back-lit images from networks trained with different dark weightings. It needs those variants trained first with `SAVE_AS`. |

`train.py` options (environment variables):
* `NINPUTS=13`: the article's inputs.
* `DARK_C=c`: weight each sample by 1 / (reference + c · mean). With `DARK_REF=net`, the reference is a first
  network's prediction; `DARK_CH` picks which outputs are weighted.
* `SAVE_AS=name`: writes to `out/diag/tau/<name>` instead of replacing the current network.

## Layout

```
cloud.py kernels.py common.py scenes.py      shape, CUDA kernels, shared setup, random training scenes
gen_data.py gen_multi.py train.py            data and training
render.py render_solid.py diagram.py         renders and figures
try_new_cloud.py eval_*.py diagnose_*.py     evaluation
export_viewer.py viewer/                     the WebGL viewer (viewer/mrpnn.js: optional MRPNN method, GPL-3.0)
vdb_*.py vol_png.py                          OpenVDB conversion
movie/                                       movie rendering and encoding
mrpnn/                                       MRPNN comparison harness (MRPNN itself is cloned into mrpnn/upstream)
weights/                                     trained networks
shapes/                                      a sculpted test shape used by eval_inputs.py
docs/                                        README images
LICENSES/                                    the GPL-3.0 text for the MRPNN-derived files
out/                                         generated (not tracked)
```

## Credits and licence

* Method: Charles Grassi,
  [*Neural Shaders, Explained With Clouds*](https://charlesgrassi.dev/blog/neural-volumetric-clouds/). This is an
  independent reimplementation, not affiliated with the author.
* Related work: Kallweit et al., *Deep Scattering: Rendering Atmospheric Clouds with Radiance-Predicting Neural
  Networks* (SIGGRAPH Asia 2017).
* MRPNN: Hu et al., SIGGRAPH 2023, GPL-3.0. Its sources and weights are not included. The viewer loads the weights
  from `viewer/mrpnn.json`, which you generate yourself.
* OpenVDB data is not included. Check each dataset's licence before sharing converted volumes or renders of them.

The code in this repository is released under the MIT licence (`LICENSE`), except for two files derived from MRPNN,
which are GPL-3.0 (`LICENSES/GPL-3.0.txt`):
* `viewer/mrpnn.js`: the WebGL port of the MRPNN renderer;
* `mrpnn/bench_mrpnn.cu`: the benchmark harness compiled with MRPNN's sources.
