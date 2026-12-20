<!--
  MEDIA GUIDE - every placeholder below is marked with  PLACE IMAGE  and names the file it expects
  inside docs/media/ . Drop the file in with that exact name and it shows up automatically.
-->

<div align="center">

<!-- PLACE IMAGE: docs/media/banner.png - a wide banner (e.g. 1600x400): the rig + a reconstructed model -->
<img src="docs/media/banner.png" alt="STEREO//SCAN banner" width="100%">

# STEREO//SCAN

### Stereo turntable 3D scanner: real-time reconstruction, every program version, any calibration

**Two USB webcams · one NEMA17 turntable · no laser, no structured light, no turntable calibration target**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](#installation)
[![Open3D](https://img.shields.io/badge/Open3D-0.18%2B-1f6feb)](#installation)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-555)](#installation)

[What's new](#-whats-new-in-v11) ·
[Results](#-results) ·
[Installation](#installation) ·
[Using the app](#-using-the-control-center) ·
[Calibration](#-calibration) ·
[How it works](#-how-it-works) ·
[Command line](#-command-line) ·
[Troubleshooting](#-troubleshooting) ·
[References](#-references)

</div>

---

## 📖 Overview

STEREO//SCAN turns two ordinary 640×480 webcams and a stepper-motor turntable into a complete
3D scanner. Put an object on the plate, press **START SCAN**, and watch the model build itself in
the browser while the plate turns. A full-quality, coloured, watertight mesh is ready to measure
and export as **STL, STEP, GLB, 3MF, PLY or OBJ**.

Everything is reproducible: every reconstruction gets its own folder, can be made with **any
delivered program version (v1 ... v11)** and **any of your calibrations**, and two results can be
**compared side by side**. Without cameras connected, everything that works on saved pictures
(calibration review and solve, reconstruction, replay, comparison) stays available.

<!-- PLACE IMAGE: docs/media/control_center.png - the control center with a model and the results list -->
<p align="center"><img src="docs/media/control_center.png" alt="Control center" width="90%"></p>

---

## 🆕 What's new in v11

| Area | What changed | Why |
|---|---|---|
| **Soft left camera** | The blur of each camera is **measured** on the calibration chessboards (ISO 12233 slanted-edge method). The softer camera is sharpened by exactly its extra blur with a **Wiener filter**; both cameras are **white-balanced** on the backdrop | your left camera: blur σ 1.22 px vs 0.60 px on the right. After deblurring: 0.74 px. Outlines of the two cameras agree better (hole punch 0.835 → 0.856, spool 0.777 → 0.793) and textures are sharper |
| **See-through openings** | Gaps, handles and slots are kept open, but only where several views, **both cameras of each view**, look through the same place; one-sided openings need extra support; a print or a label that looks like the wall is kept closed | the hole punch's gap under the lever was filled with a "white surface" by v7-v10. A spool's centre hole is now open, its white label stays solid |
| **Plate position** | A wrong `scene.plate_center_px` can no longer ruin a scan: the axis search also starts from where the object stands in the pictures and keeps the best; configured / detected plate heights are checked against the model's own base | with the plate position saved in your settings, the multimeter and the punch failed (`AXIS_NOT_FOUND`) - now they reconstruct normally |
| **Settings that spoil scans** | The object distance is measured from every scan's outlines; a `depth_range_mm` that does not contain it is corrected for that scan. The app's **SETTINGS CHECK** (PARAMETERS tab) lists risky values in `config.yaml` (shadow suppression off, huge volume, wrong distance range) with one-click recommended values. Saving list values from the app no longer breaks a `config.yaml` written with block-style lists | your settings file had `depth_range_mm: [230, 400]` (object at ~500 mm), shadow suppression off and a 500 mm volume: punch 110 × 136 × 94 mm in 203 s → after the check 105 × 132 × 88 mm in 100 s |
| **Calibration** | The softer camera's corners of near boards are found on the deblurred picture; every pair is checked in 3D; per-camera blur is stored with the calibration | held-out test on your 95 pairs: **-11 % 3D error at scanning distance** (0.444 → 0.396 mm); board squares measured 23 mm ± 0.03 mm |
| **Many calibrations** | `data/calibrations/<name>/` - create, duplicate, rename, remove (recoverable), choose the active one, choose one **per scan** | a scan keeps using the calibration of its rig |
| **All versions in the app** | v1-v10 are bundled; any version reconstructs any scan with any calibration; results never overwrite each other; **COMPARE** shows two results side by side with a dimension table | go back to any earlier behaviour at any time and see the difference |
| **No cameras?** | The app detects them; camera steps open the saved pictures instead: picture browser with corners, **rectified check**, camera check (sharpness / brightness / blur), exclude / restore pairs, solve | calibrate and check on another computer, or with the cameras unplugged |
| **Replay** | both camera pictures are shown next to the live model | see what the engine sees |
| **Simulation removed** | the CoppeliaSim digital twin and everything around it is gone | a practical, real-world tool only |

---

## 📊 Results

All numbers were **measured** on your real scans; each was reconstructed twice with identical
results (v11 is fully reproducible: the turntable axis is measured from every scan's own pictures).

| Scan | Calibration | v7 | v10 | **v11** |
|---|---|---|---|---|
| Hole punch (smth03, 36 views) | rig_dec19 | 106 × 134 × 86 mm, gap filled | 105 × 132 × 93 mm, gap filled, 7 mm of plate | **106 × 133 × 85.5 mm, gap under the lever open** |
| Filament spool (abs01) | rig_dec19 | 110 × 217 × 198 mm, wall pieces | 96 × 204 × 198 mm, centre closed | **95 × 205 × 196 mm, centre hole open, label kept** |
| Multimeter (avo02, light changed during the scan) | rig_dec19 | failed (axis not found) | 148 × 100 × 130 mm | **148 × 100 × 131.5 mm** |
| Round cup (cup01): out-of-roundness | rig_dec16 | 0.44 mm | 0.27 mm | **0.27 mm** |
| Carton box (cup03): squareness | rig_dec16 | 0.977 | 0.977 | **0.977** |
| Punch / multimeter / spool with **your** saved plate position | rig_dec19 | - | - | **all three reconstruct** (others: `AXIS_NOT_FOUND`) |

Earlier versions on the same scans: v2-v6 need object texture for the turntable axis and fail on
the three new (plain) scans; they still work on the cup scans. v8 also fails on the multimeter.

<!-- PLACE IMAGE: docs/media/versions_compare.png - COMPARE view of two results -->

---

## 🧰 Hardware

| Part | Used in this project | Notes |
|---|---|---|
| Cameras | 2 × USB webcam, 640×480, MJPG | Fixed focus/exposure recommended; ~125 mm baseline |
| Turntable | NEMA17 + TB6600 driver (32 microsteps) | Any stepper + driver with STEP/DIR works |
| Controller | Arduino Uno | Firmware in [`firmware/turntable/turntable.ino`](firmware/turntable/turntable.ino) |
| Light | Epson projector used as an even white light | Any steady, diffuse light works |
| Distance | Object ≈ 500 mm from the cameras | Set `reconstruction.depth_range_mm` to match |

<!-- 📸 PLACE IMAGE: docs/media/wiring.png — wiring diagram Arduino ↔ TB6600 ↔ NEMA17 (+ power supply) -->
<p align="center"><img src="docs/media/wiring.png" alt="Wiring" width="70%"></p>

<details>
<summary><b>Firmware serial protocol</b> (115200 baud)</summary>

| Command | Reply | Meaning |
|---|---|---|
| `PING` | `PONG` | connection check |
| `SPEED n` / `ACCEL n` | `OK SPEED` / `OK ACCEL` | microsteps/s and microsteps/s² |
| `EN 1` / `EN 0` | `OK EN` | enable / disable the driver |
| `MOVE n` | `OK MOVE` … `DONE pos` | relative move, reply when finished |
| `ZERO` | `OK ZERO` | current position = 0 |

</details>

---

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py                          # opens http://127.0.0.1:8765 (or double-click launcher.py)
```

| Package | Why |
|---|---|
| `numpy`, `scipy` | maths, least squares, Wiener filter (FFT), optimisation |
| `opencv-contrib-python` | cameras, calibration, rectification, stereo, SIFT |
| `open3d`, `scikit-image` | meshes, point clouds, marching cubes |
| `pyserial` | Arduino turntable |
| `PyYAML` | configuration |

Python **3.10+**, no GPU, no internet. The UI is served by the Python standard library and
three.js is bundled in `ui/vendor/`.

**Updating from an older version:** copy your `data/` folder and `config.yaml` into the new
folder. On the first start `data/calibration` becomes the calibration **default**
(moved, nothing is deleted); older results stay visible as "older version". Then run
**1.3 Calibration solve** once (no new pictures needed) - it measures the camera blur and adds the
3D check of every pair.

---

## 🖥 Using the control center

### Layout
* **Top bar** - CAMERAS (connected / offline, click to check again), CALIBRATION (active one, click
  for the calibration manager), engine state, STOP.
* **01 SETUP** - the active calibration (selector, NEW, MANAGE) and the setup steps 1.1-1.5.
* **02 SCAN** - name, views per turn, live 3D, START SCAN (needs the cameras).
* **03 SCANS** - your scans. For the selected scan choose the **program version** and the
  **calibration for this scan**, then **RECONSTRUCT** (adds a new result), **REPLAY LIVE**,
  AUTO-SETUP or TUNE.
* **RESULTS OF THIS SCAN** - every reconstruction ever made of it: version · calibration · time ·
  size. Click one to show it, ✕ to remove it (moved to `output/_trash`), tick two and press
  **COMPARE**. A failed run shows its log in the console when clicked.
* **3D view** - COLOR / SOLID / WIRE / X-RAY, BOX, VOLUME, SPIN, FIT, **MEASURE**, **EXPORT**.
* **Right panel** - parameters with sliders (camera matching, openings, volume limits ...),
  auto-setup, system information.

### Program versions
Every delivered version is in `versions/` (only what it needs to reconstruct). A version runs
exactly as it was delivered - with its own default settings, on a private copy of the chosen
calibration - so it can never change your calibration or another result. Hover the version
selector to read what each version changed. Replay always uses the current version.

### Calibrations
Each calibration is a folder `data/calibrations/<name>/` with its pictures (`stereo_images/`),
result (`stereo_calib.yaml`), report and the measured camera blur (`camera_profile.json`).
Capture, solve and check always work on the **active** one. Every scan remembers its own
calibration (chosen by you, otherwise the one recorded at scan time, otherwise the newest one
solved before the scan). **MANAGE** opens the calibration manager:

| Tab / button | What it does |
|---|---|
| PICTURES | every pair with the detected chessboard; green = used, red = rejected by the solve, grey = excluded; ◀ ▶ (or arrow keys); EXCLUDE / RESTORE PAIR (moved to `stereo_images/excluded/`) |
| RECTIFIED CHECK | both pictures rectified with horizontal lines: every point must sit on the same line in both. Your cameras are not parallel (7.4° apart, one looks down more) - this step corrects that and every reconstruction works on these pictures |
| CAMERA CHECK | sharpness, brightness per pair and the measured blur of each camera, from saved pictures (no cameras needed) |
| SOLVE · CAPTURE PICTURES · RENAME · DUPLICATE · REMOVE | REMOVE moves it to `calibrations/_trash` |

### Without cameras
The app checks the cameras at start (and when you click the CAMERAS chip). When they are
missing, the setup steps open the saved pictures: 1.1 → camera check, 1.2 → picture browser,
1.4 → rectified check, 1.5 → scene setup on a scan's saved picture. START SCAN is disabled;
reconstruction, replay, comparison and export work as usual.

### Calibration capture (with cameras)
SPACE / CAPTURE saves a pair, A toggles auto capture (saves whenever the board rests still in a
new place), N starts a new set (old pictures archived), Q finishes. Rest the board on something
for each pose - the two webcams are not synchronised.

---

## 📐 Calibration

* Corners: OpenCV `findChessboardCornersSB` (sector-based, sub-pixel); for the softer camera,
  boards closer than ~22 px per square are detected on the deblurred picture.
* Model: Zhang's method with k1, k2, p1, p2 (k3 fixed). Tested on your pictures with held-out
  pairs against k1-k3, no tangential and the rational model: this one has the lowest 3D error.
* Robustness: pairs with a large 2D error are dropped, then every pair is checked in 3D (the board
  seen by the left camera, moved by the stereo pose, must land on the board seen by the right
  camera); pairs shot while the board moved are dropped and the solve is repeated.
* Verdict: RMS, epipolar error, 3D agreement at scanning distance, picture coverage.
* Your calibration (rig_dec19): RMS 0.25 px, 3D agreement 0.33 mm at scanning distance,
  baseline 125.0 mm, 71 of 98 pairs used.

---

## 🧠 How it works

1. **Capture** - per view a burst of frames (default 15) fused by median: noise falls by ~4x, which
   is what lets the deblurring work. Per view an empty-plate picture (background) as well.
2. **Rectification** - both cameras turned virtually parallel (Fusiello et al.), so stereo matching
   and the reconstruction work along rows.
3. **Camera matching** (`scanner/enhance.py`) - blur of each camera from the chessboard edges
   (ISO 12233 slanted-edge: edge spread function, fitted Gaussian σ); the softer camera is deblurred
   by √(σ²soft − σ²sharp) with a Wiener filter (gain capped, mirrored borders - edges do not move,
   so sizes stay true). Both cameras are white-balanced on the backdrop (von Kries gains).
   Morphological sharpening was considered and rejected: it moves edges and so changes sizes.
   Multi-frame super-resolution is not possible here: the frames of a view are taken from the same
   position, so they carry no sub-pixel shifts - the burst is used to remove noise instead.
4. **Light compensation** - undoes auto-exposure / room-light changes between the background and
   the object pass (only when it makes more of the picture match the background).
5. **Silhouettes** - colour difference to the background, shadow suppression, weak-contrast parts
   added by hysteresis. Enclosed background-like regions are kept aside as **opening candidates**
   (pixels that show the backdrop at noise level - or in the object's shadow - with the backdrop's
   own plain texture).
6. **Turntable axis** - from SIFT features + stereo (RANSAC screw axis, bundle adjustment), or for
   plain objects from **silhouette coherence** (Hernández, Schmitt & Cipolla). The search starts from
   the configured plate position and - if that does not fit the pictures - also from where the
   object stands; the best-agreeing axis wins. The plate rim in both cameras and the model's own
   base decide the plate height.
7. **Visual hull** - coarse-to-fine voxel carving with an octree shell and a sub-voxel signed
   distance surface (Laurentini's visual hull, made robust by tolerances).
8. **Openings** - a voxel is "seen through" when at least 3 views - with both cameras - look through
   it; openings seen from one side only need 6 views and 15 % (the voting idea of Franco & Boyer's
   occupancy grid). A view's opening is cut out only where it lies over such voxels; openings that
   would remove more than 25 % of the object are not trusted. Then the volume is carved again.
9. **Flat-face correction** - stereo (SGBM) points pull flat and concave areas where silhouettes
   cannot see them.
10. **Colours** - texture atlas from the three cameras that really see each triangle.

---

## 📐 Measure & export

At the end of every reconstruction a **texture atlas** is baked from the camera photos. Each
triangle is coloured from the 3 cameras that really see it (ray-cast visibility, so no colour
bleeds from hidden surfaces), blended to hide exposure differences. Printing, logos and text on
the object come out sharp.

| Format | Colour | Units | Use |
|---|---|---|---|
| **GLB** | photo **texture** + material | m, Y-up | Windows 3D Viewer, Blender, PowerPoint, web, AR |
| **OBJ** (zip: obj + mtl + png) | photo **texture** | mm | Blender, Maya, MeshLab, Meshmixer |
| **3MF** | per-vertex colours | mm | colour 3D printing (PrusaSlicer, Bambu Studio, Cura), Windows 3D Viewer |
| **PLY** | per-vertex colours | mm | MeshLab, CloudCompare |
| **STEP** (AP214 faceted solid) | coloured faces | mm | SolidWorks, Fusion 360, FreeCAD (light 20k, standard 50k or detailed 150k faces) |
| **STL** | per-face (VisCAM convention) | mm | geometry for CAD/printing. The STL standard has no colour: use 3MF/GLB for colour |

All exports were checked with independent readers: trimesh (GLB/OBJ texture), **lib3mf** (3MF
colours, 0 warnings), **OpenCASCADE** (STEP: one solid, every face coloured).

**MEASURE**: click two points on the model to get the distance in mm plus dx/dy/dz. Take as
many measurements as you like, delete one with ✕, or remove all with *clear*. Dragging still
orbits the view.

<!-- 📸 PLACE IMAGE: docs/media/measure.png — the measuring tool on a model -->
<p align="center"><img src="docs/media/measure.png" alt="Measuring tool" width="80%"></p>

---

## ⚙️ Configuration

Everything is in [`config.yaml`](config.yaml); every key is commented. A settings file of an older
version works unchanged (missing keys get their defaults). Most useful keys are also sliders in the
app's PARAMETERS tab. New in v11:

| Key | Default | Meaning |
|---|---|---|
| `paths.calibrations_dir` | `data/calibrations` | one folder per calibration |
| `reconstruction.camera_matching.enabled` | true | deblur the softer camera + white balance |
| `reconstruction.camera_matching.strength` / `nsr` / `max_gain` | 1.0 / 0.01 / 4 | Wiener filter: how much / noise guard / amplification cap |
| `reconstruction.camera_matching.blur_from_scan` | false | without calibration pictures, estimate blur from the scan (less reliable) |
| `reconstruction.hull.keep_holes` | true | keep see-through openings |
| `reconstruction.hull.hole_min_votes` / `hole_min_fraction` | 3 / 0.1 | views (both cameras) needed per opening |
| `reconstruction.hull.hole_one_sided_votes` / `_fraction` | 6 / 0.15 | for openings seen from one side only |
| `reconstruction.hull.hole_max_fraction` | 0.25 | openings removing more than this are not trusted |
| `calibration.deblur_soft_camera_corners` | true | near-board corners of the softer camera on the deblurred picture |

---

## 🖥 Command line

```bash
python app.py [--port 8765] [--no-browser]           # control center
python calibrate.py capture | solve | check            # works on the active calibration
python scan.py --name cup --views 36
python reconstruct.py data/scans/<scan> [--calib NAME] [--set key=value ...] [--out DIR]
python run_version.py --list                           # bundled versions
python run_version.py --version v7 --scan data/scans/<scan> --calib rig_dec19
```

Every reconstruction goes to `data/output/<scan>/<date-time>_<version>_<calibration>/` with
`run.json` (version, calibration, time, size), `log.txt`, `mesh.ply`, `report.json`,
`plate_fit.jpg`, `texture.png` and `debug/`.

---

## 🗂 Project structure

```
app.py                 control center (local web server)
launcher.py            double-click start (= python app.py)
scan.py  calibrate.py  reconstruct.py  run_version.py
config.yaml            all settings (commented)
scanner/               engine, silhouettes, enhance (camera matching), workspace (calibrations/runs),
                       calibview (offline calibration tools), plate, stereo, surface, export ...
versions/v1 ... v10    every earlier version (reconstruction code only) + versions.json
ui/                    browser front end (three.js bundled)
tools/                 camera check, scene setup, tuning
firmware/              Arduino turntable firmware
data/                  scans/, calibrations/, output/ (not included - your data)
```

---

## 🩺 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| CAMERAS shows OFFLINE | cameras unplugged / other indices | plug in, check `cameras.left_index` / `right_index`, click the chip; meanwhile work on saved pictures |
| log: `scene.plate_center_px is ... px away from where the object stands` | the saved plate position is wrong (clicked off the plate) | v11 copes, but re-run **1.5 Scene setup** and click the centre of the plate's top surface |
| SETTINGS CHECK box in PARAMETERS | values in `config.yaml` known to spoil scans | read the reason, press APPLY (or APPLY ALL RECOMMENDED) |
| log: `object distance from the outlines ... outside the depth range` | `reconstruction.depth_range_mm` does not contain the object | corrected for that scan automatically; apply the value from the SETTINGS CHECK |
| log: `brightness/colour changed between the empty-plate pass and the object pass` | camera auto-exposure / room light changed | compensated; keep the light constant and `cameras.auto_exposure: false` |
| an opening was not kept | seen through in too few views (thin gap, or only from one side) | lower `hole_one_sided_votes` to 5 or `hole_min_votes` to 2 (Openings sliders) and reconstruct again |
| a hole appeared where the object is solid (white print / label) | the print matches the backdrop in several views | raise `hole_min_votes`, or switch `keep_holes` off for that object |
| calibration POOR | blurry / moving board pairs | MANAGE → PICTURES: exclude red pairs, capture more with the board resting still, SOLVE |
| a result is wrong but an older version did it better | - | choose that version and RECONSTRUCT - results never overwrite each other; COMPARE shows the difference |
| `AXIS_NOT_FOUND` | object fully plain and the plate not visible | check the calibration of this scan; make sure the whole object is inside both pictures |
| object touches the picture edge | object leaves the picture in some views | move the cameras back / tilt them down |

---

## 📚 References

* A. Laurentini, *The visual hull concept for silhouette-based image understanding*, IEEE TPAMI 16(2), 1994.
* J.-S. Franco, E. Boyer, *Fusion of multi-view silhouette cues using a space occupancy grid*, ICCV 2005 - voting over views (used for the see-through openings).
* C. Hernández, F. Schmitt, R. Cipolla, *Silhouette coherence for camera calibration under circular motion*, IEEE TPAMI 29(2), 2007 - turntable axis from silhouettes.
* P. D. Burns, *Slanted-edge MTF for digital camera and scanner analysis*, IS&T PICS 2000; ISO 12233 - camera blur from edges.
* N. Wiener, *Extrapolation, Interpolation and Smoothing of Stationary Time Series*, 1949; R. Gonzalez, R. Woods, *Digital Image Processing*, ch. 5 - Wiener deconvolution.
* Z. Zhang, *A flexible new technique for camera calibration*, IEEE TPAMI 22(11), 2000.
* A. Fusiello, E. Trucco, A. Verri, *A compact algorithm for rectification of stereo pairs*, MVA 12, 2000.
* H. Hirschmüller, *Stereo processing by semiglobal matching and mutual information*, IEEE TPAMI 30(2), 2008.
* J. von Kries (1902) chromatic adaptation; G. Buchsbaum, *A spatial processor model for object colour perception*, 1980 - white balance.

---

## 📄 License

Add a LICENSE file of your choice.
