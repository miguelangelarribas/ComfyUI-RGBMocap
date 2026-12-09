# ComfyUI-RGBMocap

Turn a video into 3D motion capture inside ComfyUI, and export it for
**Houdini** (FBX, BVH, KineFX `.geo` sequences) and for **Mixamo** rigs
(Mixamo-named skeleton, or full retarget onto a Mixamo character FBX).

The heavy lifting is done by **[RGB MoCap](https://github.com/toyxyz/toyxyz_RGBMocap)**
by toyxyz (ExMR, GVHMR, FlowHMR and NVIDIA GEM-X). This pack is a bridge: it
runs RGB MoCap's own worker stages in their own pinned Python runtimes, so
nothing conflicts with ComfyUI's Python, torch or custom nodes.

> Unofficial. Not affiliated with toyxyz, NVIDIA, Meta, MPI or Adobe.

## Nodes

| Node | What it does |
| --- | --- |
| **RGB MoCap Backend** | Finds your RGB MoCap install, sets Automatic/Low Memory and Resource Safety, frees ComfyUI VRAM before mocap. |
| **RGB MoCap Model Manager** | `check` lists required files, `download_auto` fetches the public ones, `import_file` imports files you downloaded after registering (SMPL-X, MANO, SAM 3D Body...). |
| **RGB MoCap Load Video** | Upload/select a video from ComfyUI's `input` folder. You can also connect the core **Load Video** node (`VIDEO`). |
| **RGB MoCap Video → Motion** | Reconstructs the motion (model, trim, contact correction, camera options). Re-running with the same video and settings reuses cached stages. |
| **RGB MoCap Export FBX/BVH** | FBX or BVH of the source skeleton (Mixamo-style bone names for SMPL models, SOMA Native77 for GEM-X), optional T-pose frame, place at origin, 3ds Max Biped BVH, `mixamorig:` prefix, centimetres. |
| **RGB MoCap Retarget to Character (Mixamo)** | Imports a Mixamo character FBX (or VRM/PMX humanoid) and exports it animated, with or without mesh. Uses RGB MoCap's Blender runtime. |
| **RGB MoCap Export for Houdini** | Folder with FBX + BVH + per-frame KineFX skeleton `.geo` files + a `load_in_houdini.py` script. |
| **RGB MoCap Skeleton Preview** | Front/side skeleton render as an `IMAGE` batch (feed it to Save Video / Video Combine). |
| **RGB MoCap Load Motion (project)** | Re-open a previous reconstruction folder without recomputing. |

Example workflow: [`workflows/rgbmocap_video_to_houdini_mixamo.json`](workflows/rgbmocap_video_to_houdini_mixamo.json).

## Installation

Requirements: Windows 10/11 64-bit, NVIDIA GPU (tested on RTX 5090), ~45 GB for
RGB MoCap runtimes + models (ExMR/FlowHMR/GVHMR), +9 GB for GEM-X.

1. **Install this pack** – clone into `ComfyUI/custom_nodes`:
   ```
   cd ComfyUI/custom_nodes
   git clone https://github.com/miguelangelarribas/ComfyUI-RGBMocap
   ```
2. **Install RGB MoCap** anywhere (no admin folder), e.g. next to ComfyUI:
   ```
   git clone -c core.longpaths=true https://github.com/toyxyz/toyxyz_RGBMocap.git
   cd toyxyz_RGBMocap
   install.cmd
   ```
   Optional NVIDIA GEM-X runtime (no registration needed): `Setup_GEMX.cmd`.
3. Restart ComfyUI, add **RGB MoCap Backend** and put the RGB MoCap folder in
   `rgbmocap_root` (or set the `RGBMOCAP_ROOT` environment variable). The path
   is remembered in `rgbmocap_config.json`.
4. **Models** – run **RGB MoCap Model Manager** with `download_auto`. Some files
   need you to register and accept the provider's terms, then import them with
   `action = import_file`:

   | File (`import_key`) | Where | Needed by |
   | --- | --- | --- |
   | `SMPLX_NEUTRAL.npz` (`smplx`) | <https://smpl-x.is.tue.mpg.de> → SMPL-X v1.1 (NPZ+PKL) | ExMR, GVHMR |
   | `MANO_RIGHT.pkl` (`mano_right`) | <https://mano.is.tue.mpg.de> | ExMR |
   | SMPL-H neutral `model.npz` (`smplh`) | <https://mano.is.tue.mpg.de> (AMASS SMPL-H) | FlowHMR |
   | `model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt` (`flow_sam`, `flow_sam_config`, `flow_mhr`) | request access on <https://huggingface.co/facebook/sam-3d-body-dinov3> | ExMR, FlowHMR |

   GEM-X only uses public files (`download_auto`).

Alternatively open RGB MoCap's own GUI (`RGBMoCap.cmd`) once and use its
Model Manager; both share the same `models/` folder.

## Using the results

### Houdini
* **FBX**: `File > Import > Filmbox FBX`, or KineFX **FBX Animation Import** /
  **FBX Character Import** SOP. Keep `fbx_compatibility` on (default): it re-writes
  the FBX through RGB MoCap's Blender runtime; Houdini and Maya reject the direct
  writer's files.
* **KineFX .geo sequence**: File SOP → `.../kinefx/<name>.$F4.geo` (points with
  `name`, `transform`, bone polylines, metres, Y-up). `<name>_rest.geo` is the bind
  skeleton for **Map Points / Full Body IK / Rig Match Pose** retarget setups.
* `load_in_houdini.py`: paste into the Python Shell to build the network and set
  FPS/frame range.

### Mixamo rigs
* **Best**: *Retarget to Character* node with your Mixamo FBX (download from
  mixamo.com in T-pose, "FBX Binary", with skin — ASCII FBX is not supported).
  Output is your character animated, ready for any DCC/game engine. Works with
  every motion model, including GEM-X.
* **Skeleton only**: *Export FBX/BVH* with SMPL models (ExMR/GVHMR/FlowHMR) uses a
  52-joint Mixamo-named hierarchy (Hips, Spine, Spine1, Spine2, LeftUpLeg, ... and
  fingers). Enable `prepend_tpose`; for BVH you can add the `mixamorig:` prefix and
  centimetres so names/units match Mixamo directly.
* GEM-X exports its native SOMA 77-joint skeleton; use the retarget node for Mixamo.

## Choosing a model

| Model | Notes |
| --- | --- |
| ExMR | Default. Fast, good quality, fingers. Static or moving camera. |
| GVHMR | Sometimes better for unusual poses (flips). Options: HTD refine, FootMR, HandFlow fingers. |
| FlowHMR | Slowest, often best quality. |
| GEM-X | Fast, lower quality, fixed camera only, max 60 s, **no registration** and more permissive model license. |

## Licenses — read before using the output commercially

This repository: MIT, original code only. It contains **no** RGB MoCap code,
model weights, body models or binaries. Most motion models (ExMR, GVHMR, FootMR,
FlowHMR's dependencies, SMPL-X/MANO) are **non-commercial / research only**;
those terms apply to how you use the generated animation. GEM-X uses the NVIDIA
Open Model License. Details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

ComfyUI-RGBMocap by [Miguel Angel Arribas](https://github.com/miguelangelarribas),
developed with Claude (Anthropic) as AI contributor.

RGB MoCap by [toyxyz](https://github.com/toyxyz) and contributors, and the
authors of ExMR, FootMR, GVHMR, FlowHMR, GEM-X/SOMA-X, SAM 3D Body, Sapiens2,
HaMeR, SMPL-X and MANO. Please cite their papers (see RGB MoCap `docs/CITATIONS.md`).

---

## Guía rápida (español)

1. Clona este repo en `ComfyUI/custom_nodes` y RGB MoCap en cualquier carpeta; ejecuta su `install.cmd` (y `Setup_GEMX.cmd` si quieres GEM-X).
2. En ComfyUI: **RGB MoCap Backend** (ruta de RGB MoCap) → **Model Manager** `download_auto` → importa con `import_file` los ficheros con registro (SMPL-X, MANO, SAM 3D Body).
3. **Load Video** → **Video → Motion** → **Export FBX/BVH**, **Export for Houdini** o **Retarget to Character (Mixamo)**.
4. Licencias: el pack es MIT; casi todos los modelos (ExMR, GVHMR, SMPL-X...) son de uso **no comercial**. GEM-X es la opción con licencia más permisiva.
