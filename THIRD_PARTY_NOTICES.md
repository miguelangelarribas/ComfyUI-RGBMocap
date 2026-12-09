# Third-party notices and license guidance

ComfyUI-RGBMocap is a **bridge**: it contains only original MIT code (see
[LICENSE](LICENSE)). It does **not** bundle, copy or redistribute any code,
runtime, weight or body model from RGB MoCap or its upstream projects. At run
time it launches a separate RGB MoCap installation that the user cloned and
installed, and reads the files that installation writes.

This is not legal advice. Read the original terms before use, especially before
any commercial use of the generated animation.

## RGB MoCap

- Project: <https://github.com/toyxyz/toyxyz_RGBMocap> by toyxyz and contributors.
- Original RGB MoCap code and docs: **MIT**. Its MIT grant explicitly does not
  relicense third-party code, model weights or body models.
- Full list: RGB MoCap's own `THIRD_PARTY_NOTICES.md`.

## What the AI models allow (summary taken from RGB MoCap's notices)

| Model route in this pack | Main terms | Commercial use of results |
| --- | --- | --- |
| **ExMR** (default) | ExMR/FootMR: GVHMR-derived *educational, research and nonprofit* terms. Uses SAM 3D Body (SAM License), Sapiens2 (Sapiens2 License), HaMeR/MANO, **SMPL-X** (registration, non-commercial, no redistribution). | **No** without separate licenses |
| **GVHMR** | Educational, research and nonprofit use only; SMPL-X required. YOLO (AGPL-3.0). | **No** without separate licenses |
| **FlowHMR** | Apache-2.0 source, but uses SAM 3D Body, DINOv3, VGGT-Omega (FAIR Noncommercial), SMPL-H/MANO. | **No** without separate licenses |
| **GEM-X** (NVIDIA) | Source Apache-2.0 (+ OpenMDW / SAM License files), model under the **NVIDIA Open Model License**, SOMA-X assets Apache-2.0; OpenMMLab RTMPose/YOLOX detector under its provider terms. No registration. | Generally permitted by the NVIDIA Open Model License; check the detector and component terms |
| Mixamo retarget | Uses RGB MoCap's Blender 4.5 runtime (GPL, not distributed here). Mixamo characters are subject to Adobe's Mixamo terms. | Depends on the motion model above |

## Why this repository may be distributed for free on GitHub

1. Only original code is published here, under MIT.
2. No restricted material (weights, SMPL-X/MANO/SMPL-H, gated checkpoints,
   AGPL/GPL binaries, upstream source) is included or re-hosted.
3. Users obtain RGB MoCap and every model themselves, accepting each provider's
   terms (registration where required). The Model Manager node only calls
   RGB MoCap's own downloader, which fetches public files from their original hosts.
4. Users are told clearly that the non-commercial terms of most models also
   govern what they may do with the generated motion.

Do **not** add model files, `SMPLX_NEUTRAL.npz`, `MANO_RIGHT.pkl`, RGB MoCap
runtimes or sample outputs derived from restricted models to this repository.

## Citations

If you publish work made with these models, cite the original papers listed in
RGB MoCap's `docs/CITATIONS.md` (ExMR, FootMR, GVHMR, FlowHMR, GEM-X, ...).
