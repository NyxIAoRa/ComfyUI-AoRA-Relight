# AoRA Relight (test version)

**Version v0.1.0-alpha.4**

Automatic coloured lighting for a generated image. `AoRASceneLights` detects light sources (neon signs, lamps), relights the character with a native torch renderer, and `AoRALightRestore` puts that lighting back after repainting and upscaling. **See [NODE_REFERENCE.md](NODE_REFERENCE.md) for a full explanation of every node and every setting.**

It adjusts the lighting already present in the image. It does not rebuild the scene and does not reliably remove old lights or shadows.

**This is a test version, not a final release.**

## Before / after
<img src="docs/before_after_alpha4.webp" alt="Kahøra on a neon street, AoRA Relight alpha.4 off and on" width="768">

Kahøra, an original character, rendered twice with the same personal workflow (same seed, same repainting, upscaling and detailing): relight off, then relight on with AoRA Relight alpha.4 and that workflow's own lighting settings. One example scene; the strength of the effect varies from image to image, and the light placement is not always right (see Known limits).

## What's new in alpha.4
This version improves the estimate of the character area when no person mask is connected, and fixes how the new shadows are applied to the character's bright areas (light skin, blond hair, light clothes) when a person mask is connected. Visual changes can stay subtle: the node harmonises the existing lighting, it does not transform it. It also gives clearer error messages for `manual_lights`, colours and mismatched depth or normal maps, and the `detected_sources` debug image now shows the area treated as the character.

Development continues. Possible directions include better light-source detection, fewer reflections taken for lamps, and more consistent handling of light and shadow. These directions are experimental, with no guaranteed schedule.

Feedback, positive or negative, will help shape the next versions.

## Example workflow
![Example workflow](AoRA_exemple_txt2img_simple.png)

## Why a second pass
AoRA Scene Lights does not redraw the image. It estimates the 3D shape of the scene (depth and normals), places virtual lamps where it finds light sources, and adds or removes light pixel by pixel, like a lighting layer. The raw `lit_image` therefore looks pasted on: the light is computed as a soft map that can spill past the character's outline (a halo), the lamp colour is spread evenly, and the light map can show blocky edges. The drawing itself (line art, painted shadows, highlights) is unchanged.

A second pass (VAE Encode, then a KSampler on the same model and prompts at low denoise, about 0.3 to 0.5) gives this image back to the diffusion model. The model reads the added light as a guide (brighter and warmer here, darker there) and redraws the image with it: real highlights on the skin, a clean rim light along the outline, shadows that match the style. The halo is part of that guide: it is what tells the model where to draw a rim light. In short, the node decides where the light goes and what colour it is, and the second pass draws it properly. Keep the denoise low: too high, and the model forgets the guide and makes its own lighting. The example uses 0.4.

## Contents
- `custom_nodes/ComfyUI-AoRA-Relight/`: the node pack (one Python file), declaring 4 nodes:
  - Simple nodes (start here): `AoRA Scene Lights` and `AoRA Light Restore (final step)`.
  - Advanced nodes: `AoRA Scene Lights Advanced` and `AoRA Light Restore Advanced (final step)`.
  - Python dependencies are the ones ComfyUI already ships (torch, numpy, scipy).
- [`NODE_REFERENCE.md`](NODE_REFERENCE.md): what each node and each input does, and how to wire them.
- `workflows/AoRA_exemple_txt2img_simple.json` and `AoRA_exemple_txt2img_simple.png`: minimal example using the **simple** node (text to image, KSampler, depth, normals, AoRA Scene Lights, then a low-denoise second pass and save). Select a compatible diffusion model, text encoder and VAE in its loaders before running. Model weights are not included. This example is configured for Anima; other model families may require workflow changes.

## Requirements for the example workflow
- A recent ComfyUI. The relighting nodes need no extra pack (torch, numpy and scipy ship with ComfyUI).
- One node pack for the helper nodes: [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) (DepthAnything V2 and DSINE normals). Install it with ComfyUI-Manager or `git clone` into `custom_nodes/`. Its models download on first run.
- No LoRA is used.

## Installation
1. Copy the folder `custom_nodes/ComfyUI-AoRA-Relight` of this repository into `ComfyUI/custom_nodes/` (so that its `__init__.py` ends up at `ComfyUI/custom_nodes/ComfyUI-AoRA-Relight/__init__.py`). Do not clone the whole repository into `custom_nodes`.
2. For the example workflow: install the pack listed under Requirements.
3. **Restart ComfyUI** (required after installing or updating the node), then reload the browser page.
4. Open `workflows/AoRA_exemple_txt2img_simple.json` from the Workflows menu (or drag it into ComfyUI).

## Use it in your own workflow
The nodes are meant to be dropped into **your own** workflow; the example is only a starting point.
1. Add **AoRA Scene Lights** right after the image is generated (or composed), before any repaint. Connect `image`, a DepthAnything V2 `depth` map and, if you can, DSINE `normal`.
2. Add **AoRA Light Restore (final step)** at the very end of your chain, just before saving. Connect your final image to `image` and the `lit_image` output of Scene Lights to `reference`.
3. Follow Scene Lights with at least a light second pass (VAE Encode, then a KSampler at low denoise, about 0.3 to 0.5), as in the example: see "Why a second pass". The raw `lit_image` is a lighting guide, not a finished image. If your chain is only this second pass, you do not need Light Restore.
4. Optional masks (person, lamps / neon signs) make detection more reliable. See section 0 of [`NODE_REFERENCE.md`](NODE_REFERENCE.md) for every connection.

## Wiring
**See section 0 of [`NODE_REFERENCE.md`](NODE_REFERENCE.md) for exactly where each input connects.** In short: AoRA Scene Lights goes right after the image is generated; AoRA Light Restore is the **final step**, after repaint, upscaling and details, with `reference` = the `lit_image` output of Scene Lights. In your workflow, connect:
- `AoRASceneLights`: `image` and `depth` are required; `normal` (DSINE), `exclude_mask` (person mask) and `light_mask` (SAM3 light sources) are optional (`normal` is used in the simple example; the two masks are not, but they make detection more reliable).
- `AoRALightRestore`: `image` and `reference` are required (reference = output of `AoRASceneLights`); `mask` (person mask) is optional.
- Optional helper nodes for better results: an Ultralytics person segmentation (`exclude_mask` and restore `mask`) and a SAM3 segmentation of lamps / neon signs (`light_mask`).
- The example uses the minimal wiring (image, depth, normals): without masks, detection is by contrast only and is less reliable.

## Node options to leave at their defaults
Advanced node: `merge_fragments` (0 = off): no net benefit shown. `sam_over_person`: experimental; it recovers neon signs hidden by the person mask but can add false sources. `flip_normal_x`: off; it does not fix every scene.

## Known limits
- Test version: few tests (one image and one seed per scene).
- Detection is not reliable yet: some visible light sources can be missed, and reflections (for example on the floor) can be taken for lamps, even with a correct person mask. On one test image, the two large neon signs were not detected without masks, while floor reflections were. See "Detection notes" in [NODE_REFERENCE.md](NODE_REFERENCE.md).
- Connect a normal map (DSINE) for the best result: without it, the shading uses normals derived from the depth map (smoothed, less precise).
- The effect can be subtle: on that same image the character got about 10 to 20 % brighter, mostly in blue, and the walls and floor did not change.
- Without person and light masks, detection is by contrast only and is less reliable.
- A person mask that overflows onto the background gives wrong results; use a tight mask.
- Without `exclude_mask`, the character area is only an estimate from the depth map, not a segmentation (it is tinted blue in the `detected_sources` debug image). On the 5 test scenes it still missed 7 to 31 % of the person (most in a low-angle shot) and spilled onto 1 to 9 % of the background, mostly the floor in the foreground; an object at the same depth as the character is included. Connect a person mask when the scene has one.
- Details can change during repaint and upscaling. The final restoration gives back the low-frequency light (brightness and colour), so neon signs regain contrast and glow; it does not reconstruct lost details.
- Red-left / blue-right light separation stays weak on a face.
- Path-traced rendering is not included.

## Support development
If you find AoRA Relight useful, you can support its development on [Ko-fi](https://ko-fi.com/nyxiaora). Thank you!

## License
AoRA Relight (the code in `custom_nodes/ComfyUI-AoRA-Relight/`) is released under the GNU General Public License v3.0 (see `LICENSE`). The node packs and models used by the example workflow are not part of this repository and keep their own licenses and terms of use.

## Credits
Developed with the assistance of Claude. Decisions, validation and maintenance are handled by the AoRA team.
