# AoRA Relight (test version)

Automatic coloured lighting for a generated image. `AoRASceneLights` detects light sources (neon signs, lamps), relights the character with a native torch renderer, and `AoRALightRestore` puts that lighting back after repainting and upscaling. **See `NODE_REFERENCE.md` for a full explanation of every node and every setting.**

**This is a test version, not a final release.**

## Contents
- `custom_nodes/ComfyUI-AoRA-Relight/`: the node pack (one Python file), declaring 4 nodes:
  - Simple nodes (start here): `AoRA Scene Lights` and `AoRA Light Restore (final step)`.
  - Advanced nodes: `AoRA Scene Lights Advanced` and `AoRA Light Restore Advanced (final step)`.
  - Python dependencies are the ones ComfyUI already ships (torch, numpy, scipy).
- `NODE_REFERENCE.md`: what each node and each input does, and how to wire them.
- `workflows/AoRA_exemple_txt2img_simple.json` and `AoRA_exemple_txt2img_simple.png`: minimal example using the **simple** nodes (text to image, KSampler, depth, normals, AoRA Scene Lights, AoRA Light Restore, save). It was run once in the test instance (768x1344, fixed seed 777). It does not load any character LoRA: the character is a generic cyberpunk girl with pink hair, described only by the prompt (the prompt and the negative prompt include clothing words to keep the result fully clothed).

## Installation
1. Copy the `ComfyUI-AoRA-Relight` folder into `ComfyUI/custom_nodes/`.
2. For the example workflow: install the pack and models listed below.
3. **Restart ComfyUI** (required after installing or updating the node), then reload the browser page.
4. Open `workflows/AoRA_exemple_txt2img_simple.json` from the Workflows menu (or drag it into ComfyUI).

## Requirements for the example workflow
- A recent ComfyUI. The relighting nodes need no extra pack (torch, numpy and scipy ship with ComfyUI).
- One node pack for the helper nodes: [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) (DepthAnything V2 and DSINE normals). Install it with ComfyUI-Manager or `git clone` into `custom_nodes/`. Its models download on first run.
- Generation models, as named in the example (replace them with your own if you prefer): `Anima/ComicBook_Anima_Reload.safetensors`, `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors`. They are not included, and have their own terms of use.
- No LoRA is used.

## Use it in your own workflow
The nodes are meant to be dropped into **your own** workflow; the example is only a starting point.
1. Add **AoRA Scene Lights** right after the image is generated (or composed), before any repaint. Connect `image`, a DepthAnything V2 `depth` map and, if you can, DSINE `normal`.
2. Add **AoRA Light Restore (final step)** at the very end of your chain, just before saving. Connect your final image to `image` and the `lit_image` output of Scene Lights to `reference`.
3. If you do not repaint or upscale, you do not need Light Restore: the `lit_image` output is already the lit result.
4. Optional masks (person, lamps / neon signs) make detection more reliable. See section 0 of `NODE_REFERENCE.md` for every connection.

## Wiring
**See section 0 of `NODE_REFERENCE.md` for exactly where each input connects.** In short: AoRA Scene Lights goes right after the image is generated; AoRA Light Restore is the **final step**, after repaint, upscaling and details, with `reference` = the `lit_image` output of Scene Lights. In the example workflow it is already wired:
- `AoRASceneLights`: `image` and `depth` are required; `normal` (DSINE), `exclude_mask` (person mask) and `light_mask` (SAM3 light sources) are optional (not used in the simple example; they make detection more reliable).
- `AoRALightRestore`: `image` and `reference` are required (reference = output of `AoRASceneLights`); `mask` (person mask) is optional.
- Optional helper nodes for better results: an Ultralytics person segmentation (`exclude_mask` and restore `mask`) and a SAM3 segmentation of lamps / neon signs (`light_mask`).
- The example uses the minimal wiring (image, depth, normals): without masks, detection is by contrast only and is less reliable.

## Node options to leave at their defaults
Advanced node: `merge_fragments` (0 = off): no net benefit shown. `sam_over_person`: experimental; it recovers neon signs hidden by the person mask but can add false sources. `flip_normal_x`: off; it does not fix every scene.

## Known limits
- Test version: few tests (one image and one seed per scene).
- Without person and light masks, detection is by contrast only and is less reliable.
- A person mask that overflows onto the background gives wrong results; use a tight mask.
- Details can change during repaint and upscaling. The final restoration gives back the low-frequency light (brightness and colour), so neon signs regain contrast and glow; it does not reconstruct lost details.
- Red-left / blue-right light separation stays weak on a face.
- Path-traced rendering is not included.

## License
AoRA Relight (the code in `custom_nodes/ComfyUI-AoRA-Relight/`) is released under the GNU General Public License v3.0 (see `LICENSE`). The node packs and models used by the example workflow are not part of this repository and keep their own licenses and terms of use.
