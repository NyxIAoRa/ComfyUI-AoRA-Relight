# AoRA Relight (test version)

Automatic coloured lighting for a generated image. `AoRASceneLights` detects light sources (neon signs, lamps), relights the character with a native torch renderer, and `AoRALightRestore` puts that lighting back after repainting and upscaling. **See `NODE_REFERENCE.md` for a full explanation of every node and every setting.**

**This is a test version, not a final release.**

## Contents
- `custom_nodes/ComfyUI-AoRA-Relight/`: the node pack (one Python file), declaring 4 nodes:
  - Simple nodes (start here): `AoRA Scene Lights` and `AoRA Light Restore (final step)`.
  - Advanced nodes: `AoRA Scene Lights Advanced` and `AoRA Light Restore Advanced (final step)`.
  - Python dependencies are the ones ComfyUI already ships (torch, numpy, scipy).
- `NODE_REFERENCE.md`: what each node and each input does, and how the main workflow uses them.
- `examples/advanced/Anima_Perso_v17_V1_repeinte_SAM3.json`: full advanced workflow (repaint zone limited by a SAM3 "person" mask).
- `examples/advanced/Anima_Perso_v17_V1.json`: same workflow with the YOLO person mask, for comparison. These full workflows use extra models and LoRAs whose availability and terms of use are separate from the node's; the Kahøra validation concerns these examples, not the relighting in general.
- `workflows/AoRA_exemple_txt2img_simple.json` and `AoRA_exemple_txt2img_simple.png`: minimal example using the **simple** nodes (text to image, KSampler, depth, normals, AoRA Scene Lights, AoRA Light Restore, save). It was run once in the test instance (768x1344, fixed seed 777). It does not load any character LoRA: the character is a generic cyberpunk girl with pink hair, described only by the prompt (the prompt and the negative prompt include clothing words to keep the result fully clothed).

## Installation
1. Copy the `ComfyUI-AoRA-Relight` folder into `ComfyUI/custom_nodes/`.
2. For the example workflows only: install the node packs listed below (ComfyUI-Manager, or `git clone` into `custom_nodes/`).
3. Put the models listed below in place.
4. **Restart ComfyUI** (required after installing or updating the node), then reload the browser page.
5. Open the workflow from the Workflows menu.

## Node packs used by the example workflows
The relighting nodes themselves need no extra pack. The full workflows in `examples/advanced/` use (addresses read from the installed packs):
- [ComfyMath](https://github.com/evanspearman/ComfyMath)
- [ComfyUI-Advanced-ControlNet-Anima](https://github.com/TaihoC/ComfyUI-Advanced-ControlNet-Anima)
- [ComfyUI-EasyColorCorrector](https://github.com/regiellis/ComfyUI-EasyColorCorrector)
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)
- [ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)
- [ComfyUI-Image-Saver](https://github.com/alexopus/ComfyUI-Image-Saver)
- [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)
- [ComfyUI-Impact-Subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack) (UltralyticsDetectorProvider)
- [ComfyUI-Lora-Manager](https://github.com/willmiao/ComfyUI-Lora-Manager)
- [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) (`SAM3Segment` node)
- [comfyui-various](https://github.com/jamesWalker55/comfyui-various)
- [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) (DSINE and DepthAnything V2)
- [ComfyUI_LayerStyle](https://github.com/chflame163/ComfyUI_LayerStyle)
- [ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)
- [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)

The SeedVR2 nodes are part of ComfyUI itself: use a recent version. Each pack has its own license; none of them is redistributed here.

## Required models (names as they appear in the workflow)
- Generation: `Anima/ComicBook_Anima_Reload.safetensors` (main model), `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors`.
- Repaint: `Anima/BSSANIRLANIMASemi_v20.safetensors`.
- Depth control: `anima-vace-depth.safetensors`.
- Upscaling: `seedvr2_3b_int8_convrot.safetensors`, `seedvr2_ema_vae_fp16.safetensors`.
- Detection: `segm/person_yolov8m-seg.pt`, `segm/Anzhc Face seg 1024 v2 y8n.pt`, `bbox/hand_yolov8s.pt`, `bbox/Eyeful_v2-Individual.pt`, `bbox/Foot-yolov8n.pt`, `sam_vit_b_01ec64.pth`.
- Depth: `depth_anything_v2_vitl.pth`. Normals: DSINE model from `comfyui_controlnet_aux`. Light-source segmentation: SAM3 model from `comfyui-rmbg`. These are normally downloaded by their nodes on first run.
- The workflow also references `Anima/ColdMilk Delta 2.9.safetensors`; I have not checked whether it is actually used in this copy.

## LoRA
`kahora-v2_character-reliable_v02-000008` (strength 1.0); training trigger word: `aorakahora`. Also `amionstyle v1.2-ANI` 0.50, `nai5saoskin555` 0.50, `Anima_in_real_update_v2_epoch_20` 0.35 and `zzzxgoo_AnimaB_v01-1` 0.35. The LoRA files are not included in this package.

## Wiring
**See section 0 of `NODE_REFERENCE.md` for exactly where each input connects.** In short: AoRA Scene Lights goes right after the image is generated; AoRA Light Restore is the **final step**, after repaint, upscaling and details, with `reference` = the `lit_image` output of Scene Lights. In the workflows it is already wired:
- `AoRASceneLights`: `image` and `depth` are required; `normal` (DSINE), `exclude_mask` (person mask) and `light_mask` (SAM3 light sources) are optional but used by the workflows.
- `AoRALightRestore`: `image` and `reference` are required (reference = output of `AoRASceneLights`); `mask` (person mask) is optional but used.
- Helper nodes: DepthAnything V2, DSINE, Ultralytics detector provider + SegmDetectorCombined_v2 (person mask), SAM3Segment (light sources). The SAM3 copy adds a second SAM3Segment for the repaint mask.
- The minimal wiring (image and depth only) has not been tested.

## Node options to leave at their defaults
`merge_fragments` (0 = off): no net benefit shown. `sam_over_person`: experimental; it recovers neon signs hidden by the person mask but can add false sources. `flip_normal_x`: off; it does not fix every scene.

## Known limits
- The person mask (node 432, YOLO) can overflow onto the background; it is still used for light detection and for the final restoration. In the "repeinte_SAM3" copy only the repaint zone uses SAM3.
- Details can change during repaint and upscaling. The final restoration gives back the low-frequency light (brightness and colour), so neon signs regain contrast and glow; it does not reconstruct lost details.
- Few tests: one image and one seed per scene (magenta, red/blue portrait, cyan, street). Fingers in the portrait were not checked.
- Red-left / blue-right separation stays weak on a face.
- Fine likeness of Kahøra is not validated.
- Path-traced rendering and experimental face corrections are not included.

## License
AoRA Relight (the code in `custom_nodes/ComfyUI-AoRA-Relight/`) is released under the GNU General Public License v3.0 (see `LICENSE`). The node packs, models and LoRAs used by the example workflows are not part of this repository and keep their own licenses and terms of use.
