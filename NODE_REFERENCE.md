# AoRA nodes: what everything does and where to connect it

Everything below describes the code in `custom_nodes/ComfyUI-AoRA-Relight/__init__.py` (test version v0.1.0-alpha.4, 2026-12-11).

Like KSampler / KSamplerAdvanced in ComfyUI, there is a **simple** and an **advanced** version of each node. They do the same thing; the simple one shows only the settings most people need and keeps everything else at its default.

| Node (display name) | Class name | Settings shown |
|---|---|---|
| **AoRA Scene Lights** (start here) | `AoRASceneLightsSimple` | 4 sliders |
| AoRA Scene Lights Advanced | `AoRASceneLights` | all (about 37) |
| **AoRA Light Restore (final step)** (start here) | `AoRALightRestoreSimple` | 2 sliders |
| AoRA Light Restore Advanced (final step) | `AoRALightRestore` | 3 sliders (strength, colour, radius) |

The example `workflows/AoRA_exemple_txt2img_simple.json` uses the simple Scene Lights node. With the same four values, the simple and advanced Scene Lights nodes give the same image (checked in this version).

---

## 0. Where to connect each element

### Position in the chain
```
generation -> VAE Decode -> [AoRA Scene Lights] -> second pass / repaint (recommended) -> upscaling / details (optional) -> [AoRA Light Restore] (optional) -> Save Image
```
- **AoRA Scene Lights goes right after the image is generated**, before any repaint, upscaling or detailer.
- **Follow Scene Lights with a second pass** (VAE Encode, then a KSampler at low denoise, about 0.3 to 0.5): the raw `lit_image` is a lighting guide that the model redraws into clean lighting. See "Why a second pass" in the README.
- **AoRA Light Restore is the final step**: put it after the repaint, the upscaling and the detailers, just before saving. Placed earlier, the later steps would erase again the light it restored.

### AoRA Scene Lights (simple or advanced)
| Input | Connect to | Required |
|---|---|---|
| `image` | the generated image (VAE Decode output) | yes |
| `depth` | a depth map of that same image (DepthAnything V2, resolution 1024 in the example) | yes |
| `normal` | a normal map of that same image (DSINE preprocessor) | no (recommended) |
| `exclude_mask` | a mask of the person (for example Ultralytics detector provider -> SegmDetectorCombined_v2 with a `person` segmentation model) | no |
| `light_mask` | the MASK output of a `SAM3Segment` node prompted with a short prompt such as `neon sign` (see "Detection notes") | no |

Only a batch of one image is supported: a larger batch stops with an explicit error. `depth` and `normal` can be at another scale than `image` but must have the same aspect ratio (2 % tolerance), otherwise the node stops with an error instead of stretching them. An alpha channel on `image` is ignored.

Outputs: `lit_image` (the lit image: send it to the repaint, or to the next step) and `detected_sources` (debug image showing the detected sources; connect it to a Preview Image to check what was found, or leave it unconnected).

### AoRA Light Restore (simple or advanced)
| Input | Connect to | Required |
|---|---|---|
| `image` | the image coming out of the last processing step (after repaint, upscaling and details) | yes |
| `reference` | the **`lit_image` output of AoRA Scene Lights** (the lit image from before the repaint) | yes |
| `mask` | the same person mask as `exclude_mask` | no |

The reference can be smaller or larger than `image` (for example after an upscale), but it must have the same aspect ratio, otherwise the node stops with an error.

### Which helper nodes feed which input (for a full pipeline)
| Helper node | Feeds |
|---|---|
| DepthAnything V2 preprocessor | Scene Lights `depth` |
| DSINE normal map preprocessor | Scene Lights `normal` |
| Ultralytics detector provider (`segm/person_yolov8m-seg.pt`) -> SegmDetectorCombined_v2 | Scene Lights `exclude_mask` and Light Restore `mask` |
| SAM3Segment (lamps / neon signs) | Scene Lights `light_mask` |

The minimal wiring is `image` + `depth` for Scene Lights and `image` + `reference` for Light Restore; the example workflow uses `image` + `depth` + `normal` for Scene Lights (without Light Restore). Without masks the detection is by contrast only and is less reliable.

---

## 1. AoRA Scene Lights: relights an image with its own light sources

**Idea.** A generated night scene often has neon signs or lamps in the background, but the character is not lit by them. The node finds those sources, computes the light they would cast on the character (position, distance, direction, colour, shadows) and multiplies the image by the result.

**What it does, step by step**
1. **Working size.** The image is scaled so that its long side is `max_side`; the result is scaled back at the end.
2. **Geometry.** The depth map gives the relief. If a normal map is connected (`normal`, DSINE), the shading uses the estimated surface orientation; otherwise it uses normals derived from the depth.
3. **Light detection.** With `light_mask` connected (SAM3 selecting lamps / neon signs / windows), only the lit parts of those regions count. Without it, bright and saturated areas are picked by contrast (`detect_percentile`). Pixels inside `exclude_mask` (the person) are not treated as sources, except sources kept by `sam_over_person` (advanced node). Close fragments are grouped into sources; at most `max_lights` are kept.
4. **Colour and power.** Each source's colour is measured on its coloured halo, not on its white core, then softened by `lamp_saturation`. Power depends on the size of the source and is multiplied by `light_strength`.
5. **Extra lights (optional).** `offscreen_1..3` and `manual_lights` add lights you place yourself. Automatic detection never adds these.
6. **Rendering (native).** Each lamp is an area light in front of the image (or at its own depth if `lamp_depth` > 0). The light on a pixel depends on distance (1/d²) and on the angle between the surface and the lamp. Contact shadows, ambient occlusion, bounce light and a specular highlight are added.
7. **Composition.** The render is applied as a ratio (lit / original), limited by `shadow_floor`, and mostly kept on the character (`background_influence`). Before this ratio is computed, `match_exposure` brings the mean brightness of the render back to the original, compressing bright values without shifting hue. The light sources are mostly protected (this depends on the highlights and on the person mask), not guaranteed untouched.

**Outputs**
- `lit_image`: the lit image.
- `detected_sources`: a debug image showing the detected sources (circles on the image). The area treated as the character is tinted blue: the `exclude_mask` if connected, otherwise an area guessed from the depth map (see "Character area without a person mask" below). If a lamp appears blue, it is inside that area (see the last detection note). The console also says which of the two was used.

**Limits to know.** The light sources are detected from the 2D image: a neon sign can be missed or a bright reflection can be taken for a lamp. A lamp that is truly behind the character lights no surface that faces away from it (tested), but the original image's own lighting is kept, so the face can still look bright. Red-left / blue-right separation on a face stays weak. DSINE normals can be wrong on faces.

### Inputs of the advanced node (the simple node has `light_strength`, `color_intensity` = `lamp_saturation`, `background_influence` and `shadow_floor`, plus the three optional links)
| Input | Default | What it does |
|---|---|---|
| `image` | | Image to light. |
| `depth` | | Depth map (near = bright), e.g. DepthAnything V2. |
| `light_strength` | 2.5 | Global multiplier of the power of the detected lights. |
| `ambient` | 0 | Ambient light level. 0 = automatic from the brightness of the background. |
| `max_lights` | 6 | Maximum number of sources kept. 0 = no automatic detection. |
| `detect_percentile` | 98.5 | Brightness percentile for contrast-based detection. Higher = only the brightest areas. |
| `max_side` | 1536 | Working resolution (long side). |
| `depth_scale` | 0.9 | Depth of the scene relative to its width: more volume and longer shadows when larger. |
| `lamp_size` | 0.5 | Size of the lamps. Smaller = harder shadows. |
| `exclude_mask` | | Person mask: not a light source (except with `sam_over_person`). Resized to the image if its aspect ratio matches (2 % tolerance), otherwise an error. |
| `normal` | | DSINE normal map (optional). |
| `normal_strength` | 0.8 | How much the normal map tilts the surfaces. Only with `normal`. |
| `offscreen_1..3` / `_color` / `_power` | off / colours / 10 | Up to 3 manual extra lights outside the frame (`above`, `left`, `right`, `behind`, `front`), with a hex colour and a power. Off by default. |
| `match_exposure` | on | Matches the mean brightness of the result to the original image. |
| `manual_lights` | empty | Optional JSON list of extra lights, e.g. `[{"x":0.7,"y":-0.05,"color":"#ffc070","power":14,"w":0.5,"h":0.5}]` (x and y from 0 to 1, y from the top, outside the frame allowed). Only `x` and `y` are required; defaults: `color` `#ffffff`, `power` 10, `w` and `h` 0.4, `depth` -0.35 (distance in front of the image plane: more negative = closer to the camera, positive = behind the scene). Colours can be `#rgb` or `#rrggbb`. A single light `{...}` is accepted. A malformed entry stops with a message that names the light and the field. Unlike `offscreen_*`, the power is not multiplied by `light_strength`. |
| `contact_shadows` | 0.7 | Contact shadows traced through the depth map (chin, arms, legs). 0 = off. |
| `shadow_relief` | 2.5 | Relief exaggeration used for shadows and occlusion (depth maps are very flat). |
| `ambient_occlusion` | 0.5 | Darkens folds and contact areas. 0 = off. |
| `light_mask` | | Light sources selected by text with SAM3 (optional). An empty mask (nothing found) falls back to contrast-based detection. Resized like `exclude_mask`. |
| `bounce` | 0.3 | Approximate indirect bounce: the ambient light takes the blurred average colour of the scene. |
| `specular` | 0.15 | Glossy highlight of the lamps. |
| `roughness` | 0.5 | Highlight roughness: low = small, sharp highlight. |
| `delight` | 0 | Approximately attenuates broad lighting variations already in the image before applying the new one. It does not reliably remove the old lighting or shadows. |
| `lamp_depth` | 0 | 0 = all lamps in front of the image plane; 1 = lamps at their own depth in the depth map. |
| `lamp_saturation` | 0.5 | Colour saturation of detected lamps (1 = colour of the source, 0 = white). |
| `shadow_floor` | 0.5 | Maximum darkening of a pixel (0.5 = at most 2x darker). Keeps the model's own shadows. |
| `background_influence` | 0.4 | Share of the lighting applied to the background (1 = everywhere, 0 = character only). |
| `merge_fragments` | 0 | **Experimental.** Merges neighbouring fragments of the same hue. 0 = off. No net benefit shown in the tests. |
| `sam_over_person` | off | **Experimental.** Keeps SAM3-selected sources even when the person mask covers them. Recovers hidden neon signs but can add false sources. |
| `light_mask_mode` | assisted | How `light_mask` is used. `assisted` (default, previous behaviour): the lit pixels of the mask **plus any bright saturated pixel of the image** (so some sources come from outside the mask, for example floor reflections). `strict`: only the lit pixels selected by the mask (fewer false sources, but a lamp the mask misses is lost). Ignored without a `light_mask`. |
| `large_zones` | off | **Experimental.** Without a `light_mask`, also looks for large bright saturated areas (big neon signs) that local contrast misses. Needs saturation, because white areas such as skin or clothes would otherwise be picked. May still pick brightly lit coloured surfaces. |
| `flip_normal_x` | off | Flips the horizontal axis of the normals. Does not fix every scene; leave off. |

---

## 2. AoRA Light Restore (final step): puts the lighting back after repainting and upscaling

**Why.** Repainting, upscaling and detailing redraw the image and partly erase the coloured lighting added by `AoRASceneLights`. This node compares the repainted image with the lit image from before the repaint (`reference`) and gives back the missing **low-frequency light**: its brightness and its colour. It does not rebuild lost detail.

**How.** It uses the ratio reference / repainted, so only what is missing is restored (apply it once, at the end: repeated applications may still change the image). The smoothing follows edges, and an optional person mask keeps the light of the character and of the background from bleeding into each other. In the tests, neon signs that the upscaling had softened got back their contrast and glow.

| Input | Default | What it does |
|---|---|---|
| `image` | | The repainted / upscaled image. |
| `reference` | | The lit image before the repaint (the `lit_image` output). Must have the same aspect ratio as `image` (it can be at another scale). |
| `strength` | 1.0 | Brightness restoration. |
| `color_strength` | 0.5 | Restoration of the light colour, independent of brightness. |
| `radius` | 0.025 | Scale of the restored light, as a fraction of the long side. |
| `mask` | | Person mask. |

---

## 3. Typical full pipeline
1. **Generation** of the image (and any background composition).
2. **AoRA Scene Lights**: image, DepthAnything V2 depth, DSINE normals, optionally a person mask (`exclude_mask`) and a SAM3 mask of lamps / neon signs (`light_mask`).
3. **Second pass / repaint** (recommended): the lit image is re-encoded and repainted by a KSampler at low denoise (about 0.3 to 0.5), on the whole image or only inside a mask around the person.
4. **Upscaling and details** (optional).
5. **AoRA Light Restore** (final step): compares the final image with the output of step 2 (`reference`) and gives back the lighting.
6. **Save**.

The simple example in `workflows/` covers steps 1, 2, 3 (a whole-image second pass at denoise 0.4) and 6. With only this second pass, Light Restore is not needed.

Limits: a person mask that overflows onto the background gives wrong results; details can change during repaint and upscaling; tests are few (one image and one seed per scene).

## 4. Detection notes (observed on one test image, not a general result)
- **Without masks**, sources are picked by local contrast and a percentile threshold. On the test image, two large neon signs (7.8 % and 2.8 % of the pixels) had almost no pixel above the threshold (2 of 3530 and 0 of 1343, at the reduced analysis size) and were not detected. Floor reflections and a face highlight were detected instead. The depth filter was not the cause: disabling it changed nothing. Enlarging the local-contrast window alone did not fix it either.
- **With `light_mask`**, the same signs were detected as soon as the mask covered them (a manual mask, or SAM3 with the prompt `neon sign`, which covered about 64 % and 82 % of the two signs). Floor reflections were still taken for lamps.
- **A long SAM3 prompt** (`street lamp, neon sign, window, stage spotlight, neon light, lantern`) returned an empty mask on that image, so the node fell back to contrast-based detection. Since this version, the console shows "WARNING: Light mask is empty. Falling back to contrast-based detection. Check the segmentation prompt and mask." (the result itself is unchanged). Prefer one short concept per SAM3 node, and check the mask.
- Hypotheses not yet tested: the effect of the person mask on large signs near the character, and other scenes.
- **`light_mask_mode`** (tested on 5 frozen scenes, detection only): `strict` removes the extra sources added outside the mask (on the neon scene: 4 sources, the two signs plus two nearby spots, instead of 6 with floor reflections). It keeps only 1 source when the SAM3 prompt matches little of the image (street scene and cyan scene, 1 % and 6 % covered), where `assisted` still finds a street lamp. Neither mode is always better; `assisted` stays the default.
- **A depth filter on the extra candidates** (rejecting near-camera candidates that the mask did not confirm) changed almost nothing on the 5 scenes, so it was not kept.
- **`large_zones`** (without masks, with a rough person exclusion): recovered the two large signs on the neon scene and the red and cyan signs on the red/blue scene, which contrast-only detection missed (it had picked the face, torso and floor reflections instead). On the other three scenes it only moved a source onto a large lit area. Without the saturation requirement it picked a torso highlight, so saturation stays required. The rendered image changed very little (mean difference 1 to 2 out of 255).
- **Banding without normals (fixed in alpha.3):** the normals derived from the depth map were smoothed over only 5 px, so the steps of an 8-bit depth image showed up as contour-line stripes on skin, clothes and dark areas. The smoothing now scales with the image resolution and the stripes are gone in the same test. Connecting a `normal` map (DSINE) is still more precise. Checked on scenes saved as 8-bit depth images (high-frequency metric: mean absolute difference between the luminance and its 9 x 9 average, on pixels darker than 0.25 in the source image; 0.0221 against 0.0222 for the source on one scene, 0.0405 against 0.0390 on another where the old code was already close at 0.0408). With a floating-point depth map inside the workflow the result is the same as with the corrected 8-bit path. With a `normal` map connected the output is strictly identical before and after the change. Not checked: the old code on a floating-point depth map.
- **A bright source in the foreground was dimmed (fixed in alpha.3):** without `exclude_mask`, the nearest 25 % of the depth map is treated as the character. A large lamp in the foreground fell inside that area, so it was lit at full weight, not protected as a highlight, and darkened by the exposure matching (on one scene its colour went from [204, 198, 166] to [156, 160, 153]). Pixels brighter than about 0.7 (largest colour channel) are now never darkened by the new lighting. They can still be brightened. On five other scenes this changes 4 to 12 % of the pixels, by 0.5 to 2 out of 255 on average. Connecting a real person mask is still the best way to avoid the nearest-25 % fallback.
- **That protection is now limited when a person mask is connected (alpha.4):** in alpha.3 it applied everywhere, so bright skin, blond hair and white or yellow clothes could no longer receive the new shadows. With an `exclude_mask` it now applies only outside the character; without one it still applies everywhere (the guessed area can contain a foreground lamp). On the 5 frozen scenes with a person mask, 4 to 7 % of the pixels change by more than 2 out of 255 (mean 0.8 to 1.2 over the whole image), inside the character and along its softened edge; on the two scenes checked in detail every changed pixel became darker. This change alone leaves the output without a mask identical to alpha.3; the next change (character area) does modify it.
- **Near-camera rejection kept:** candidates whose centre lies in the nearest 20 % of the depth are not taken as sources (contrast mode only). Disabling it when a person mask is connected was tested: on two of the 5 scenes it added sources at the very bottom of the frame, in the places where floor reflections are, so it was not changed. A real lamp very close to the camera can therefore be missed in contrast mode; a `light_mask` (SAM3) disables this rejection.
- **Character area without a person mask (alpha.4):** until alpha.3 the node took the nearest 25 % of the depth map as the character. Compared with real person masks on the 5 frozen scenes it covered only 47 % of the person on average (overlap score IoU 0.43), so upper bodies in low-angle shots were outside it and their highlights (jacket, shoulders) were taken for lamps. The area is now grown from the nearest 5 % of the depth, stopped at depth jumps and at the farther 40 % (back to the nearest 25 % if the result is tiny). On the same scenes: IoU 0.77 (minimum 0.61), 85 % of the person covered, 11 % of the area outside it. Detected sources lying on the character went from 14 of 30 to 6 of 30, and on the red/blue scene the two neon signs are now found. The lit image moved closer to the result obtained with the real mask on the 3 scenes compared (mean difference 5.2 instead of 6.6, 3.4 instead of 7.8, 3.2 instead of 3.4 out of 255). With a person mask connected nothing changes. This is an estimate, not a segmentation of the character. Checked against the real masks on the 5 scenes: it still misses 7 to 31 % of the person (31 % on a low-angle shot where the face and upper body are farther than the legs) and spills onto 1 to 9 % of the image, mostly the floor in the foreground. No source found with the real mask falls inside it, except two floor reflections at the very bottom of one scene, in a band the old area already partly covered. A foreground object at the same depth as the character (the lamp scene) is still included. The visible change is small. Connect a person mask when the scene has one. A variant that stopped the area at bright saturated pixels (neon signs) was tested and rejected: it left out about twice as much of the person on 4 of the 5 scenes.
- **Floor reflections taken for lamps:** these come from the detection, not from the character area: with the real person mask, 2 of the 4 sources found on one scene are floor reflections. Detection by contrast picks small bright islands, and wet or shiny floors produce them. Connecting a `light_mask` (SAM3) that selects only lamps and signs is the intended way to limit them (not measured for this note).
