# AoRA Relight - ComfyUI nodes for automatic coloured lighting.
# Licensed under the GNU General Public License v3.0 (see LICENSE at the root of the repository).

import numpy as np
import torch
import torch.nn.functional as F



def _to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _lum(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


LAMP_GAIN = 0.095  # calibre sur Cycles (lampe rectangulaire, 1 W ~ cette valeur en luminance lineaire)


def _contact_shadow(Yh, S, unit_w, unit_h, jitter, steps=24):
    """Ombre de contact : rayon de chaque pixel vers la lampe S (+ points jitter = penombre) a travers le champ de hauteur Yh (h,w).
    Retourne la part de rayons bloques, 0..1."""
    h, w = Yh.shape
    xs = ((torch.arange(w) + 0.5) / w - 0.5) * unit_w
    zs = (0.5 - (torch.arange(h) + 0.5) / h) * unit_h
    Z, X = torch.meshgrid(zs, xs, indexing="ij")
    P = torch.stack([X, Yh, Z], dim=-1)
    ts = (torch.arange(steps) + 1.0) / (steps + 1) * 0.95
    hy = Yh[None, None]
    occ = torch.zeros(h, w)
    for j in jitter:
        v = (S + j) - P
        blocked = torch.zeros(h, w, dtype=torch.bool)
        for t in ts:
            Q = P + v * t
            gx = Q[..., 0] / unit_w * 2
            gz = -Q[..., 2] / unit_h * 2
            hs = F.grid_sample(hy, torch.stack([gx, gz], -1)[None], mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            blocked |= hs < Q[..., 1] - (0.012 + 0.03 * t)
        occ += blocked.float()
    return occ / len(jitter)


def _ambient_occlusion(Yh, unit_h):
    """Creux et zones de contact : pixel plus profond que son voisinage (aux grandes et petites echelles)."""
    h, w = Yh.shape
    occ = torch.zeros(h, w)
    for frac in (0.01, 0.03, 0.08):
        r = max(3, int(frac * max(h, w))) | 1
        blur = F.avg_pool2d(F.pad(Yh[None, None], (r // 2,) * 4, mode="replicate"), r, 1)[0, 0]
        occ = torch.maximum(occ, ((Yh - blur) / 0.08).clamp(0, 1))
    return occ


def render_native(image, normal, depth, lamps, ambient, zscale, strength, size, n=4, shadows=0.0, ao=0.0, relief=1.0, bounce=0.0, specular=0.0, rough=0.5, delight=0.0, depth_mix=0.0, flip_x=False):
    """Diffuse lighting: camera-facing plane (y=0), DSINE normals (or normals derived from the depth),
    sampled rectangular lamps, 1/d2 falloff."""
    rw, rh = size
    img = F.interpolate(image.permute(2, 0, 1)[None].float(), size=(rh, rw), mode="area")[0].permute(1, 2, 0)
    alb = _to_linear(img)
    blur = lambda x, div: F.interpolate(F.interpolate(x.permute(2, 0, 1)[None], size=(max(4, rh // div), max(4, rw // div)), mode="area"), size=(rh, rw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    tint = None
    if bounce > 0:
        low = blur(alb, 12)
        tint = (low / _lum(low).clamp(min=1e-3)[..., None]).clamp(0.3, 3.0)
    if delight > 0:  # retire l'eclairage deja present (basse frequence) avant d'appliquer le nouveau
        low = _lum(blur(alb, 24)[..., :3])
        alb = alb / (low / (low.mean() + 1e-6)).clamp(0.4, 2.5)[..., None] ** delight
    unit_h = 1.5
    unit_w = unit_h * rw / rh
    xs = ((torch.arange(rw) + 0.5) / rw - 0.5) * unit_w
    zs = (0.5 - (torch.arange(rh) + 0.5) / rh) * unit_h
    Z, X = torch.meshgrid(zs, xs, indexing="ij")
    if normal is not None:
        nm = F.interpolate(normal.permute(2, 0, 1)[None].float(), size=(rh, rw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) * 2 - 1
        nx, ny, nz = nm[..., 0] * (-strength if flip_x else strength), nm[..., 1] * strength, nm[..., 2].clamp(min=0.2)
        N = torch.stack([nx, -nz, ny], dim=-1)  # tangent (x droite, y haut, z vers camera) -> monde (x, -y, z)
        Y = torch.zeros_like(X)
        if depth_mix > 0:
            dm = F.interpolate(torch.from_numpy(depth)[None, None].float(), size=(rh, rw), mode="area")
            Y = (1 - F.avg_pool2d(dm, 5, 1, 2)[0, 0]) * zscale * depth_mix
    else:
        d = F.interpolate(torch.from_numpy(depth)[None, None].float(), size=(rh, rw), mode="area")[0, 0]
        k = max(5, (rw // 80) | 1)  # smoothing grows with resolution: 8-bit depth steps would otherwise show as contour-line stripes
        d = d[None, None]
        for _ in range(2):
            d = F.avg_pool2d(F.pad(d, (k // 2,) * 4, mode="replicate"), k, 1)
        d = d[0, 0]
        dm = d[None, None]
        Y = (1 - d) * zscale
        fx = torch.gradient(Y, spacing=(unit_w / rw,), dim=1)[0]
        fz = torch.gradient(Y, spacing=(-unit_h / rh,), dim=0)[0]
        N = torch.stack([fx, -torch.ones_like(fx), fz], dim=-1)
    N = N / (N.norm(dim=-1, keepdim=True) + 1e-6)
    P = torch.stack([X, Y, Z], dim=-1)
    target = torch.tensor([0.0, 0.35, 0.0])
    up = torch.tensor([0.0, 0.0, 1.0])
    irr = torch.zeros(rh, rw, 3)
    spec = torch.zeros(rh, rw, 3)
    view = torch.tensor([0.0, -1.0, 0.0])
    shin = 2.0 + 200.0 * (1.0 - rough) ** 2
    g = (torch.arange(n) + 0.5) / n - 0.5
    if shadows > 0 or ao > 0:
        k = min(1.0, 640 / max(rw, rh))
        sw, sh = max(8, int(rw * k)), max(8, int(rh * k))
        dd = F.interpolate(torch.from_numpy(depth)[None, None].float(), size=(sh, sw), mode="area")
        Yh = ((1 - F.avg_pool2d(dd, 3, 1, 1)) * zscale * relief)[0, 0]
        occ_ao = F.interpolate(_ambient_occlusion(Yh, unit_h)[None, None], size=(rh, rw), mode="bilinear", align_corners=False)[0, 0]
    for L in lamps:
        ly = L.get("depth", -0.35)
        if depth_mix > 0 and L.get("auto_depth"):  # lampe posee a sa profondeur dans la carte, un peu devant sa surface
            dl = float(dm[0, 0, min(rh - 1, max(0, int(L["y"] * rh))), min(rw - 1, max(0, int(L["x"] * rw)))])
            ly = (1 - depth_mix) * ly + depth_mix * ((1 - dl) * zscale - 0.15)
        loc = torch.tensor([(L["x"] - 0.5) * unit_w, ly, (0.5 - L["y"]) * unit_h])
        a = target - loc
        a = a / a.norm()
        u2 = up - (up @ a) * a
        u2 = u2 / (u2.norm() + 1e-6)
        u1 = torch.linalg.cross(a, u2)
        w, h = L.get("w", 0.4), L.get("h", 0.4)
        col = torch.tensor([(int(L["color"].lstrip("#")[i:i + 2], 16) / 255.0) ** 2.2 for i in (0, 2, 4)])
        acc = torch.zeros(rh, rw)
        sacc = torch.zeros(rh, rw)
        for gi in g:
            for gj in g:
                s = loc + u1 * gi * w + u2 * gj * h
                v = s - P
                d2 = (v * v).sum(-1).clamp(min=1e-4)
                l = v / d2.sqrt()[..., None]
                cs = (N * l).sum(-1).clamp(min=0)
                cl = (-(l * a).sum(-1)).clamp(min=0)
                acc += cs * cl / d2
                if specular > 0:
                    hv = l + view
                    hv = hv / (hv.norm(dim=-1, keepdim=True) + 1e-6)
                    sacc += (N * hv).sum(-1).clamp(min=0) ** shin * (cs > 0) * cl / d2
        if shadows > 0:
            jit = [u1 * gi * w * 0.8 + u2 * gj * h * 0.8 for gi in (-0.5, 0.5) for gj in (-0.5, 0.5)]
            sh_m = _contact_shadow(Yh, loc, unit_w, unit_h, jit)
            sh_m = F.interpolate(F.avg_pool2d(sh_m[None, None], 5, 1, 2), size=(rh, rw), mode="bilinear", align_corners=False)[0, 0]
            acc = acc * (1 - shadows * sh_m)
            sacc = sacc * (1 - shadows * sh_m)
        spec += sacc[..., None] / (n * n) * col * L["power"] * LAMP_GAIN
        irr += acc[..., None] / (n * n) * col * L["power"] * LAMP_GAIN  # puissance fixe : independante de la taille de la lampe
    if ao > 0:
        irr = irr * (1 - 0.6 * ao * occ_ao[..., None])
        ambient = ambient * (1 - ao * occ_ao[..., None])
    if tint is not None:
        ambient = ambient * (1 - bounce + bounce * tint)
    lin = alb * (irr + ambient) + specular * spec.clamp(max=1.5)
    lin = torch.where(lin > 0.7, 0.7 + 0.3 * torch.tanh((lin - 0.7) / 0.3), lin)  # evite de bruler les zones deja tres claires
    return _to_srgb(lin)


import json as _json
from scipy import ndimage as _ndi



def detect_lights(img, depth, max_lamps, percentile, power_scale, zscale, aspect, energy_cap=26.0, exclude=None, lamp_size=0.5, allow=None, lamp_saturation=1.0, merge_gap=0.0, sam_over_person=False, mask_mode="assisted", large_zones=False):
    """Detect visible light sources. Without a light mask: score = intensity x positive local contrast, thresholded at a percentile
    (small bright islands win, large uniformly bright areas can be missed). With a light mask: the lit pixels it selects, plus (mode "assisted")
    any bright saturated pixel of the image, outside the person mask; the near-camera rejection is then disabled. Fusion des morceaux d'une meme source,
    rejet des taches peu saturees proches de la camera, plafond d'energie totale.
    img : (H,W,3) float 0..1 sRGB ; depth : (H,W) 0..1 (proche = 1)."""
    h, w = img.shape[:2]
    k = 256.0 / max(h, w)
    small = F.interpolate(img.permute(2, 0, 1)[None], size=(max(8, int(h * k)), max(8, int(w * k))), mode="area")[0].permute(1, 2, 0)
    lin = _to_linear(small).cpu().numpy()
    # intensite = max(R,G,B) : un rouge pur compte comme un cyan pur. Contraste local : un ilot brillant sur fond plus sombre.
    intensity = lin.max(axis=-1)
    lum = intensity
    cmax, cmin = lin.max(axis=-1), lin.min(axis=-1)
    sat = (cmax - cmin) / (cmax + 1e-6)
    local_bg = _ndi.uniform_filter(intensity, size=25)
    local_peak = np.maximum(0.0, intensity - local_bg)
    score = intensity * local_peak
    if exclude is not None:
        ex = F.interpolate(torch.from_numpy(exclude)[None, None].float(), size=lum.shape, mode="area")[0, 0].numpy() > 0.2
        ex = _ndi.binary_dilation(ex, iterations=3)
        score = np.where(ex, 0.0, score)
    sam_keep = None
    confirmed = None
    if allow is not None:  # sources designees par le texte (SAM3) ET reellement allumees
        al = F.interpolate(torch.from_numpy(allow)[None, None].float(), size=lum.shape, mode="area")[0, 0].numpy() > 0.2
        confirmed = _ndi.binary_dilation(al, iterations=1)
        mask = confirmed & (intensity >= 0.2)
        if mask_mode != "strict":  # assisted: also any bright saturated pixel of the image (neons SAM3 missed), anywhere
            mask = mask | ((intensity >= 0.5) & (sat >= 0.3))
        if exclude is not None:
            sam_keep = _ndi.binary_dilation(al, iterations=1) if sam_over_person else None
            mask &= ~(ex & ~sam_keep) if sam_over_person else ~ex
        score = np.where(mask, intensity * (local_peak + 0.05), 0.0)
        print("[AoRA Scene Lights] SAM3 mask: %.2f %% of the image, %.2f %% lit (>0.2), peak luminance %.2f" % (al.mean() * 100, mask.mean() * 100, intensity[al].max() if al.any() else 0))
    else:
        thr = max(float(np.percentile(score, percentile)), 0.02)
        mask = score >= thr
        if large_zones:  # experimental: large bright saturated areas (neon signs) have little local contrast and would be missed above
            big = (intensity >= 0.6) & (sat >= 0.4)
            if exclude is not None:
                big &= ~ex
            lab_big, n_big = _ndi.label(big)
            for ib in range(1, n_big + 1):
                comp = lab_big == ib
                if comp.sum() >= 0.004 * comp.size:  # at least 0.4 % of the analysis image
                    mask = mask | comp
                    score = np.where(comp & (score < thr), np.maximum(score, 0.3), score)
    merged = _ndi.binary_closing(mask, structure=np.ones((3, 3) if allow is not None else (15, 7), dtype=bool))
    lab, n = _ndi.label(merged)
    sh, sw = lum.shape
    d_small = np.asarray(F.interpolate(torch.from_numpy(depth)[None, None].float(), size=(sh, sw), mode="area")[0, 0])
    p80 = float(np.percentile(d_small, 80))
    unit_h = 1.5
    unit_w = unit_h * aspect
    blobs = []
    for i in range(1, n + 1):
        region = lab == i
        pix = region & mask
        if pix.sum() < 6:
            continue
        mx, mn = lin.max(axis=-1), lin.min(axis=-1)
        r_, g_, b_ = lin[..., 0], lin[..., 1], lin[..., 2]
        cool = (mx - mn > 0.25 * mx) & (b_ >= r_) & (g_ >= r_)
        groups = [pix & cool, pix & ~cool] if (pix & cool).sum() >= 6 and (pix & ~cool).sum() >= 6 else [pix]
        for gp in groups:
            ys, xs = np.where(gp)
            cy, cx = int(ys.mean()), int(xs.mean())
            dval = float(d_small[min(sh - 1, cy), min(sw - 1, cx)])
            if dval >= p80 and allow is None:
                continue  # near-camera rejection: only in contrast mode (never applied when a light mask is connected)
            # le coeur d'une lampe est sature en blanc : la couleur se lit a sa limite avec le decor (halo, tube de neon)
            # seuls comptent les pixels colores (sat >= 0.25) du tube/halo, jamais le coeur ecrete ; la couleur ne sert pas a la puissance
            near = _ndi.binary_dilation(gp, iterations=4) & (sat >= 0.25) & (intensity >= 0.08)
            if exclude is not None:
                near &= ~(ex & ~sam_keep) if sam_keep is not None else ~ex
            col = None
            if near.sum() >= 4:
                cn = lin[near] / (lin[near].max(axis=-1, keepdims=True) + 1e-9)
                wgt = (sat[near] ** 2) * intensity[near]
                col = (cn * wgt[:, None]).sum(axis=0) / (wgt.sum() + 1e-9)
                # decor voisin d'une autre teinte (fenetre orange a cote d'un neon cyan) : on ecarte
                cos = (cn @ col) / (np.linalg.norm(cn, axis=-1) * np.linalg.norm(col) + 1e-9)
                good = cos > 0.92
                if good.sum() >= 4:
                    col = (cn[good] * wgt[good, None]).sum(axis=0) / (wgt[good].sum() + 1e-9)
            if col is None or (col.max() - col.min()) / (col.max() + 1e-9) < 0.15:
                col = np.ones(3)  # vraie lampe blanche : pas de couleur inventee
            col = col / (col.max() + 1e-6)
            bw, bh = (xs.max() - xs.min() + 1) / sw, (ys.max() - ys.min() + 1) / sh
            blobs.append(dict(x=float(xs.mean() / sw), y=float(ys.mean() / sh), w=float(bw), h=float(bh), col=col, sc=float(score[gp].mean() * gp.sum()),
                              box=[xs.min() / sw, (xs.max() + 1) / sw, ys.min() / sh, (ys.max() + 1) / sh],
                              pw=float(np.clip(6.0 + 40.0 * max(0.1, bw * unit_w * lamp_size) * max(0.1, bh * unit_h * lamp_size), 6.0, 16.0))))
    if merge_gap > 0 and len(blobs) > 1:  # morceaux voisins de meme teinte = une seule source ; l'energie des morceaux s'additionne
        grp = list(range(len(blobs)))
        def root(a):
            while grp[a] != a:
                a = grp[a]
            return a
        for a in range(len(blobs)):
            for b in range(a + 1, len(blobs)):
                A, B = blobs[a], blobs[b]
                touch = A["box"][0] - merge_gap <= B["box"][1] and B["box"][0] - merge_gap <= A["box"][1] and A["box"][2] - merge_gap <= B["box"][3] and B["box"][2] - merge_gap <= A["box"][3]
                cos = float(A["col"] @ B["col"] / (np.linalg.norm(A["col"]) * np.linalg.norm(B["col"]) + 1e-9))
                if touch and cos > 0.9:
                    grp[root(b)] = root(a)
        merged_blobs = {}
        for i_, b in enumerate(blobs):
            merged_blobs.setdefault(root(i_), []).append(b)
        blobs = []
        for part in merged_blobs.values():
            if len(part) > 1:
                print("[AoRA Scene Lights]   merged group:", " + ".join("(%.2f,%.2f p%.1f)" % (p_["x"], p_["y"], p_["pw"]) for p_ in part))
            tot = sum(p_["sc"] for p_ in part) + 1e-9
            box = [min(p_["box"][0] for p_ in part), max(p_["box"][1] for p_ in part), min(p_["box"][2] for p_ in part), max(p_["box"][3] for p_ in part)]
            blobs.append(dict(x=sum(p_["x"] * p_["sc"] for p_ in part) / tot, y=sum(p_["y"] * p_["sc"] for p_ in part) / tot, w=box[1] - box[0], h=box[3] - box[2],
                              col=sum(p_["col"] * p_["sc"] for p_ in part) / tot, sc=tot, box=box, pw=sum(p_["pw"] for p_ in part)))
        print("[AoRA Scene Lights] fragment merging: %d zones -> %d sources" % (sum(len(v) for v in merged_blobs.values()), len(blobs)))
    if allow is not None:
        print("[AoRA Scene Lights] SAM3 (%s): %d zones, %d sources" % (mask_mode, n, len(blobs)))
    blobs.sort(key=lambda b: b["sc"], reverse=True)
    lamps = []
    for b in blobs[:max_lamps]:
        c = np.clip(b["col"], 0, 1) ** (1 / 2.2)
        c = 1.0 - lamp_saturation * (1.0 - c)  # couleur ramenee vers le blanc : moins de teinte, memes volumes
        hexc = "#%02x%02x%02x" % tuple(int(255 * v) for v in c)
        wd, ht = max(0.1, b["w"] * unit_w * lamp_size), max(0.1, b["h"] * unit_h * lamp_size)
        lamps.append(dict(x=b["x"], y=b["y"], color=hexc, power=b["pw"], w=min(wd, 1.2), h=min(ht, 1.2), depth=-0.35, auto_depth=True))
    tot = sum(L["power"] for L in lamps)
    if tot > energy_cap:
        for L in lamps:
            L["power"] *= energy_cap / tot
    for L in lamps:
        L["power"] *= power_scale
    return lamps


OFFSCREEN = {
    "above":  dict(x=0.5, y=-0.55, depth=-0.35, w=0.9, h=0.5),
    "left":   dict(x=-0.3, y=0.4, depth=-0.35, w=0.5, h=1.0),
    "right":  dict(x=1.3, y=0.4, depth=-0.35, w=0.5, h=1.0),
    "behind": dict(x=-0.35, y=0.15, depth=0.45, w=0.6, h=1.0),
    "front":  dict(x=0.5, y=0.45, depth=-1.4, w=1.0, h=1.0),
}


def _fit_mask(m, h, w, name):
    """Resize a mask to the image size after checking that the aspect ratio matches (2 % tolerance)."""
    if m.shape == (h, w):
        return m
    if abs(m.shape[1] / m.shape[0] - w / h) > 0.02 * (w / h):
        raise ValueError(f"AoRASceneLights: {name} ({m.shape[1]}x{m.shape[0]}) does not have the same aspect ratio as the image ({w}x{h}).")
    return F.interpolate(torch.from_numpy(m)[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


class AoRASceneLights:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "depth": ("IMAGE", {"tooltip": "Depth map (near = bright)."}),
                "light_strength": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 8.0, "step": 0.05, "tooltip": "Global multiplier of the power of the detected lights. Higher = stronger coloured lighting."}),
                "ambient": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "0 = automatic, based on the brightness of the background."}),
                "max_lights": ("INT", {"default": 6, "min": 0, "max": 12, "tooltip": "Maximum number of light sources kept after detection. 0 = no automatic detection."}),
                "detect_percentile": ("FLOAT", {"default": 98.5, "min": 80.0, "max": 99.9, "step": 0.1, "tooltip": "Brightness percentile used by the contrast-based detection of light sources. Higher = only the very brightest areas count."}),
                "max_side": ("INT", {"default": 1536, "min": 512, "max": 2560, "step": 64, "tooltip": "Working resolution: the long side of the image is scaled to this size for rendering, then the result is scaled back."}),
                "depth_scale": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 3.0, "step": 0.05, "tooltip": "Depth of the scene relative to its width. Larger = more volume in the shading and longer shadows."}),
            },
            "optional": {
                "lamp_size": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.5, "step": 0.05, "tooltip": "Size of the lamps / source box. Smaller = harder shadows."}),
                "exclude_mask": ("MASK", {"tooltip": "Person mask: pixels inside it are not treated as a light source (except sources kept by sam_over_person in the advanced node)."}),
                "normal": ("IMAGE", {"tooltip": "Normal map (DSINE). If connected, shading follows the real surface shape (plane + normal map) instead of the depth relief."}),
                "normal_strength": ("FLOAT", {"default": 0.8, "min": 0.1, "max": 2.0, "step": 0.05, "tooltip": "How much the normal map tilts the surfaces when computing the light. Only used if a normal map is connected."}),
                "offscreen_1": (["off", "above", "left", "right", "behind", "front"], {"tooltip": "Manual extra light placed outside the frame, on this side. off = disabled (default). Not part of automatic detection."}),
                "offscreen_1_color": ("STRING", {"default": "#ffd08a"}),
                "offscreen_1_power": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "offscreen_2": (["off", "above", "left", "right", "behind", "front"], {"tooltip": "Second manual extra light outside the frame. off = disabled."}),
                "offscreen_2_color": ("STRING", {"default": "#ff3a8a"}),
                "offscreen_2_power": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "offscreen_3": (["off", "above", "left", "right", "behind", "front"], {"tooltip": "Third manual extra light outside the frame. off = disabled."}),
                "offscreen_3_color": ("STRING", {"default": "#20e8d0"}),
                "offscreen_3_power": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "match_exposure": ("BOOLEAN", {"default": True, "tooltip": "Matches the mean brightness of the render to the original image."}),
                "manual_lights": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": 'Optional JSON: [{"x":0.7,"y":-0.05,"color":"#ffc070","power":14,"w":0.5,"h":0.5}] (x,y from 0 to 1, y measured from the top, outside the frame allowed).'}),
                "contact_shadows": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Contact shadows (rays traced through the depth map): chin, arms, legs. 0 = off."}),
                "shadow_relief": ("FLOAT", {"default": 2.5, "min": 0.5, "max": 8.0, "step": 0.1, "tooltip": "Relief exaggeration used for shadows and occlusion (depth maps are very flat)."}),
                "ambient_occlusion": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Darkens folds and contact areas. 0 = off."}),
                "light_mask": ("MASK", {"tooltip": "Light sources selected by text (SAM3: lamp, neon sign, window, spotlight...). Only the lit parts count (luminance > 0.4). Not connected, or empty (nothing found) = contrast-based detection."}),
                "bounce": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Approximate indirect bounce: the ambient light takes the (blurred) average colour of the scene."}),
                "specular": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Glossy highlight of the lamps (jacket, boots, skin)."}),
                "roughness": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Highlight roughness: low = small, sharp highlight."}),
                "delight": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Approximately attenuates broad lighting variations already present in the image (low frequency) before applying the new one. It does not reliably remove the old lighting or shadows."}),
                "lamp_depth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = all lamps in front of the image plane; 1 = lamps placed at their own depth in the depth map (shared geometry)."}),
                "lamp_saturation": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Colour saturation of the detected lamps (1 = colour of the source, 0 = white). Lower = less tint, same volumes."}),
                "shadow_floor": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "Maximum darkening of a pixel (0.5 = at most 2x darker). Keeps the model's own shadows."}),
                "background_influence": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Share of the lighting applied to the background (1 = everywhere, 0 = character only). The light sources are mostly protected (depends on the highlights and on the person mask), not guaranteed untouched."}),
                "merge_fragments": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.2, "step": 0.005, "tooltip": "Experimental. Merges neighbouring fragments of the same hue that belong to one source (maximum gap as a fraction of the image). 0 = off. The energy of the fragments is kept."}),
                "sam_over_person": ("BOOLEAN", {"default": False, "tooltip": "Experimental. Sources selected by SAM3 stay detected even when the person mask covers them (neon signs mistaken for part of the person)."}),
                "flip_normal_x": ("BOOLEAN", {"default": False, "tooltip": "Flips the horizontal axis of the normals. Off by default; it does not fix every scene."}),
                "light_mask_mode": (["assisted", "strict"], {"default": "assisted", "tooltip": "How light_mask is used. assisted (default): the mask plus any bright saturated pixel of the image. strict: only the lit pixels selected by the mask (fewer false sources, but lamps the mask misses are lost). Ignored without a light_mask."}),
                "large_zones": ("BOOLEAN", {"default": False, "tooltip": "Experimental. Also looks for large bright saturated areas (big neon signs), which contrast-based detection can miss. Only used without a light_mask. May still pick coloured, brightly lit surfaces."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("lit_image", "detected_sources")
    FUNCTION = "run"
    CATEGORY = "AoRA"

    def run(self, image, depth, light_strength, ambient, max_lights, detect_percentile, max_side, depth_scale,
            manual_lights="", exclude_mask=None, match_exposure=True, lamp_size=0.5, normal=None, normal_strength=0.8, background_influence=0.4, contact_shadows=0.7, ambient_occlusion=0.5, shadow_relief=2.5, light_mask=None, bounce=0.3, specular=0.15, roughness=0.5, delight=0.0, lamp_depth=0.0, lamp_saturation=0.5, shadow_floor=0.5,
            offscreen_1="off", offscreen_1_color="#ffd08a", offscreen_1_power=10.0,
            offscreen_2="off", offscreen_2_color="#ff3a8a", offscreen_2_power=10.0,
            offscreen_3="off", offscreen_3_color="#20e8d0", offscreen_3_power=10.0, flip_normal_x=False, merge_fragments=0.0, sam_over_person=False, light_mask_mode="assisted", large_zones=False):
        h, w = image.shape[1], image.shape[2]
        k = max_side / max(h, w)
        rw, rh = max(64, int(round(w * k / 4)) * 4), max(64, int(round(h * k / 4)) * 4)
        if image.shape[0] != 1:
            raise ValueError(f"AoRASceneLights processes one image at a time (batch size 1), got a batch of {image.shape[0]}. Process each image separately.")
        d1 = depth[0][..., 0].cpu().numpy()
        ex = None
        if exclude_mask is not None:
            m = exclude_mask if exclude_mask.dim() == 3 else exclude_mask[None]
            ex = m[0].detach().cpu().numpy().astype(np.float32)
            ex = _fit_mask(ex, h, w, "exclude_mask")
        if ex is None or float(ex.sum()) == 0.0:
            ex = (d1 >= np.percentile(d1, 75)).astype(np.float32)  # repli : zone la plus proche de la camera
            if ex.shape != (h, w):  # the depth map may have another size than the image (e.g. DepthAnything resolution setting)
                ex = F.interpolate(torch.from_numpy(ex)[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
        bg = ex < 0.5
        bg_med = float(np.median(_lum(_to_linear(image[0].cpu()[torch.from_numpy(bg)])).numpy())) if bg.any() else 0.1
        if ambient <= 0.0:
            ambient = float(np.clip(0.03 + 1.5 * bg_med, 0.04, 0.5))
        print("[AoRA Scene Lights] median background luminance =", round(bg_med, 3), "-> ambient", round(ambient, 2))
        light_strength = light_strength * float(np.clip(0.04 / (bg_med + 0.02), 0.25, 1.0))  # scene deja claire : lampes moins fortes
        al_np = None
        if light_mask is not None:
            lm = light_mask if light_mask.dim() == 3 else light_mask[None]
            al_np = lm[0].detach().cpu().numpy().astype(np.float32)
            al_np = _fit_mask(al_np, h, w, "light_mask")
            if al_np.max() <= 0:
                print("[AoRA Scene Lights] WARNING: Light mask is empty. Falling back to contrast-based detection. Check the segmentation prompt and mask.")
                al_np = None  # SAM3 n'a rien trouve : on retombe sur la detection par contraste
        lamps = detect_lights(image[0].cpu(), d1, max_lights, detect_percentile, light_strength, depth_scale, w / h, exclude=ex, lamp_size=lamp_size, allow=al_np, lamp_saturation=lamp_saturation, merge_gap=merge_fragments, sam_over_person=sam_over_person, mask_mode=light_mask_mode, large_zones=large_zones) if max_lights > 0 else []
        for kind, col, pw in ((offscreen_1, offscreen_1_color, offscreen_1_power), (offscreen_2, offscreen_2_color, offscreen_2_power),
                              (offscreen_3, offscreen_3_color, offscreen_3_power)):
            if kind != "off" and pw > 0:
                lamps.append(dict(OFFSCREEN[kind], color=col, power=pw * light_strength))
        if manual_lights.strip():
            lamps += _json.loads(manual_lights)
        if not lamps:
            print("[AoRA Scene Lights] no source: image unchanged")
            return (image, image)
        nrm = normal[0][..., :3].cpu() if normal is not None else None
        lit_t = render_native(image[0].cpu(), nrm, d1, lamps, ambient, depth_scale, normal_strength if normal is not None else 1.0, (rw, rh), shadows=contact_shadows, ao=ambient_occlusion, relief=shadow_relief, bounce=bounce, specular=specular, rough=roughness, delight=delight, depth_mix=lamp_depth, flip_x=flip_normal_x)
        lit = F.interpolate(lit_t.permute(2, 0, 1)[None], size=(h, w), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1).numpy()
        if match_exposure:
            base_l = _lum(_to_linear(image[0].cpu())).mean().item()
            lit_t = torch.from_numpy(lit)
            lit_l = _lum(_to_linear(lit_t)).mean().item()
            gain = float(np.clip(base_l / (lit_l + 1e-6), 0.5, 12.0))
            lit_lin = _to_linear(lit_t) * gain
            peak = lit_lin.max(dim=-1, keepdim=True).values.clamp(min=1e-6)  # compresse la valeur max sans changer la teinte (le plafond par canal delavait les zones eclairees)
            lit = _to_srgb(lit_lin * torch.where(peak > 0.8, (0.8 + 0.2 * torch.tanh((peak - 0.8) / 0.2)) / peak, torch.ones_like(peak))).numpy()
            print("[AoRA Scene Lights] exposure matching: linear gain x%.2f" % gain)
        base_lin = _to_linear(image[0].cpu())
        ratio = ((_to_linear(torch.from_numpy(lit)) + 0.01) / (base_lin + 0.01)).clamp(shadow_floor, 3.0)
        hi = ((image[0].cpu().max(dim=-1).values - 0.70) / 0.20).clamp(0, 1)  # bright pixels (lamps, glowing signs) are never darkened by the new lighting, wherever they are
        hi = (hi * hi * (3 - 2 * hi))[..., None]
        ratio = ratio * (1 - hi) + ratio.clamp(min=1.0) * hi
        pm = torch.from_numpy(ex)[None, None]
        r_ = max(3, int(0.015 * max(h, w))) | 1
        pm = F.avg_pool2d(F.max_pool2d(pm, r_, 1, r_ // 2), r_, 1, r_ // 2)[0, 0]
        smooth = ((image[0].cpu().max(dim=-1).values - 0.80) / 0.17).clamp(0, 1)
        wgt = background_influence + (1 - background_influence) * pm
        wgt = wgt * (1 - (1 - pm) * smooth * smooth * (3 - 2 * smooth))  # sources et hautes lumieres du decor : intactes
        lit = _to_srgb(base_lin * ratio ** wgt[..., None]).numpy()
        dbg = image[0].cpu().numpy().copy()
        yy, xx = np.mgrid[0:h, 0:w]
        for L in lamps:
            cx, cy = L["x"] * w, L["y"] * h
            ring = np.abs(np.hypot(xx - cx, yy - cy) - 0.03 * max(h, w)) < 4
            c = tuple(int(L["color"].lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
            dbg[ring] = c
        print("[AoRA Scene Lights]", len(lamps), "sources:", [(round(L["x"], 2), round(L["y"], 2), L["color"], round(L["power"], 1)) for L in lamps])
        return (torch.from_numpy(lit)[None].to(image.dtype), torch.from_numpy(dbg)[None].to(image.dtype))


class AoRALightRestore:
    """Rend a une image repeinte la lumiere basse frequence d'une image de reference (sortie du noeud de lumiere).
    Rapport reference / repeinte : seule la difference manquante est restauree (une 2e application ne change presque rien).
    Luminosite et couleur ont chacune leur intensite ; le lissage suit les bords (filtre guide) et un masque optionnel
    separe personnage et decor pour que les couleurs ne debordent pas de l'un sur l'autre."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Repainted image."}),
            "reference": ("IMAGE", {"tooltip": "Lit image before repainting (output of the lighting node)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Brightness restoration."}),
            "color_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Restoration of the light colour, independent of brightness."}),
            "radius": ("FLOAT", {"default": 0.025, "min": 0.005, "max": 0.2, "step": 0.005, "tooltip": "Scale of the restored light, as a fraction of the long side."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Person mask: the light is smoothed separately inside the character and inside the background."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "AoRA"

    def run(self, image, reference, strength, radius, color_strength=0.5, mask=None):
        h, w = image.shape[1], image.shape[2]
        # une reference ou un masque de proportions differentes serait etire sans le dire : on refuse
        def _check(name, hh, ww):
            if abs(hh / ww - h / w) > 0.02 * (h / w):
                raise ValueError(f"AoRALightRestore: {name} ({ww}x{hh}) does not have the same aspect ratio as the image ({w}x{h}). "
                                 f"Use the reference/mask coming from the same image, only at a different scale.")
        _check("the reference", reference.shape[1], reference.shape[2])
        if mask is not None:
            _check("the mask", mask.shape[-2], mask.shape[-1])
        ref_in = reference.permute(0, 3, 1, 2)
        up = ref_in.shape[2] < h or ref_in.shape[3] < w
        ref = (F.interpolate(ref_in, size=(h, w), mode="bilinear", align_corners=False) if up
               else F.interpolate(ref_in, size=(h, w), mode="area")).permute(0, 2, 3, 1)[..., :3]
        k = max(3, int(radius * max(h, w))) | 1
        box = lambda x: F.avg_pool2d(F.pad(x.permute(0, 3, 1, 2), (k // 2,) * 4, mode="replicate"), k, 1).permute(0, 2, 3, 1)
        m = None
        if mask is not None:
            m =F.interpolate((mask if mask.dim() == 3 else mask[None])[:1, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)[None].clamp(0, 1)

        def smooth(x):  # moyenne locale, calculee separement dans le personnage et le decor
            if m is None:
                return box(x)
            return box(x * m) / (box(m) + 1e-4) * m + box(x * (1 - m)) / (box(1 - m) + 1e-4) * (1 - m)

        lin = _to_linear(image[..., :3])
        guide = _lum(image[..., :3])[..., None]
        gm, gv = box(guide), box(guide * guide) - box(guide) ** 2

        def guided(p):  # filtre guide : la correction ne traverse pas les contours de l'image repeinte
            a = (box(guide * p) - gm * box(p)) / (gv + 1e-3)
            return box(a) * guide + box(box(p) - a * gm)

        lref, limg = smooth(_lum(_to_linear(ref))[..., None]) + 0.01, smooth(_lum(lin)[..., None]) + 0.01
        gain = guided(lref / limg).clamp(0.5, 2.0)
        lin = lin * (1.0 + strength * (gain - 1.0))
        cref, cimg = smooth(_to_linear(ref)) + 0.01, smooth(lin) + 0.01
        tint = guided((cref / cref.mean(-1, keepdim=True)) / (cimg / cimg.mean(-1, keepdim=True))).clamp(0.5, 2.0)
        lin = lin * (1.0 + color_strength * (tint - 1.0))
        return (_to_srgb(lin).clamp(0, 1).to(image.dtype),)


class AoRASceneLightsSimple:
    """Simple version of AoRASceneLights (like KSampler vs KSamplerAdvanced): four sliders, everything else at its default.
    It calls the advanced node with its default settings, so with the same four values both give the same image."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "depth": ("IMAGE", {"tooltip": "Depth map (near = bright)."}),
                "light_strength": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 8.0, "step": 0.05, "tooltip": "Overall strength of the relighting. Higher = stronger coloured lighting."}),
                "color_intensity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Colour of the lamps (1 = colour of the source, 0 = white light). Same as lamp_saturation in the advanced node."}),
                "background_influence": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Share of the lighting applied to the background (1 = everywhere, 0 = character only). The light sources are mostly protected (depends on the highlights and on the person mask), not guaranteed untouched."}),
                "shadow_floor": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "Limits how dark the new lighting can make a pixel: 0.5 = at most 2x darker, 1 = never darker. Keeps the model's own shadows."}),
            },
            "optional": {
                "normal": ("IMAGE", {"tooltip": "Normal map (DSINE). Optional, improves the shading."}),
                "exclude_mask": ("MASK", {"tooltip": "Person mask: pixels inside it are not treated as a light source (except sources kept by sam_over_person in the advanced node)."}),
                "light_mask": ("MASK", {"tooltip": "Light sources selected by text (SAM3: lamp, neon sign, window...). Not connected, or empty (nothing found) = contrast-based detection."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("lit_image", "detected_sources")
    FUNCTION = "run"
    CATEGORY = "AoRA"

    def run(self, image, depth, light_strength, color_intensity, background_influence, shadow_floor, normal=None, exclude_mask=None, light_mask=None):
        return AoRASceneLights().run(image, depth, light_strength, 0.0, 6, 98.5, 1536, 0.9, exclude_mask=exclude_mask, normal=normal,
                                     light_mask=light_mask, lamp_saturation=color_intensity,
                                     background_influence=background_influence, shadow_floor=shadow_floor)


class AoRALightRestoreSimple:
    """Simple version of AoRALightRestore: brightness and colour only (the smoothing radius stays at its default)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Repainted / upscaled image."}),
            "reference": ("IMAGE", {"tooltip": "Lit image before repainting (output of the lighting node)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Brightness restoration."}),
            "color_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Restoration of the light colour, independent of brightness."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Person mask: the light is smoothed separately inside the character and inside the background."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "AoRA"

    def run(self, image, reference, strength, color_strength, mask=None):
        return AoRALightRestore().run(image, reference, strength, 0.025, color_strength=color_strength, mask=mask)


NODE_CLASS_MAPPINGS = {"AoRASceneLights": AoRASceneLights, "AoRALightRestore": AoRALightRestore,
                       "AoRASceneLightsSimple": AoRASceneLightsSimple, "AoRALightRestoreSimple": AoRALightRestoreSimple}
NODE_DISPLAY_NAME_MAPPINGS = {"AoRASceneLights": "AoRA Scene Lights Advanced",
                              "AoRALightRestore": "AoRA Light Restore Advanced (final step)",
                              "AoRASceneLightsSimple": "AoRA Scene Lights",
                              "AoRALightRestoreSimple": "AoRA Light Restore (final step)"}
