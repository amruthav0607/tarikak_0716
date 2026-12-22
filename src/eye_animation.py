"""Anatomical eye+brow+upper-nose crop, full-colour calibration, and closed-to-open eyelid rig."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


# Exact sub-pixel landmarks measured via MediaPipe FaceMesh on assets/source_portrait.png (232x207)
R_EYE_UPPER = np.array([
    [72.6, 110.5], [74.02, 109.52], [75.37, 108.48], [77.9, 107.06],
    [82.27, 106.0], [87.02, 106.11], [91.94, 107.76], [95.57, 110.33], [97.6, 112.1],
], dtype=np.float32)

R_EYE_LOWER = np.array([
    [72.6, 110.5], [74.78, 111.83], [76.67, 112.8], [79.52, 113.65],
    [83.89, 114.04], [88.42, 113.63], [92.87, 112.83], [95.83, 112.44], [97.6, 112.1],
], dtype=np.float32)

L_EYE_UPPER = np.array([
    [124.0, 111.8], [125.85, 110.1], [129.17, 107.39], [133.67, 105.45],
    [138.17, 104.97], [142.54, 105.58], [145.22, 106.77], [146.75, 107.67], [148.4, 108.5],
], dtype=np.float32)

L_EYE_LOWER = np.array([
    [124.0, 111.8], [125.75, 112.1], [128.56, 112.19], [132.8, 112.58],
    [137.11, 112.63], [141.37, 112.0], [144.2, 111.0], [146.15, 109.95], [148.4, 108.5],
], dtype=np.float32)

# Exact 16:9 crop framing both eyebrows, bindi, both eyes, and upper half of nose bridge
# Width = 120 px (x: 50 -> 170), Height = 67.5 px (y: 70 -> 137.5) => 1.7778 (exact 16:9)
EYE_CROP_X0 = 50.0
EYE_CROP_X1 = 170.0
EYE_CROP_Y0 = 70.0
EYE_CROP_Y1 = 137.5


@dataclass
class _EyeCurve:
    xs_grid: np.ndarray        # integer x pixels on full canvas covering this eye
    y_upper: np.ndarray        # open upper lid curve at xs_grid
    y_lower: np.ndarray        # open lower lid curve at xs_grid
    y_closed: np.ndarray       # natural resting closed eyelid seam at xs_grid
    y_lid_top: np.ndarray      # clean upper skin anchor safely ABOVE original dark lashes
    y_crease_base: np.ndarray  # soft natural upper crease anchor
    u_norm: np.ndarray         # [0, 1] across eye width (0=leftmost, 1=rightmost)
    taper: np.ndarray          # smooth corner taper (0 at corners, 1 in middle)
    skin_top: np.ndarray       # (len(xs), 3) RGB brow-bone skin sampled safely above lid
    skin_mid: np.ndarray       # (len(xs), 3) RGB warm eyelid dome skin
    lash_color: np.ndarray     # (3,) RGB soft natural dark-espresso eyelash colour
    crease_color: np.ndarray   # (3,) RGB subtle warm-brown crease shading
    lower_skin: np.ndarray     # (len(xs), 3) RGB skin below lower lid
    is_left_side: bool         # True for viewer-left eye (outer corner at u=0)


class EyesOnlyRig:
    """Full-screen 16:9 full-colour eyes + brows + upper-nose crop with natural eyelid animation."""

    def __init__(
        self,
        source_bgr: np.ndarray,
        out_w: int = 1920,
        out_h: int = 1080,
        saturation_boost: float = 1.22,
        gamma: float = 0.64,
        unsharp_amount: float = 0.72,
    ) -> None:
        self.out_w = out_w
        self.out_h = out_h
        self.saturation_boost = saturation_boost
        self.gamma = gamma

        crop_w = EYE_CROP_X1 - EYE_CROP_X0
        crop_h = EYE_CROP_Y1 - EYE_CROP_Y0
        self.sx = out_w / crop_w
        self.sy = out_h / crop_h

        # Exact proportional 16:9 crop mapped smoothly onto out_w x out_h (zero stretch)
        M = np.array([
            [self.sx, 0.0, -EYE_CROP_X0 * self.sx],
            [0.0, self.sy, -EYE_CROP_Y0 * self.sy],
        ], dtype=np.float32)
        base_bgr = cv2.warpAffine(
            source_bgr, M, (out_w, out_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Mild unsharp mask keeps iris, catchlights, lashes & brows razor-crisp through glyphs
        base_f = base_bgr.astype(np.float32)
        if unsharp_amount > 0.0:
            blur = cv2.GaussianBlur(base_f, (0, 0), 2.6)
            base_f = np.clip(base_f + unsharp_amount * (base_f - blur), 0.0, 255.0)

        # Full-colour calibration compensated for ~55% pure-black gaps inside monospaced letters
        base_rgb = cv2.cvtColor(np.clip(base_f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
        self.open_rgb = self._calibrate_color(base_rgb)

        # Smooth anatomical region mask isolating ONLY eyebrows, bindi, eyes, and upper half of nose
        self.region_mask = self._build_region_mask()

        # Precompute pixel-exact eyelid curves & real sampled skin/lash colours
        self.eyes = [
            self._build_eye_curve(R_EYE_UPPER, R_EYE_LOWER, is_left_side=True),
            self._build_eye_curve(L_EYE_UPPER, L_EYE_LOWER, is_left_side=False),
        ]

        # Precompute open & closed masked RGB frames
        self.open_masked = np.clip(self.open_rgb * self.region_mask[:, :, None], 0.0, 255.0)
        self.closed_masked = self.render_rgb(0.0)

    def _calibrate_color(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Keep natural skin, brow & eye colours rich and luminous against pure-black letter gaps."""
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * self.saturation_boost, 0.0, 255.0)
        v = hsv[:, :, 2] / 255.0
        # Subtle lift compensates for black spacing between monospaced TARIKA strokes
        v = np.power(np.clip(v, 0.0, 1.0), self.gamma)
        # Gentle S-curve keeps pupils dark & sclera/catchlights bright
        sc = v * v * (3.0 - 2.0 * v)
        v = 0.70 * v + 0.30 * sc
        hsv[:, :, 2] = np.clip(v * 255.0, 0.0, 255.0)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    def _to_canvas(self, pts: np.ndarray) -> np.ndarray:
        out = np.empty_like(pts, dtype=np.float32)
        out[:, 0] = (pts[:, 0] - EYE_CROP_X0) * self.sx
        out[:, 1] = (pts[:, 1] - EYE_CROP_Y0) * self.sy
        return out

    def _build_region_mask(self) -> np.ndarray:
        """Soft feathered mask isolating ONLY both brows, bindi, eyes, and upper half of nose."""
        w, h = self.out_w, self.out_h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sx_grid = EYE_CROP_X0 + xx / self.sx
        sy_grid = EYE_CROP_Y0 + yy / self.sy

        def soft_ellipse(cx: float, cy: float, rx: float, ry: float, p: float = 2.2) -> np.ndarray:
            d = np.sqrt((np.abs(sx_grid - cx) / rx) ** p + (np.abs(sy_grid - cy) / ry) ** p)
            return np.clip((1.16 - d) / 0.52, 0.0, 1.0)

        m_left = soft_ellipse(82.0, 100.5, 29.5, 21.5, p=2.4)
        m_right = soft_ellipse(139.0, 99.5, 29.5, 21.5, p=2.4)
        m_bridge = soft_ellipse(110.2, 95.5, 22.0, 20.5, p=2.0)
        # Upper half of nose bridge only (fades out cleanly well above nostrils at y=138+)
        m_nose = soft_ellipse(110.4, 117.5, 12.0, 14.5, p=2.2)

        mask = np.maximum.reduce([m_left, m_right, m_bridge, m_nose])

        # Clean soft lower cutoff well above nostrils, cheeks, mouth, and chin
        nose_x_prox = np.exp(-((sx_grid - 110.4) / 14.5) ** 2)
        y_cutoff = 119.5 + 10.5 * nose_x_prox
        bottom_fade = np.clip((y_cutoff + 4.5 - sy_grid) / 9.5, 0.0, 1.0)
        bottom_fade = bottom_fade * bottom_fade * (3.0 - 2.0 * bottom_fade)

        top_fade = np.clip((sy_grid - 73.5) / 12.5, 0.0, 1.0)
        top_fade = top_fade * top_fade * (3.0 - 2.0 * top_fade)

        left_fade = np.clip((sx_grid - 52.0) / 10.0, 0.0, 1.0)
        right_fade = np.clip((169.0 - sx_grid) / 10.0, 0.0, 1.0)
        side_fade = (left_fade * left_fade * (3.0 - 2.0 * left_fade)) * (
            right_fade * right_fade * (3.0 - 2.0 * right_fade)
        )

        combined = mask * bottom_fade * top_fade * side_fade
        combined = cv2.GaussianBlur(combined.astype(np.float32), (0, 0), sigmaX=30.0, sigmaY=24.0)
        return np.clip(combined, 0.0, 1.0)

    def _smooth_interp(self, pts_x: np.ndarray, pts_y: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Smooth overshoot-free curve pinning the exact eye corners."""
        lin = np.interp(xs, pts_x, pts_y)
        sigma = max(4.0, len(xs) * 0.036)
        ksize = int(sigma * 4) | 1
        smoothed = cv2.GaussianBlur(lin.reshape(1, -1).astype(np.float32), (ksize, 1), sigma).ravel()
        u = np.clip((xs - pts_x[0]) / max(1e-3, pts_x[-1] - pts_x[0]), 0.0, 1.0)
        pin = np.maximum(0.0, np.sin(math.pi * u)) ** 0.35
        return lin * (1.0 - pin) + smoothed * pin

    def _build_eye_curve(
        self, upper_src: np.ndarray, lower_src: np.ndarray, is_left_side: bool
    ) -> _EyeCurve:
        up = self._to_canvas(upper_src)
        lo = self._to_canvas(lower_src)

        x_min = float(up[0, 0])
        x_max = float(up[-1, 0])
        pad = 34.0
        ix0 = max(0, int(math.floor(x_min - pad)))
        ix1 = min(self.out_w - 1, int(math.ceil(x_max + pad)))
        xs = np.arange(ix0, ix1 + 1, dtype=np.float32)

        y_upper = self._smooth_interp(up[:, 0], up[:, 1], xs)
        y_lower = np.maximum(self._smooth_interp(lo[:, 0], lo[:, 1], xs), y_upper)

        u_norm = np.clip((xs - x_min) / max(1.0, x_max - x_min), 0.0, 1.0)
        taper = np.maximum(0.0, np.sin(math.pi * u_norm))
        taper_soft = np.power(taper, 0.72)

        eye_open_h = np.maximum(0.0, y_lower - y_upper)
        # Resting closed eyelid gently seats along the lower lash curve (zero white gap below!)
        y_closed = (0.08 * y_upper + 0.92 * y_lower) + 0.04 * eye_open_h * taper_soft

        # Anchor safely ABOVE original dark upper lash/liner band (~5.8 px in source space, below brow)
        lid_lift = 5.8 * self.sy
        y_lid_top = y_upper - lid_lift * (0.50 + 0.50 * taper_soft)
        y_crease_base = y_upper - (3.4 * self.sy) * (0.35 + 0.65 * taper_soft)

        # Sample authentic brow-bone skin (top) and warm upper-lid skin (mid) directly from photo
        skin_top = np.zeros((len(xs), 3), dtype=np.float32)
        skin_mid = np.zeros((len(xs), 3), dtype=np.float32)
        lower_skin = np.zeros((len(xs), 3), dtype=np.float32)

        for k, xi in enumerate(xs.astype(np.int32)):
            # Clean skin band right above eyelid crease & below eyebrow
            ya0 = int(np.clip(y_upper[k] - 7.8 * self.sy, 0, self.out_h - 3))
            ya1 = int(np.clip(y_upper[k] - 5.4 * self.sy, ya0 + 1, self.out_h - 2))
            skin_top[k] = np.median(self.open_rgb[ya0:ya1, xi], axis=0)

            # Warm pinkish-peach eyelid skin tone right above dark lash ink
            ym0 = int(np.clip(y_upper[k] - 5.0 * self.sy, 0, self.out_h - 3))
            ym1 = int(np.clip(y_upper[k] - 3.0 * self.sy, ym0 + 1, self.out_h - 2))
            skin_mid[k] = np.median(self.open_rgb[ym0:ym1, xi], axis=0)

            ly0 = int(np.clip(y_lower[k] + 2.2 * self.sy, 0, self.out_h - 2))
            ly1 = int(np.clip(y_lower[k] + 4.8 * self.sy, ly0 + 1, self.out_h - 1))
            lower_skin[k] = np.median(self.open_rgb[ly0:ly1, xi], axis=0)

        skin_top = cv2.GaussianBlur(skin_top.reshape(1, -1, 3), (0, 0), sigmaX=34.0, sigmaY=1.0).reshape(-1, 3)
        skin_mid = cv2.GaussianBlur(skin_mid.reshape(1, -1, 3), (0, 0), sigmaX=30.0, sigmaY=1.0).reshape(-1, 3)
        lower_skin = cv2.GaussianBlur(lower_skin.reshape(1, -1, 3), (0, 0), sigmaX=28.0, sigmaY=1.0).reshape(-1, 3)

        # Soft natural espresso-charcoal lash colour matched to the soft-focus portrait
        ref_skin = np.median(skin_mid[taper > 0.5], axis=0)
        lash_color = np.clip(ref_skin * 0.14 + np.array([12.0, 8.0, 7.0]), 8.0, 44.0).astype(np.float32)
        crease_color = (ref_skin * np.array([0.66, 0.58, 0.54])).astype(np.float32)

        return _EyeCurve(
            xs_grid=xs.astype(np.int32),
            y_upper=y_upper,
            y_lower=y_lower,
            y_closed=y_closed,
            y_lid_top=y_lid_top,
            y_crease_base=y_crease_base,
            u_norm=u_norm,
            taper=taper_soft,
            skin_top=skin_top,
            skin_mid=skin_mid,
            lash_color=lash_color,
            crease_color=crease_color,
            lower_skin=lower_skin,
            is_left_side=is_left_side,
        )

    def render_rgb(self, open_t: float) -> np.ndarray:
        """Render the full-screen RGB float32 frame for eyelid openness open_t in [0, 1]."""
        open_t = max(0.0, min(1.0, float(open_t)))
        if open_t >= 0.999:
            return self.open_masked.copy()

        canvas = self.open_rgb.copy()
        cover_strength = 1.0 - open_t

        for eye in self.eyes:
            xs = eye.xs_grid
            y_lid = eye.y_closed + (eye.y_upper - eye.y_closed) * open_t
            y_crease = eye.y_crease_base + (eye.y_closed - eye.y_upper) * 0.28 * cover_strength

            y0 = max(0, int(np.floor(eye.y_lid_top.min() - 28.0)))
            y1 = min(self.out_h, int(np.ceil(np.maximum(eye.y_lower.max(), eye.y_closed.max()) + 48.0)))
            x0, x1 = int(xs[0]), int(xs[-1]) + 1

            patch = canvas[y0:y1, x0:x1]
            yy = np.arange(y0, y1, dtype=np.float32)[:, None]

            y_top = eye.y_lid_top[None, :]
            y_m = y_lid[None, :]
            y_lo = eye.y_lower[None, :]
            y_cr = y_crease[None, :]
            taper = eye.taper[None, :]
            u_row = eye.u_norm[None, :]

            # Soft horizontal fade past inner/outer corners + Gaussian blur eliminates any hard seam
            h_mask = np.clip(taper / 0.14, 0.0, 1.0)
            h_mask = h_mask * h_mask * (3.0 - 2.0 * h_mask)

            # 1) Seamless eyelid skin covering original dark upper lashes + open eye
            lid_span = np.maximum(1.0, y_m - y_top)
            v_lid = np.clip((yy - y_top) / lid_span, 0.0, 1.0)

            top_blend = np.clip((yy - y_top) / np.maximum(26.0, 0.30 * lid_span), 0.0, 1.0)
            top_blend = top_blend * top_blend * (3.0 - 2.0 * top_blend)
            below_lid = np.clip((y_m + 14.0 - yy) / 18.0, 0.0, 1.0)
            cover_alpha = np.clip(cover_strength * 1.45, 0.0, 1.0)
            lid_alpha = top_blend * below_lid * h_mask * cover_alpha
            lid_alpha = cv2.GaussianBlur(lid_alpha.astype(np.float32), (0, 0), sigmaX=12.0, sigmaY=8.0)

            # Blend real brow-bone + warm eyelid tone so colour matches surrounding eye socket naturally
            v_grad = np.power(v_lid, 0.90)[:, :, None]
            lid_tone_mix = 0.35 * eye.skin_top[None, :, :] + 0.65 * eye.skin_mid[None, :, :]
            base_lid = eye.skin_top[None, :, :] * (1.0 - v_grad) + lid_tone_mix * v_grad
            dome_shade = (
                0.90
                + 0.13 * np.sin(math.pi * np.clip((v_lid - 0.10) / 0.88, 0.0, 1.0))
                - 0.10 * (1.0 - np.clip(taper, 0.0, 1.0))
                - 0.10 * np.exp(-((y_m - yy) / 26.0) ** 2) * cover_strength
            )
            lid_col = base_lid * dome_shade[:, :, None]

            # Subtle, wide, lens-soft moving upper eyelid crease fold
            cr_dist = np.abs(yy - y_cr)
            cr_w = np.exp(-(cr_dist / (20.0 + 5.0 * cover_strength)) ** 2) * np.power(taper, 1.2)
            cr_strength = (0.28 * cover_strength) * cr_w
            lid_col = lid_col * (1.0 - cr_strength[:, :, None]) + eye.crease_color[None, None, :] * cr_strength[:, :, None]

            # Smoothly merge lower lash margin into lower skin when fully closed (zero sliver!)
            close_seal = np.clip((0.36 - open_t) / 0.36, 0.0, 1.0)
            close_seal = close_seal * close_seal * (3.0 - 2.0 * close_seal)
            if close_seal > 0.0:
                seal_top = np.clip((yy - (y_m - 12.0)) / 16.0, 0.0, 1.0)
                seal_bot = np.clip((y_lo + 38.0 - yy) / 34.0, 0.0, 1.0)
                seal_a = cv2.GaussianBlur(
                    (seal_top * seal_bot * h_mask * close_seal).astype(np.float32),
                    (0, 0), sigmaX=14.0, sigmaY=10.0,
                )
                patch[:] = (
                    patch * (1.0 - seal_a[:, :, None])
                    + (eye.lower_skin[None, :, :] * 0.96) * seal_a[:, :, None]
                )

            patch[:] = patch * (1.0 - lid_alpha[:, :, None]) + lid_col * lid_alpha[:, :, None]

            # 2) Subtle 3D cast shadow beneath the moving upper eyelid while opening
            shadow_fade = math.sin(math.pi * max(0.0, min(1.0, open_t))) ** 0.72
            if shadow_fade > 0.01:
                dist_below = yy - y_m
                sh_mask = (dist_below > -3.0).astype(np.float32) * np.exp(-np.maximum(0.0, dist_below) / 26.0)
                sh_alpha = cv2.GaussianBlur(
                    ((0.46 * shadow_fade) * sh_mask * h_mask).astype(np.float32),
                    (0, 0), sigmaX=10.0, sigmaY=6.0,
                )
                patch[:] = patch * (1.0 - sh_alpha[:, :, None])

            # 3) Lens-soft feathered natural eyelash band matching soft-focus photo depth
            outer_bias = (1.0 - u_row) if eye.is_left_side else u_row
            lash_sigma = (11.0 + 5.5 * outer_bias + 3.5 * cover_strength) * np.power(
                np.clip(taper, 0.0, 1.0), 0.45
            )
            lash_center = y_m + 1.5 * cover_strength * taper
            lash_dist = (yy - lash_center) / np.maximum(2.5, lash_sigma)
            lash_core = np.exp(-lash_dist * lash_dist * 1.05) * np.clip(taper / 0.14, 0.0, 1.0)
            lash_weight = np.clip(1.0 - (open_t ** 2.2), 0.0, 1.0) * 0.80
            lash_alpha = cv2.GaussianBlur(
                (lash_core * lash_weight).astype(np.float32), (0, 0), sigmaX=8.0, sigmaY=5.5
            )
            patch[:] = patch * (1.0 - lash_alpha[:, :, None]) + eye.lash_color[None, None, :] * lash_alpha[:, :, None]

            canvas[y0:y1, x0:x1] = patch

        return np.clip(canvas * self.region_mask[:, :, None], 0.0, 255.0)
