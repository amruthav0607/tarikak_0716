"""Deterministic animation engines for TARIKA ASCII Portrait Reveal (full-face & full-colour eyes)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import PortraitConfig, resolve_font_path
from .eye_animation import EyesOnlyRig
from .image_processor import ProcessedPortrait
from .typography import (
    GlyphAtlas,
    WordSpan,
    build_grid_mask_and_chars,
    create_atlas,
    extract_word_spans,
)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _ease_cinematic(t: float) -> float:
    """Silky launch with velvet deceleration into final pixel-exact position."""
    t = max(0.0, min(1.0, t))
    e_in_out = 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
    e_out_quart = 1.0 - (1.0 - t) ** 4
    return 0.30 * e_in_out + 0.70 * e_out_quart


def _ease_eye_open(t: float) -> float:
    """Natural human eyelid opening: gentle lift, smooth sweep, soft resting settle."""
    t = max(0.0, min(1.0, t))
    # Smooth quintic blend with gentle start (no mechanical linear snap or overshoot)
    s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    return 0.65 * s + 0.35 * (1.0 - (1.0 - t) ** 2.6)


@dataclass
class _Particle:
    span: WordSpan
    start_x: float
    start_y: float
    ctrl_x: float
    ctrl_y: float
    t_start: float
    t_end: float
    flight_lum: float
    is_pioneer: bool
    letter_stagger: float  # >0 for Stage 1 words whose letters awaken one by one


@dataclass
class _ColorWordParticle:
    text: str
    final_x: int
    final_y: int
    width: int
    height: int
    glyph_mask: np.ndarray        # float32 (cell_h, width) in [0, 1]
    letter_masks: list[np.ndarray]
    target_rgb_patch: np.ndarray  # float32 (cell_h, width, 3) closed-eye final lit RGB
    flight_color: np.ndarray      # float32 (3,) natural luminous RGB colour during flight
    start_x: float
    start_y: float
    ctrl_x: float
    ctrl_y: float
    t_start: float
    t_end: float
    is_pioneer: bool
    letter_stagger: float


class TarikaAnimationEngine:
    """Preserved original full-face grayscale 4-stage Bezier word-ribbon engine."""

    def __init__(self, portrait: ProcessedPortrait, cfg: PortraitConfig) -> None:
        self.portrait = portrait
        self.cfg = cfg
        self.canvas_w = cfg.canvas_w
        self.canvas_h = cfg.canvas_h

        self.atlas = create_atlas(cfg, scale=1)
        self.spans = extract_word_spans(
            rows=portrait.rows,
            cols=portrait.cols,
            offset_x=portrait.offset_x,
            offset_y=portrait.offset_y,
            atlas=self.atlas,
            luminance_px=portrait.luminance_px,
            word=cfg.word,
            row_stagger=cfg.row_stagger,
        )

        self.rng = np.random.default_rng(cfg.random_seed)
        self.particles = self._build_choreography()

        self.final_frame = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        for sp in self.spans:
            y0, x0 = sp.final_y, sp.final_x
            self.final_frame[y0 : y0 + sp.height, x0 : x0 + sp.width] = sp.target_patch

        self._settled = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        self._frame_buf = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def _build_choreography(self) -> list[_Particle]:
        cfg = self.cfg
        p = self.portrait
        rng = self.rng

        face_cx = p.offset_x + p.portrait_w * 0.50
        face_cy = p.offset_y + p.portrait_h * 0.52
        rx = max(1.0, p.portrait_w * 0.52)
        ry = max(1.0, p.portrait_h * 0.54)

        full_candidates = [i for i, sp in enumerate(self.spans) if sp.is_full_word]
        rng.shuffle(full_candidates)
        pioneer_indices: list[int] = []
        min_dist_sq = 155.0 ** 2
        for idx in full_candidates:
            sp = self.spans[idx]
            ok = True
            for chosen in pioneer_indices:
                csp = self.spans[chosen]
                dx = sp.final_x - csp.final_x
                dy = sp.final_y - csp.final_y
                if dx * dx + dy * dy < min_dist_sq:
                    ok = False
                    break
            if ok:
                pioneer_indices.append(idx)
            if len(pioneer_indices) == 18:
                break
        pioneer_rank = {idx: r for r, idx in enumerate(pioneer_indices)}

        particles: list[_Particle] = []
        for idx, sp in enumerate(self.spans):
            cx_sp = sp.final_x + sp.width * 0.5
            cy_sp = sp.final_y + sp.height * 0.5
            nx = (cx_sp - face_cx) / rx
            ny = (cy_sp - face_cy) / ry
            face_dist = math.sqrt((nx * 1.10) ** 2 + (ny * 1.05) ** 2)
            focus_t = max(0.0, min(1.0, 1.0 - face_dist / 1.35))
            lum_norm = max(0.0, min(1.0, sp.mean_lum / 255.0))
            wave = (
                0.5
                + 0.25 * math.sin(nx * 3.1 + ny * 2.3)
                + 0.25 * math.cos(nx * 2.2 - ny * 3.4)
            )

            is_pioneer = idx in pioneer_rank
            if is_pioneer:
                rank = pioneer_rank[idx]
                t_start = 0.22 + rank * 0.10
                flight_dur = float(rng.uniform(4.4, 5.8))
                t_end = min(cfg.stage2_end + 1.4, t_start + flight_dur)
                letter_stagger = 0.075 if rank < 12 else 0.03
            else:
                mix_start = float(rng.random())
                t_start = (
                    1.95
                    + 1.30 * mix_start
                    + 0.70 * wave
                    + 0.75 * focus_t
                    + float(rng.uniform(-0.25, 0.35))
                )
                t_start = max(1.90, min(5.85, t_start))

                mix_end = float(rng.random())
                t_end = (
                    5.60
                    + 3.80 * mix_end
                    + 0.90 * wave
                    + 0.70 * focus_t
                    + 0.75 * lum_norm
                    + float(rng.uniform(-0.30, 0.30))
                )
                min_dur = 2.8 + float(rng.uniform(0.0, 1.3))
                t_end = max(t_start + min_dur, t_end)
                t_end = min(cfg.stage3_end - 0.04, t_end)
                t_start = min(t_start, t_end - 2.2)
                letter_stagger = 0.0

            angle = math.atan2(ny, nx) + float(rng.uniform(-0.55, 0.55))
            if is_pioneer:
                sx = float(rng.uniform(160.0, self.canvas_w - 200.0))
                sy = float(rng.uniform(110.0, self.canvas_h - 120.0))
            else:
                if float(rng.random()) < 0.58:
                    radius_x = float(rng.uniform(self.canvas_w * 0.40, self.canvas_w * 0.64))
                    radius_y = float(rng.uniform(self.canvas_h * 0.40, self.canvas_h * 0.64))
                    sx = face_cx + math.cos(angle) * radius_x
                    sy = face_cy + math.sin(angle) * radius_y
                else:
                    sx = float(rng.uniform(-70.0, self.canvas_w + 40.0))
                    sy = float(rng.uniform(-50.0, self.canvas_h + 40.0))

            dx = sp.final_x - sx
            dy = sp.final_y - sy
            chord = math.hypot(dx, dy) + 1e-5
            perp_x, perp_y = -dy / chord, dx / chord
            swirl_sign = 1.0 if ((sp.final_x >= face_cx) ^ (sp.final_y >= face_cy)) else -1.0
            if rng.random() < 0.30:
                swirl_sign = -swirl_sign
            bend = min(240.0, chord * float(rng.uniform(0.10, 0.30))) * swirl_sign
            ctrl_x = (sx + sp.final_x) * 0.5 + perp_x * bend
            ctrl_y = (sy + sp.final_y) * 0.5 + perp_y * bend

            flight_lum = 128.0 + 96.0 * (lum_norm ** 0.70)
            if is_pioneer:
                flight_lum = max(flight_lum, 232.0)

            particles.append(
                _Particle(
                    span=sp,
                    start_x=sx,
                    start_y=sy,
                    ctrl_x=ctrl_x,
                    ctrl_y=ctrl_y,
                    t_start=t_start,
                    t_end=t_end,
                    flight_lum=flight_lum,
                    is_pioneer=is_pioneer,
                    letter_stagger=letter_stagger,
                )
            )

        particles.sort(key=lambda pt: (pt.t_end, pt.t_start))
        return particles

    @staticmethod
    def _blit_subpixel_max(
        canvas: np.ndarray, sprite: np.ndarray, x: float, y: float
    ) -> None:
        ch, cw = canvas.shape[:2]
        sh, sw = sprite.shape[:2]
        ix = math.floor(x)
        iy = math.floor(y)
        fx = x - ix
        fy = y - iy

        if ix >= cw or iy >= ch or ix + sw + 1 <= 0 or iy + sh + 1 <= 0:
            return

        if fx < 1e-4 and fy < 1e-4:
            dst_x0 = max(0, ix)
            dst_y0 = max(0, iy)
            dst_x1 = min(cw, ix + sw)
            dst_y1 = min(ch, iy + sh)
            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                return
            sx0, sy0 = dst_x0 - ix, dst_y0 - iy
            sx1, sy1 = sx0 + (dst_x1 - dst_x0), sy0 + (dst_y1 - dst_y0)
            np.maximum(
                canvas[dst_y0:dst_y1, dst_x0:dst_x1],
                sprite[sy0:sy1, sx0:sx1],
                out=canvas[dst_y0:dst_y1, dst_x0:dst_x1],
            )
            return

        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        shifted_shape = (sh + 1, sw + 1) if sprite.ndim == 2 else (sh + 1, sw + 1, sprite.shape[2])
        shifted = np.zeros(shifted_shape, dtype=np.float32)
        shifted[:sh, :sw] += sprite * w00
        shifted[:sh, 1:] += sprite * w10
        shifted[1:, :sw] += sprite * w01
        shifted[1:, 1:] += sprite * w11

        dst_x0 = max(0, ix)
        dst_y0 = max(0, iy)
        dst_x1 = min(cw, ix + sw + 1)
        dst_y1 = min(ch, iy + sh + 1)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return
        sx0, sy0 = dst_x0 - ix, dst_y0 - iy
        sx1, sy1 = sx0 + (dst_x1 - dst_x0), sy0 + (dst_y1 - dst_y0)
        np.maximum(
            canvas[dst_y0:dst_y1, dst_x0:dst_x1],
            shifted[sy0:sy1, sx0:sx1],
            out=canvas[dst_y0:dst_y1, dst_x0:dst_x1],
        )

    def reset(self) -> None:
        self._settled.fill(0.0)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def render_frame(self, t: float) -> np.ndarray:
        t = max(0.0, min(self.cfg.duration, float(t)))
        if t >= self.cfg.stage3_end:
            self._last_time = t
            return np.clip(self.final_frame, 0.0, 255.0).astype(np.uint8)

        if t < self._last_time:
            self.reset()

        settled = self._settled
        baked = self._baked
        particles = self.particles

        for i, pt in enumerate(particles):
            if baked[i]:
                continue
            if t >= pt.t_end:
                sp = pt.span
                y0, x0 = sp.final_y, sp.final_x
                settled[y0 : y0 + sp.height, x0 : x0 + sp.width] = sp.target_patch
                baked[i] = True
            else:
                break

        np.copyto(self._frame_buf, settled)
        frame = self._frame_buf

        for i, pt in enumerate(particles):
            if baked[i] or t < pt.t_start:
                continue
            sp = pt.span
            dur = max(1e-4, pt.t_end - pt.t_start)
            raw_u = (t - pt.t_start) / dur
            u = _ease_cinematic(raw_u)
            inv = 1.0 - u

            px = inv * inv * pt.start_x + 2.0 * inv * u * pt.ctrl_x + u * u * sp.final_x
            py = inv * inv * pt.start_y + 2.0 * inv * u * pt.ctrl_y + u * u * sp.final_y

            if pt.letter_stagger > 0.0 and (t - pt.t_start) < 1.6:
                sprite = np.zeros_like(sp.glyph_mask)
                cw = self.atlas.cell_w
                dt = t - pt.t_start
                for k, lmask in enumerate(sp.letter_masks):
                    lf = _smoothstep(k * pt.letter_stagger, k * pt.letter_stagger + 0.45, dt)
                    if lf > 0.0:
                        sprite[:, k * cw : (k + 1) * cw] = lmask * (pt.flight_lum * lf)
            else:
                fade_in = _smoothstep(0.0, 0.14, raw_u)
                blend = _smoothstep(0.50, 0.96, raw_u)
                if blend <= 0.001:
                    sprite = sp.glyph_mask * (pt.flight_lum * fade_in)
                else:
                    flight = sp.glyph_mask * (pt.flight_lum * fade_in)
                    sprite = flight * (1.0 - blend) + sp.target_patch * blend

            self._blit_subpixel_max(frame, sprite, px, py)

        self._last_time = t
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)

    def get_stage_label(self, t: float) -> str:
        if t < self.cfg.stage1_end:
            return "Stage 1 – Empty Screen"
        if t < self.cfg.stage2_end:
            return "Stage 2 – Characters Appearing"
        if t < self.cfg.stage3_end:
            return "Stage 3 – Face Formation"
        return "Stage 4 – Final Reveal"


class TarikaEyesColorEngine:
    """Full-screen, full-colour TARIKA animation: gather closed eyes -> smoothly open eyes -> hold."""

    def __init__(self, source_bgr: np.ndarray, cfg: PortraitConfig) -> None:
        self.cfg = cfg
        self.canvas_w = cfg.canvas_w
        self.canvas_h = cfg.canvas_h
        self.word = cfg.word

        font_path = resolve_font_path(cfg)
        self.atlas = GlyphAtlas(
            font_path=font_path,
            font_size=cfg.eyes_font_size,
            cell_w=cfg.eyes_cell_w,
            cell_h=cfg.eyes_cell_h,
            word=cfg.word,
        )
        self.rows = cfg.canvas_h // cfg.eyes_cell_h
        self.cols = cfg.canvas_w // cfg.eyes_cell_w
        self.grid_h = self.rows * cfg.eyes_cell_h
        self.grid_w = self.cols * cfg.eyes_cell_w
        self.offset_x = (cfg.canvas_w - self.grid_w) // 2
        self.offset_y = (cfg.canvas_h - self.grid_h) // 2

        grid_mask, self.char_rows = build_grid_mask_and_chars(
            self.rows, self.cols, self.atlas, cfg.word, cfg.row_stagger
        )
        self.full_mask = np.zeros((cfg.canvas_h, cfg.canvas_w), dtype=np.float32)
        self.full_mask[
            self.offset_y : self.offset_y + self.grid_h,
            self.offset_x : self.offset_x + self.grid_w,
        ] = grid_mask

        # Anatomical full-colour eyes + brows + upper-nose rig
        self.rig = EyesOnlyRig(source_bgr, out_w=cfg.canvas_w, out_h=cfg.canvas_h)
        self.closed_art_f32 = self.rig.closed_masked * self.full_mask[:, :, None]
        self.open_art_f32 = self.rig.open_masked * self.full_mask[:, :, None]
        self.closed_art_u8 = np.clip(self.closed_art_f32, 0.0, 255.0).astype(np.uint8)
        self.open_art_u8 = np.clip(self.open_art_f32, 0.0, 255.0).astype(np.uint8)

        self.rng = np.random.default_rng(cfg.random_seed)
        self.particles = self._build_eye_choreography()

        self._settled = np.zeros((cfg.canvas_h, cfg.canvas_w, 3), dtype=np.float32)
        self._frame_buf = np.zeros((cfg.canvas_h, cfg.canvas_w, 3), dtype=np.float32)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def _build_eye_choreography(self) -> list[_ColorWordParticle]:
        cfg = self.cfg
        word = cfg.word
        wlen = len(word)
        cw, ch = self.atlas.cell_w, self.atlas.cell_h
        closed_rgb = self.rig.closed_masked
        rng = self.rng

        # Slice grid rows into intact TARIKA word spans, skipping pure-black void cells
        raw_spans: list[tuple[str, int, int, int, np.ndarray, list[np.ndarray], np.ndarray, bool]] = []
        for r in range(self.rows):
            phase = (r * cfg.row_stagger) % wlen
            y_canvas = self.offset_y + r * ch
            c = 0
            while c < self.cols:
                idx_in_word = (c + phase) % wlen
                take = min(wlen - idx_in_word, self.cols - c)
                text = "".join(word[(c + k + phase) % wlen] for k in range(take))
                x_canvas = self.offset_x + c * cw
                w_px = take * cw
                rgb_patch = closed_rgb[y_canvas : y_canvas + ch, x_canvas : x_canvas + w_px]
                if float(rgb_patch.max()) > 1.5:
                    gmask = self.atlas.render_text_mask(text)
                    lmasks = [self.atlas.glyphs[ch_c] for ch_c in text]
                    target_patch = gmask[:, :, None] * rgb_patch
                    is_full = (take == wlen and text == word)
                    raw_spans.append((text, x_canvas, y_canvas, w_px, gmask, lmasks, target_patch, is_full))
                c += take

        # Choose 18 spaced-out visible full "TARIKA" pioneers for the poetic dark opening
        full_idxs = [
            i for i, item in enumerate(raw_spans)
            if item[7] and float(item[6].max()) > 85.0
        ]
        rng.shuffle(full_idxs)
        pioneer_ids: list[int] = []
        min_d2 = 180.0 ** 2
        for idx in full_idxs:
            _, x, y, w_px, _, _, _, _ = raw_spans[idx]
            ok = True
            for cid in pioneer_ids:
                _, cx0, cy0, _, _, _, _, _ = raw_spans[cid]
                if (x - cx0) ** 2 + (y - cy0) ** 2 < min_d2:
                    ok = False
                    break
            if ok:
                pioneer_ids.append(idx)
            if len(pioneer_ids) == 18:
                break
        pioneer_rank = {idx: rk for rk, idx in enumerate(pioneer_ids)}

        cx_mid = self.canvas_w * 0.50
        cy_mid = self.canvas_h * 0.49
        particles: list[_ColorWordParticle] = []

        for idx, (text, fx, fy, w_px, gmask, lmasks, target_patch, _) in enumerate(raw_spans):
            cx_sp = fx + w_px * 0.5
            cy_sp = fy + ch * 0.5
            nx = (cx_sp - cx_mid) / (self.canvas_w * 0.5)
            ny = (cy_sp - cy_mid) / (self.canvas_h * 0.5)

            # Natural average RGB of this span gives authentic colour even while gliding inward
            mean_rgb = target_patch.reshape(-1, 3).mean(axis=0)
            # Divide by approximate glyph fill (~0.42) so moving letters shine cleanly in colour
            mean_rgb = np.clip(mean_rgb / 0.42, 0.0, 255.0)
            peak_c = float(mean_rgb.max())
            if peak_c > 1.0:
                boost = min(2.2, max(1.0, 185.0 / peak_c))
                flight_col = np.clip(mean_rgb * boost, 0.0, 255.0).astype(np.float32)
            else:
                flight_col = np.array([150.0, 118.0, 96.0], dtype=np.float32)

            wave = (
                0.5
                + 0.25 * math.sin(nx * 3.0 + ny * 2.5)
                + 0.25 * math.cos(nx * 2.3 - ny * 3.2)
            )
            dist = math.sqrt(nx * nx + ny * ny)
            focus_t = max(0.0, min(1.0, 1.0 - dist / 1.25))

            is_pioneer = idx in pioneer_rank
            if is_pioneer:
                rank = pioneer_rank[idx]
                t_start = 0.20 + rank * 0.08
                t_end = min(cfg.eyes_gather_end - 0.5, t_start + float(rng.uniform(3.4, 4.4)))
                letter_stagger = 0.065 if rank < 12 else 0.025
                flight_col = np.clip(flight_col * 1.15, 0.0, 255.0)
            else:
                t_start = (
                    1.45
                    + 1.10 * float(rng.random())
                    + 0.55 * wave
                    + 0.50 * focus_t
                    + float(rng.uniform(-0.20, 0.25))
                )
                t_start = max(1.40, min(4.10, t_start))

                t_end = (
                    3.75
                    + 2.00 * float(rng.random())
                    + 0.45 * wave
                    + 0.30 * focus_t
                    + float(rng.uniform(-0.20, 0.20))
                )
                t_end = max(t_start + 1.85, t_end)
                t_end = min(cfg.eyes_gather_end - 0.04, t_end)
                t_start = min(t_start, t_end - 1.50)
                letter_stagger = 0.0

            angle = math.atan2(ny, nx) + float(rng.uniform(-0.55, 0.55))
            if is_pioneer:
                sx = float(rng.uniform(120.0, self.canvas_w - 180.0))
                sy = float(rng.uniform(80.0, self.canvas_h - 100.0))
            elif float(rng.random()) < 0.60:
                rx = float(rng.uniform(self.canvas_w * 0.44, self.canvas_w * 0.66))
                ry = float(rng.uniform(self.canvas_h * 0.44, self.canvas_h * 0.68))
                sx = cx_mid + math.cos(angle) * rx
                sy = cy_mid + math.sin(angle) * ry
            else:
                sx = float(rng.uniform(-60.0, self.canvas_w + 40.0))
                sy = float(rng.uniform(-40.0, self.canvas_h + 40.0))

            dx, dy = fx - sx, fy - sy
            chord = math.hypot(dx, dy) + 1e-5
            perp_x, perp_y = -dy / chord, dx / chord
            swirl_sign = 1.0 if ((fx >= cx_mid) ^ (fy >= cy_mid)) else -1.0
            if rng.random() < 0.30:
                swirl_sign = -swirl_sign
            bend = min(220.0, chord * float(rng.uniform(0.10, 0.28))) * swirl_sign
            ctrl_x = (sx + fx) * 0.5 + perp_x * bend
            ctrl_y = (sy + fy) * 0.5 + perp_y * bend

            particles.append(
                _ColorWordParticle(
                    text=text,
                    final_x=fx,
                    final_y=fy,
                    width=w_px,
                    height=ch,
                    glyph_mask=gmask,
                    letter_masks=lmasks,
                    target_rgb_patch=target_patch,
                    flight_color=flight_col,
                    start_x=sx,
                    start_y=sy,
                    ctrl_x=ctrl_x,
                    ctrl_y=ctrl_y,
                    t_start=t_start,
                    t_end=t_end,
                    is_pioneer=is_pioneer,
                    letter_stagger=letter_stagger,
                )
            )

        particles.sort(key=lambda pt: (pt.t_end, pt.t_start))
        return particles

    def reset(self) -> None:
        self._settled.fill(0.0)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def render_frame(self, t: float) -> np.ndarray:
        """Render full-screen RGB uint8 frame (1080, 1920, 3) at timestamp t seconds."""
        cfg = self.cfg
        t = max(0.0, min(cfg.duration, float(t)))

        # Final stage: both eyes completely open in full natural colour
        if t >= cfg.eyes_open_end:
            self._last_time = t
            return self.open_art_u8

        # Opening animation: smooth anatomical eyelid lift rendered strictly through TARIKA glyphs
        if t >= cfg.eyes_open_start:
            raw_open = (t - cfg.eyes_open_start) / max(1e-4, cfg.eyes_open_end - cfg.eyes_open_start)
            open_t = _ease_eye_open(raw_open)
            rgb = self.rig.render_rgb(open_t)
            art = rgb * self.full_mask[:, :, None]
            self._last_time = t
            return np.clip(art, 0.0, 255.0).astype(np.uint8)

        # Peaceful closed-eyes hold before opening begins
        if t >= cfg.eyes_gather_end:
            self._last_time = t
            return self.closed_art_u8

        # Stage 1 & 2: Gather thousands of full-colour TARIKA words into closed eyes
        if t < self._last_time:
            self.reset()

        settled = self._settled
        baked = self._baked
        particles = self.particles
        cw = self.atlas.cell_w

        for i, pt in enumerate(particles):
            if baked[i]:
                continue
            if t >= pt.t_end:
                y0, x0 = pt.final_y, pt.final_x
                settled[y0 : y0 + pt.height, x0 : x0 + pt.width] = pt.target_rgb_patch
                baked[i] = True
            else:
                break

        np.copyto(self._frame_buf, settled)
        frame = self._frame_buf

        for i, pt in enumerate(particles):
            if baked[i] or t < pt.t_start:
                continue
            dur = max(1e-4, pt.t_end - pt.t_start)
            raw_u = (t - pt.t_start) / dur
            u = _ease_cinematic(raw_u)
            inv = 1.0 - u

            px = inv * inv * pt.start_x + 2.0 * inv * u * pt.ctrl_x + u * u * pt.final_x
            py = inv * inv * pt.start_y + 2.0 * inv * u * pt.ctrl_y + u * u * pt.final_y

            if pt.letter_stagger > 0.0 and (t - pt.t_start) < 1.5:
                sprite = np.zeros((pt.height, pt.width, 3), dtype=np.float32)
                dt = t - pt.t_start
                for k, lmask in enumerate(pt.letter_masks):
                    lf = _smoothstep(k * pt.letter_stagger, k * pt.letter_stagger + 0.42, dt)
                    if lf > 0.0:
                        sprite[:, k * cw : (k + 1) * cw, :] = (
                            lmask[:, :, None] * (pt.flight_color * lf)[None, None, :]
                        )
            else:
                fade_in = _smoothstep(0.0, 0.14, raw_u)
                blend = _smoothstep(0.48, 0.96, raw_u)
                flight = pt.glyph_mask[:, :, None] * (pt.flight_color * fade_in)[None, None, :]
                if blend <= 0.001:
                    sprite = flight
                else:
                    sprite = flight * (1.0 - blend) + pt.target_rgb_patch * blend

            TarikaAnimationEngine._blit_subpixel_max(frame, sprite, px, py)

        self._last_time = t
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)

    def get_stage_label(self, t: float) -> str:
        cfg = self.cfg
        if t < cfg.eyes_stage1_end:
            return "Stage 1 - Awakening"
        if t < cfg.eyes_gather_end:
            return "Stage 2 - Gathering Closed Eyes"
        if t < cfg.eyes_open_start:
            return "Stage 3 - Eyes Closed"
        if t < cfg.eyes_open_end:
            return "Stage 4 - Eyes Opening"
        return "Stage 5 - Eyes Open Reveal"
