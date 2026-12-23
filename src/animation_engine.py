"""Deterministic 4-stage cinematic animation engine for TARIKA ASCII Portrait Reveal."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import PortraitConfig
from .image_processor import ProcessedPortrait
from .typography import WordSpan, create_atlas, extract_word_spans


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


class TarikaAnimationEngine:
    """Animates every TARIKA word span across 4 stages into the exact final portrait."""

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

        # Precompute exact final portrait buffer (for instant Stage 4 rendering & sanity check)
        self.final_frame = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        for sp in self.spans:
            y0, x0 = sp.final_y, sp.final_x
            self.final_frame[y0 : y0 + sp.height, x0 : x0 + sp.width] = sp.target_patch

        # Incremental settled cache for flicker-free, fast playback
        self._settled = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        self._frame_buf = np.zeros((self.canvas_h, self.canvas_w), dtype=np.float32)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def _build_choreography(self) -> list[_Particle]:
        """Assign smooth curved Bezier paths and layered emotional reveal timing."""
        cfg = self.cfg
        p = self.portrait
        rng = self.rng

        face_cx = p.offset_x + p.portrait_w * 0.50
        face_cy = p.offset_y + p.portrait_h * 0.52
        rx = max(1.0, p.portrait_w * 0.52)
        ry = max(1.0, p.portrait_h * 0.54)

        # Pick 18 widely spaced pioneer full "TARIKA" words for minimal Stage 1 awakening
        full_candidates = [
            i for i, sp in enumerate(self.spans)
            if sp.is_full_word
        ]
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
            # Soft center emphasis only (avoids mechanical donut/hole artifact)
            focus_t = max(0.0, min(1.0, 1.0 - face_dist / 1.35))
            lum_norm = max(0.0, min(1.0, sp.mean_lum / 255.0))
            # Smooth organic wave field so words gather like living mist across the canvas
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
                # First 12 pioneers awaken letter-by-letter (T -> A -> R -> I -> K -> A)
                letter_stagger = 0.075 if rank < 12 else 0.03
            else:
                # Organic blended reveal:
                # - No harsh circular hole or rectangular border popping in early
                # - Subtle bias so structure emerges everywhere simultaneously while
                #   the finest facial highlights (eyes, smile, catchlights) finish last
                mix_start = float(rng.random())
                t_start = (
                    1.95
                    + 1.30 * mix_start
                    + 0.70 * wave
                    + 0.75 * focus_t
                    + float(rng.uniform(-0.25, 0.35))
                )
                t_start = max(1.90, min(5.85, t_start))

                # Spread arrivals smoothly across 5.6s -> 11.75s (zero dead ring!)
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

            # Start positions: graceful wide distribution across dark canvas & outer rim
            angle = math.atan2(ny, nx) + float(rng.uniform(-0.55, 0.55))
            if is_pioneer:
                # Pioneers emerge softly across visible black darkness so opening is captivating
                sx = float(rng.uniform(160.0, self.canvas_w - 200.0))
                sy = float(rng.uniform(110.0, self.canvas_h - 120.0))
            else:
                mode_roll = float(rng.random())
                if mode_roll < 0.58:
                    # Sweep inward from wide outer dark margins & off-screen edges
                    radius_x = float(rng.uniform(self.canvas_w * 0.40, self.canvas_w * 0.64))
                    radius_y = float(rng.uniform(self.canvas_h * 0.40, self.canvas_h * 0.64))
                    sx = face_cx + math.cos(angle) * radius_x
                    sy = face_cy + math.sin(angle) * radius_y
                else:
                    # Softly emerge across the whole canvas like drifting starlight
                    sx = float(rng.uniform(-70.0, self.canvas_w + 40.0))
                    sy = float(rng.uniform(-50.0, self.canvas_h + 40.0))

            # Curved Bezier control point perpendicular to travel vector (organic ribbon swirl)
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

            # Subtle silver-white flight luminance foreshadowing tonal depth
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

        # Deterministic sort by arrival time keeps draw order clean & stable
        particles.sort(key=lambda pt: (pt.t_end, pt.t_start))
        return particles

    @staticmethod
    def _blit_subpixel_max(
        canvas: np.ndarray, sprite: np.ndarray, x: float, y: float
    ) -> None:
        """Composite a float32 sprite at sub-pixel (x, y) using max-blending to prevent flicker."""
        ch, cw = canvas.shape
        sh, sw = sprite.shape
        ix = math.floor(x)
        iy = math.floor(y)
        fx = x - ix
        fy = y - iy

        # Fast reject if entirely off-screen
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

        # Exact bilinear splat across (sh+1, sw+1) gives silky jitter-free motion
        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        shifted = np.zeros((sh + 1, sw + 1), dtype=np.float32)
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
        """Reset cached settled buffer to t = 0."""
        self._settled.fill(0.0)
        self._baked = [False] * len(self.particles)
        self._last_time = -1.0

    def render_frame(self, t: float) -> np.ndarray:
        """Render the exact grayscale uint8 frame (canvas_h, canvas_w) at timestamp t seconds."""
        t = max(0.0, min(self.cfg.duration, float(t)))

        # Fast path for Stage 4 final hold: guaranteed pixel-identical to static 1080p render
        if t >= self.cfg.stage3_end:
            self._last_time = t
            return np.clip(self.final_frame, 0.0, 255.0).astype(np.uint8)

        # If seeking backwards, reset settled cache cleanly
        if t < self._last_time:
            self.reset()

        settled = self._settled
        baked = self._baked
        particles = self.particles

        # First bake newly arrived words permanently onto settled layer (pixel-exact)
        for i, pt in enumerate(particles):
            if baked[i]:
                continue
            if t >= pt.t_end:
                sp = pt.span
                y0, x0 = sp.final_y, sp.final_x
                settled[y0 : y0 + sp.height, x0 : x0 + sp.width] = sp.target_patch
                baked[i] = True
            else:
                # particles are sorted by t_end, so remaining particles haven't arrived yet
                break

        np.copyto(self._frame_buf, settled)
        frame = self._frame_buf

        # Composite currently active moving TARIKA word ribbons
        for i, pt in enumerate(particles):
            if baked[i] or t < pt.t_start:
                continue
            sp = pt.span
            dur = max(1e-4, pt.t_end - pt.t_start)
            raw_u = (t - pt.t_start) / dur
            u = _ease_cinematic(raw_u)
            inv = 1.0 - u

            # Quadratic Bezier arc position
            px = inv * inv * pt.start_x + 2.0 * inv * u * pt.ctrl_x + u * u * sp.final_x
            py = inv * inv * pt.start_y + 2.0 * inv * u * pt.ctrl_y + u * u * sp.final_y

            # Smooth opacity fade-in and target luminance crossfade
            if pt.letter_stagger > 0.0 and (t - pt.t_start) < 1.6:
                # Stage 1 poetic awakening: individual letters fade in one by one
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
        """Return a human-readable stage name for the given timestamp."""
        if t < self.cfg.stage1_end:
            return "Stage 1 – Empty Screen"
        if t < self.cfg.stage2_end:
            return "Stage 2 – Characters Appearing"
        if t < self.cfg.stage3_end:
            return "Stage 3 – Face Formation"
        return "Stage 4 – Final Reveal"
