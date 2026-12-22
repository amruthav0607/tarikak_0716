"""High-resolution static TARIKA ASCII portrait renderer."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PortraitConfig
from .image_processor import ProcessedPortrait, compute_luminance_at_scale
from .typography import build_grid_mask_and_chars, create_atlas


@dataclass
class StaticPortraitOutputs:
    portrait_1080p: np.ndarray     # (canvas_h, canvas_w) uint8
    portrait_tight: np.ndarray     # (portrait_h, portrait_w) uint8
    portrait_highres: np.ndarray   # (portrait_h*s, portrait_w*s) uint8
    detail_crop: np.ndarray        # zoomed eye/nose/smile crop proving pure TARIKA text
    char_count: int
    full_word_equiv: float


def render_static_portraits(
    portrait: ProcessedPortrait, cfg: PortraitConfig
) -> StaticPortraitOutputs:
    """Render the exact final TARIKA portraits (1080p, tight 1x, high-res 2x, detail crop)."""
    # 1x canvas (matches video final frame pixel-for-pixel)
    atlas_1x = create_atlas(cfg, scale=1)
    mask_1x, _ = build_grid_mask_and_chars(
        portrait.rows, portrait.cols, atlas_1x, cfg.word, cfg.row_stagger
    )
    tight_1x = np.clip(mask_1x * portrait.luminance_px, 0.0, 255.0).astype(np.uint8)

    canvas_1080p = np.zeros((cfg.canvas_h, cfg.canvas_w), dtype=np.uint8)
    canvas_1080p[
        portrait.offset_y : portrait.offset_y + portrait.portrait_h,
        portrait.offset_x : portrait.offset_x + portrait.portrait_w,
    ] = tight_1x

    # 2x high-resolution portrait using true vector font rasterization
    s = max(1, cfg.highres_scale)
    if s == 1:
        highres = tight_1x.copy()
    else:
        atlas_hr = create_atlas(cfg, scale=s)
        mask_hr, _ = build_grid_mask_and_chars(
            portrait.rows, portrait.cols, atlas_hr, cfg.word, cfg.row_stagger
        )
        lum_hr = compute_luminance_at_scale(portrait, cfg, scale=s)
        highres = np.clip(mask_hr * lum_hr, 0.0, 255.0).astype(np.uint8)

    # Detail crop focused on eyes, bindi, nose bridge, and smile
    hh, hw = highres.shape[:2]
    detail_crop = highres[
        int(hh * 0.30) : int(hh * 0.72),
        int(hw * 0.24) : int(hw * 0.76),
    ].copy()

    char_count = portrait.rows * portrait.cols
    return StaticPortraitOutputs(
        portrait_1080p=canvas_1080p,
        portrait_tight=tight_1x,
        portrait_highres=highres,
        detail_crop=detail_crop,
        char_count=char_count,
        full_word_equiv=char_count / float(len(cfg.word)),
    )


def save_static_portraits(
    outputs: StaticPortraitOutputs, cfg: PortraitConfig
) -> dict[str, str]:
    """Write all final PNG renders to the configured output directory."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "portrait_1080p": cfg.output_dir / "tarika_portrait_1080p.png",
        "portrait_tight": cfg.output_dir / "tarika_portrait_tight.png",
        "portrait_highres": cfg.output_dir / "tarika_portrait_highres.png",
        "detail_crop": cfg.output_dir / "tarika_detail_crop.png",
    }
    cv2.imwrite(str(paths["portrait_1080p"]), outputs.portrait_1080p)
    cv2.imwrite(str(paths["portrait_tight"]), outputs.portrait_tight)
    cv2.imwrite(str(paths["portrait_highres"]), outputs.portrait_highres)
    cv2.imwrite(str(paths["detail_crop"]), outputs.detail_crop)
    return {k: str(v) for k, v in paths.items()}
