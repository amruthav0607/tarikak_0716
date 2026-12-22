"""Headless generator for TARIKA ASCII artworks (full-colour eyes default, full-face preserved)."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.animation_engine import TarikaAnimationEngine, TarikaEyesColorEngine
from src.config import PortraitConfig, resolve_font_path
from src.eye_animation import EyesOnlyRig
from src.image_processor import load_and_process_portrait
from src.portrait_renderer import render_static_portraits, save_static_portraits
from src.typography import GlyphAtlas, build_grid_mask_and_chars
from src.video_exporter import export_animation_video, save_storyboard_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render TARIKA ASCII artworks, storyboard, and Full HD MP4 reveal."
    )
    parser.add_argument(
        "--mode", choices=("eyes", "full"), default="eyes",
        help="eyes: full-screen full-colour closed->open eyes + upper nose (default); full: original portrait.",
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to source portrait image.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--fps", type=int, default=60, help="Video frames per second.")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality (lower = sharper).")
    parser.add_argument("--static-only", action="store_true", help="Only render PNG outputs.")
    parser.add_argument("--no-storyboard", action="store_true", help="Skip storyboard_preview.png.")
    return parser.parse_args()


def _render_eyes_static(source_bgr: np.ndarray, engine: TarikaEyesColorEngine, cfg: PortraitConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    closed_bgr = cv2.cvtColor(engine.closed_art_u8, cv2.COLOR_RGB2BGR)
    open_bgr = cv2.cvtColor(engine.open_art_u8, cv2.COLOR_RGB2BGR)

    closed_path = cfg.output_dir / "tarika_eyes_closed_1080p.png"
    open_path = cfg.output_dir / "tarika_eyes_open_1080p.png"
    cv2.imwrite(str(closed_path), closed_bgr)
    cv2.imwrite(str(open_path), open_bgr)
    print(f"  Saved eyes_closed_1080p: {closed_path}")
    print(f"  Saved eyes_open_1080p: {open_path}")

    # 2x vector-rasterized high-res full-colour PNG (3840x2160)
    s = max(1, cfg.highres_scale)
    font_path = resolve_font_path(cfg)
    atlas_hr = GlyphAtlas(
        font_path=font_path,
        font_size=cfg.eyes_font_size * s,
        cell_w=cfg.eyes_cell_w * s,
        cell_h=cfg.eyes_cell_h * s,
        word=cfg.word,
    )
    mask_hr, _ = build_grid_mask_and_chars(
        engine.rows, engine.cols, atlas_hr, cfg.word, cfg.row_stagger
    )
    full_mask_hr = np.zeros((cfg.canvas_h * s, cfg.canvas_w * s), dtype=np.float32)
    gh, gw = mask_hr.shape
    oy = (cfg.canvas_h * s - gh) // 2
    ox = (cfg.canvas_w * s - gw) // 2
    full_mask_hr[oy : oy + gh, ox : ox + gw] = mask_hr

    rig_hr = EyesOnlyRig(source_bgr, out_w=cfg.canvas_w * s, out_h=cfg.canvas_h * s)
    open_hr_rgb = np.clip(rig_hr.open_masked * full_mask_hr[:, :, None], 0.0, 255.0).astype(np.uint8)
    open_hr_bgr = cv2.cvtColor(open_hr_rgb, cv2.COLOR_RGB2BGR)
    hr_path = cfg.output_dir / "tarika_eyes_highres.png"
    cv2.imwrite(str(hr_path), open_hr_bgr)
    print(f"  Saved eyes_highres: {hr_path}")

    # Zoomed crop centered over the viewer-left eye proving pure full-colour TARIKA glyphs
    crop_1x = open_bgr[380:760, 230:890]
    crop_path = cfg.output_dir / "tarika_eyes_detail_crop.png"
    cv2.imwrite(str(crop_path), crop_1x)
    print(f"  Saved eyes_detail_crop: {crop_path}")


def main() -> None:
    args = parse_args()
    overrides = {"mode": args.mode}
    if args.image is not None:
        overrides["source_image"] = args.image
    if args.out_dir is not None:
        overrides["output_dir"] = args.out_dir
    if args.fps:
        overrides["fps"] = args.fps
    cfg = PortraitConfig(**overrides)

    if cfg.mode == "eyes":
        source_bgr = cv2.imread(str(cfg.source_image), cv2.IMREAD_COLOR)
        if source_bgr is None:
            raise FileNotFoundError(f"Could not read source portrait image: {cfg.source_image}")
        engine = TarikaEyesColorEngine(source_bgr, cfg)
        total_chars = engine.rows * engine.cols
        print(
            f"Mode=eyes (full-screen full-colour) | grid {engine.cols}x{engine.rows} "
            f"({total_chars:,} chars, ~{total_chars / len(cfg.word):,.0f} '{cfg.word}' repetitions, "
            f"{len(engine.particles):,} visible word spans animated)"
        )
        _render_eyes_static(source_bgr, engine, cfg)
        if args.static_only:
            return
        if not args.no_storyboard:
            sb_path = save_storyboard_preview(engine, cfg)
            print(f"  Saved storyboard_preview: {sb_path}")
        export_animation_video(engine, cfg, crf=args.crf)
        return

    # Preserved full-face grayscale mode
    portrait = load_and_process_portrait(cfg)
    print(
        f"Mode=full (grayscale) | source {portrait.source_w}x{portrait.source_h} -> "
        f"grid {portrait.cols}x{portrait.rows} ({portrait.cols * portrait.rows:,} chars)"
    )
    static_out = render_static_portraits(portrait, cfg)
    for key, path in save_static_portraits(static_out, cfg).items():
        print(f"  Saved {key}: {path}")
    if args.static_only:
        return
    engine_full = TarikaAnimationEngine(portrait, cfg)
    if not args.no_storyboard:
        print(f"  Saved storyboard_preview: {save_storyboard_preview(engine_full, cfg)}")
    export_animation_video(engine_full, cfg, crf=args.crf)


if __name__ == "__main__":
    main()
