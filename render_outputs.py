"""Headless generator for static TARIKA ASCII portraits, storyboard, and MP4 video."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.animation_engine import TarikaAnimationEngine
from src.config import PortraitConfig
from src.image_processor import load_and_process_portrait
from src.portrait_renderer import render_static_portraits, save_static_portraits
from src.video_exporter import export_animation_video, save_storyboard_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render static TARIKA ASCII portraits and cinematic MP4 reveal."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to source portrait image.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--fps", type=int, default=60, help="Video frames per second.")
    parser.add_argument("--crf", type=int, default=16, help="H.264 CRF quality (lower = sharper).")
    parser.add_argument("--static-only", action="store_true", help="Only render PNG portraits.")
    parser.add_argument(
        "--no-storyboard", action="store_true", help="Skip generating storyboard_preview.png."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.image is not None:
        overrides["source_image"] = args.image
    if args.out_dir is not None:
        overrides["output_dir"] = args.out_dir
    if args.fps:
        overrides["fps"] = args.fps
    cfg = PortraitConfig(**overrides)

    portrait = load_and_process_portrait(cfg)
    print(
        f"Loaded source portrait: {portrait.source_w}x{portrait.source_h} -> "
        f"grid {portrait.cols}x{portrait.rows} ({portrait.cols * portrait.rows:,} chars, "
        f"~{portrait.cols * portrait.rows / len(cfg.word):,.0f} '{cfg.word}' repetitions)"
    )

    static_out = render_static_portraits(portrait, cfg)
    saved = save_static_portraits(static_out, cfg)
    for key, path in saved.items():
        print(f"  Saved {key}: {path}")

    if args.static_only:
        return

    engine = TarikaAnimationEngine(portrait, cfg)
    if not args.no_storyboard:
        sb_path = save_storyboard_preview(engine, cfg)
        print(f"  Saved storyboard_preview: {sb_path}")

    export_animation_video(engine, cfg, crf=args.crf)


if __name__ == "__main__":
    main()
