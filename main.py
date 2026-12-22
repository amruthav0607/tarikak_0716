"""Interactive Pygame viewer for the TARIKA – ASCII Portrait Reveal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pygame

from src.animation_engine import TarikaAnimationEngine
from src.config import PortraitConfig
from src.image_processor import load_and_process_portrait


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive Pygame player for the TARIKA ASCII Portrait Reveal."
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to source portrait.")
    parser.add_argument("--width", type=int, default=1280, help="Initial window width.")
    parser.add_argument("--height", type=int, default=720, help="Initial window height.")
    parser.add_argument("--fullscreen", action="store_true", help="Launch in fullscreen mode.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for automated smoke testing (0 = run until closed).",
    )
    return parser.parse_args()


def _gray_to_surface(gray: np.ndarray) -> pygame.Surface:
    """Convert (H, W) uint8 grayscale frame to a Pygame RGB Surface cleanly."""
    # pygame surfarray expects (W, H, 3) layout
    rgb_whc = np.repeat(gray.T[:, :, np.newaxis], 3, axis=2)
    return pygame.surfarray.make_surface(rgb_whc)


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.image is not None:
        overrides["source_image"] = args.image
    cfg = PortraitConfig(**overrides)

    portrait = load_and_process_portrait(cfg)
    engine = TarikaAnimationEngine(portrait, cfg)

    pygame.init()
    pygame.display.set_caption("TARIKA – ASCII Portrait Reveal")

    fullscreen = args.fullscreen
    flags = pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE
    screen = pygame.display.set_mode((args.width, args.height), flags)
    clock = pygame.time.Clock()
    hint_font = pygame.font.SysFont("consolas", 16)

    sim_time = 0.0
    paused = False
    running = True
    frames_rendered = 0
    last_wall = time.perf_counter()

    while running:
        now = time.perf_counter()
        dt = min(0.08, max(0.0, now - last_wall))
        last_wall = now

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim_time = 0.0
                    paused = False
                    engine.reset()
                elif event.key == pygame.K_s:
                    sim_time = cfg.stage3_end + 0.5
                elif event.key == pygame.K_1:
                    sim_time = 0.0
                    engine.reset()
                elif event.key == pygame.K_2:
                    sim_time = cfg.stage1_end + 0.1
                elif event.key == pygame.K_3:
                    sim_time = cfg.stage2_end + 0.1
                elif event.key == pygame.K_4:
                    sim_time = cfg.stage3_end + 0.1
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    flags = pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE
                    screen = pygame.display.set_mode(
                        (0, 0) if fullscreen else (args.width, args.height), flags
                    )
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

        if not paused:
            sim_time = min(cfg.duration, sim_time + dt)

        gray = engine.render_frame(sim_time)
        surf = _gray_to_surface(gray)

        win_w, win_h = screen.get_size()
        screen.fill((0, 0, 0))
        # Preserve exact 16:9 canvas aspect ratio inside any window size
        scale = min(win_w / cfg.canvas_w, win_h / cfg.canvas_h)
        draw_w = max(1, int(round(cfg.canvas_w * scale)))
        draw_h = max(1, int(round(cfg.canvas_h * scale)))
        if (draw_w, draw_h) != (cfg.canvas_w, cfg.canvas_h):
            scaled = pygame.transform.smoothscale(surf, (draw_w, draw_h))
        else:
            scaled = surf
        screen.blit(scaled, ((win_w - draw_w) // 2, (win_h - draw_h) // 2))

        if paused:
            hint = (
                f"PAUSED  |  {engine.get_stage_label(sim_time)}  |  t={sim_time:.1f}s  |  "
                "Space: Play  R: Replay  1-4: Stages  S: Final  F: Fullscreen  Esc: Quit"
            )
            txt = hint_font.render(hint, True, (185, 185, 185))
            screen.blit(txt, (20, win_h - 32))

        pygame.display.flip()
        clock.tick(cfg.fps)

        frames_rendered += 1
        if args.max_frames > 0 and frames_rendered >= args.max_frames:
            running = False

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
