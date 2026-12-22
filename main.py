"""Interactive full-screen Pygame viewer for the TARIKA – ASCII Portrait Reveal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pygame

from src.animation_engine import TarikaAnimationEngine, TarikaEyesColorEngine
from src.config import PortraitConfig
from src.image_processor import load_and_process_portrait


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive Pygame player for the TARIKA ASCII Portrait Reveal."
    )
    parser.add_argument(
        "--mode", choices=("eyes", "full"), default="eyes",
        help="eyes: full-screen full-colour closed->open eyes + upper nose (default); full: full-face.",
    )
    parser.add_argument("--image", type=Path, default=None, help="Path to source portrait.")
    parser.add_argument("--width", type=int, default=1920, help="Windowed mode width.")
    parser.add_argument("--height", type=int, default=1080, help="Windowed mode height.")
    parser.add_argument(
        "--windowed", action="store_true",
        help="Start in a resizable window instead of full-screen mode.",
    )
    parser.add_argument(
        "--max-frames", type=int, default=0,
        help="Optional frame limit for automated smoke testing (0 = run until closed).",
    )
    return parser.parse_args()


def _frame_to_surface(frame: np.ndarray) -> pygame.Surface:
    """Convert RGB (H, W, 3) or grayscale (H, W) uint8 frame to a Pygame Surface."""
    if frame.ndim == 2:
        rgb_whc = np.repeat(frame.T[:, :, np.newaxis], 3, axis=2)
    else:
        rgb_whc = np.transpose(frame, (1, 0, 2))
    return pygame.surfarray.make_surface(rgb_whc)


def main() -> None:
    args = parse_args()
    overrides = {"mode": args.mode}
    if args.image is not None:
        overrides["source_image"] = args.image
    cfg = PortraitConfig(**overrides)

    if cfg.mode == "eyes":
        source_bgr = cv2.imread(str(cfg.source_image), cv2.IMREAD_COLOR)
        if source_bgr is None:
            raise FileNotFoundError(f"Could not read source portrait image: {cfg.source_image}")
        engine = TarikaEyesColorEngine(source_bgr, cfg)
        stage_jumps = {
            pygame.K_1: 0.0,
            pygame.K_2: cfg.eyes_stage1_end + 0.1,
            pygame.K_3: cfg.eyes_gather_end + 0.2,
            pygame.K_4: cfg.eyes_open_start + 0.1,
            pygame.K_5: cfg.eyes_open_end + 0.2,
            pygame.K_s: cfg.eyes_open_end + 0.2,
        }
        caption = "TARIKA – Eyes Closed to Open (Full-Colour ASCII)"
    else:
        portrait = load_and_process_portrait(cfg)
        engine = TarikaAnimationEngine(portrait, cfg)
        stage_jumps = {
            pygame.K_1: 0.0,
            pygame.K_2: cfg.stage1_end + 0.1,
            pygame.K_3: cfg.stage2_end + 0.1,
            pygame.K_4: cfg.stage3_end + 0.1,
            pygame.K_s: cfg.stage3_end + 0.5,
        }
        caption = "TARIKA – ASCII Portrait Reveal"

    pygame.init()
    pygame.display.set_caption(caption)

    fullscreen = not args.windowed
    if fullscreen:
        info = pygame.display.Info()
        size = (info.current_w or args.width, info.current_h or args.height)
        screen = pygame.display.set_mode(size, pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((args.width, args.height), pygame.RESIZABLE)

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
                elif event.key in stage_jumps:
                    sim_time = stage_jumps[event.key]
                    if sim_time == 0.0:
                        engine.reset()
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        info = pygame.display.Info()
                        screen = pygame.display.set_mode(
                            (info.current_w or args.width, info.current_h or args.height),
                            pygame.FULLSCREEN,
                        )
                    else:
                        screen = pygame.display.set_mode(
                            (min(1280, args.width), min(720, args.height)), pygame.RESIZABLE
                        )
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)

        if not paused:
            sim_time = min(cfg.duration, sim_time + dt)

        frame = engine.render_frame(sim_time)
        surf = _frame_to_surface(frame)

        win_w, win_h = screen.get_size()
        screen.fill((0, 0, 0))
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
                "Space: Play  R: Replay  1-5: Stages  S: Final  F: Fullscreen  Esc: Quit"
            )
            txt = hint_font.render(hint, True, (205, 205, 205))
            screen.blit(txt, (24, win_h - 34))

        pygame.display.flip()
        clock.tick(cfg.fps)

        frames_rendered += 1
        if args.max_frames > 0 and frames_rendered >= args.max_frames:
            running = False

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
