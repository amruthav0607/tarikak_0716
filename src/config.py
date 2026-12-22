"""Central configuration for the TARIKA ASCII Portrait Reveal."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PortraitConfig:
    # Mode: "eyes" (default: full-screen, full-colour closed->open eyes + upper nose)
    #       "full" (preserved original full-face grayscale ASCII portrait)
    mode: str = "eyes"

    # Source & output paths
    source_image: Path = PROJECT_ROOT / "assets" / "source_portrait.png"
    output_dir: Path = PROJECT_ROOT / "output"

    # Typographic motif (only text used to build the entire artwork)
    word: str = "TARIKA"
    row_stagger: int = 2  # breaks vertical I-column stripes while keeping TARIKA readable

    # Monospace font (Windows Consolas Bold gives crisp strokes & rich colour fill)
    font_candidates: tuple[str, ...] = (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    )

    # Full-face grayscale grid parameters (preserved for mode="full")
    font_size: int = 11
    cell_w: int = 6
    cell_h: int = 8

    # Full-screen full-colour eyes-only grid parameters (mode="eyes")
    # 1920x1080 -> 274 x 120 = 32,880 characters = ~5,480 repetitions of TARIKA
    eyes_font_size: int = 13
    eyes_cell_w: int = 7
    eyes_cell_h: int = 9

    # High-res static export multiplier (renders exact same grid at 2x vector sharpness)
    highres_scale: int = 2

    # Canvas geometry (Full HD 16:9 full-screen)
    canvas_w: int = 1920
    canvas_h: int = 1080
    portrait_target_h: int = 1008  # used only in mode="full"

    # Classical image preprocessing (used in mode="full")
    clahe_clip_limit: float = 1.2
    clahe_blend: float = 0.12
    unsharp_amount: float = 0.65
    contrast_low_pct: float = 1.0
    contrast_high_pct: float = 99.7
    gamma: float = 0.98
    s_curve_blend: float = 0.35
    corner_soften: float = 0.38
    min_luminance_floor: float = 6.0

    # Animation timeline (seconds)
    fps: int = 60
    duration: float = 16.0

    # Preserved full-face stages (mode="full")
    stage1_end: float = 2.2
    stage2_end: float = 7.4
    stage3_end: float = 11.8

    # Eyes closed -> open stages (mode="eyes")
    eyes_stage1_end: float = 1.7    # Dark opening -> few tiny coloured TARIKA chars awaken
    eyes_gather_end: float = 6.4    # Thousands of TARIKA words assemble the closed eyes
    eyes_open_start: float = 8.2    # Hold closed eyes (6.4 -> 8.2s), then begin opening
    eyes_open_end: float = 11.8     # Smooth realistic eyelid opening completes (11.8 -> 16.0s hold)

    # Deterministic seed for reproducible choreography
    random_seed: int = 2026


def resolve_font_path(cfg: PortraitConfig) -> str:
    """Return the first available monospaced font path."""
    for candidate in cfg.font_candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "No supported monospace TrueType font found. Checked: "
        + ", ".join(cfg.font_candidates)
    )
