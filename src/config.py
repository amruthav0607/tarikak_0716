"""Central configuration for the TARIKA ASCII Portrait Reveal."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PortraitConfig:
    # Source & output paths
    source_image: Path = PROJECT_ROOT / "assets" / "source_portrait.png"
    output_dir: Path = PROJECT_ROOT / "output"

    # Typographic motif (only text used to build the entire portrait)
    word: str = "TARIKA"
    row_stagger: int = 2  # breaks vertical I-column stripes while keeping TARIKA readable

    # Monospace font (Windows Consolas Bold gives crisp strokes & balanced fill)
    font_candidates: tuple[str, ...] = (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    )
    font_size: int = 11
    cell_w: int = 6
    cell_h: int = 8

    # High-res static export multiplier (renders exact same grid at 2x vector sharpness)
    highres_scale: int = 2

    # Canvas geometry (Full HD 16:9 pure black)
    canvas_w: int = 1920
    canvas_h: int = 1080
    portrait_target_h: int = 1008  # exact multiple of cell_h=8 -> 126 rows

    # Classical image preprocessing (preserves original identity & composition)
    clahe_clip_limit: float = 1.2
    clahe_blend: float = 0.12
    unsharp_amount: float = 0.65
    contrast_low_pct: float = 1.0
    contrast_high_pct: float = 99.7
    gamma: float = 0.98
    s_curve_blend: float = 0.35
    corner_soften: float = 0.38  # gently fades outer brick corners into pure black frame
    min_luminance_floor: float = 6.0  # keeps faint TARIKA texture in shadows

    # 4-Stage cinematic animation timeline (seconds)
    fps: int = 60
    duration: float = 16.0
    stage1_end: float = 2.2   # Empty screen -> few tiny white characters awaken
    stage2_end: float = 7.4   # Thousands of TARIKA words emerge & gather inward
    stage3_end: float = 11.8  # Face formation (silhouette -> contours -> eyes/smile)
    # Stage 4 runs from stage3_end to duration (4.2s clean final hold)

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
