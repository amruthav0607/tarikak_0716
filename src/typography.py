"""Monospace glyph atlas builder and repeating TARIKA text grid layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import PortraitConfig, resolve_font_path


@dataclass
class WordSpan:
    """A contiguous horizontal chunk of the repeating word TARIKA in the final grid."""

    row: int
    col_start: int
    length: int
    text: str
    final_x: int        # pixel X on full canvas
    final_y: int        # pixel Y on full canvas
    width: int          # length * cell_w
    height: int         # cell_h
    glyph_mask: np.ndarray    # float32 (cell_h, width) in [0, 1]
    letter_masks: list[np.ndarray]  # per-letter masks inside the span
    target_patch: np.ndarray  # float32 (cell_h, width) final lit pixels in [0, 255]
    mean_lum: float           # average luminance of this span in the source image
    is_full_word: bool


class GlyphAtlas:
    """Pre-rasterized anti-aliased monospace glyph masks for every letter in TARIKA."""

    def __init__(
        self,
        font_path: str,
        font_size: int,
        cell_w: int,
        cell_h: int,
        word: str,
    ) -> None:
        self.font_path = font_path
        self.font_size = font_size
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.word = word
        self.font = ImageFont.truetype(font_path, font_size)
        self.glyphs = self._rasterize_word_glyphs()

    def _rasterize_word_glyphs(self) -> dict[str, np.ndarray]:
        pad = 16
        probe_w = self.cell_w * (len(self.word) + 2) + pad * 2
        probe_h = self.font_size * 2 + pad * 2
        probe = Image.new("L", (probe_w, probe_h), 0)
        draw = ImageDraw.Draw(probe)
        draw.text((pad, pad), self.word, font=self.font, fill=255)
        arr = np.array(probe)
        ys = np.where(arr > 0)[0]
        if len(ys) == 0:
            raise RuntimeError(f"Failed to rasterize glyphs from font {self.font_path}")
        y_min, y_max = int(ys.min()), int(ys.max())
        ink_h = y_max - y_min + 1
        y_off = pad - y_min + (self.cell_h - ink_h) // 2

        glyphs: dict[str, np.ndarray] = {}
        for ch in dict.fromkeys(self.word):
            cell_im = Image.new("L", (self.cell_w, self.cell_h), 0)
            cell_draw = ImageDraw.Draw(cell_im)
            adv = self.font.getlength(ch)
            x_off = int(round((self.cell_w - adv) / 2.0))
            cell_draw.text((x_off, y_off), ch, font=self.font, fill=255)
            glyphs[ch] = np.array(cell_im, dtype=np.float32) / 255.0
        return glyphs

    def render_text_mask(self, text: str) -> np.ndarray:
        """Horizontally concatenate glyph masks for a text chunk."""
        return np.concatenate([self.glyphs[ch] for ch in text], axis=1)


def build_grid_mask_and_chars(
    rows: int,
    cols: int,
    atlas: GlyphAtlas,
    word: str,
    row_stagger: int,
) -> tuple[np.ndarray, list[str]]:
    """Build the full portrait binary/alpha typography mask and character rows."""
    ph = rows * atlas.cell_h
    pw = cols * atlas.cell_w
    mask = np.zeros((ph, pw), dtype=np.float32)
    char_rows: list[str] = []
    wlen = len(word)

    for r in range(rows):
        phase = (r * row_stagger) % wlen
        row_chars = "".join(word[(c + phase) % wlen] for c in range(cols))
        char_rows.append(row_chars)
        y0 = r * atlas.cell_h
        for c, ch in enumerate(row_chars):
            x0 = c * atlas.cell_w
            mask[y0 : y0 + atlas.cell_h, x0 : x0 + atlas.cell_w] = atlas.glyphs[ch]

    return mask, char_rows


def extract_word_spans(
    rows: int,
    cols: int,
    offset_x: int,
    offset_y: int,
    atlas: GlyphAtlas,
    luminance_px: np.ndarray,
    word: str,
    row_stagger: int,
) -> list[WordSpan]:
    """Slice every row into intact TARIKA word spans (preserving exact row stagger)."""
    spans: list[WordSpan] = []
    wlen = len(word)
    cw, ch = atlas.cell_w, atlas.cell_h

    for r in range(rows):
        phase = (r * row_stagger) % wlen
        y_local = r * ch
        y_canvas = offset_y + y_local
        c = 0
        while c < cols:
            idx_in_word = (c + phase) % wlen
            # End cleanly at the next 'T' boundary so interior spans are whole "TARIKA"
            take = min(wlen - idx_in_word, cols - c)
            text = "".join(word[(c + k + phase) % wlen] for k in range(take))
            x_local = c * cw
            x_canvas = offset_x + x_local
            w_px = take * cw
            glyph_mask = atlas.render_text_mask(text)
            letter_masks = [atlas.glyphs[ch_c] for ch_c in text]
            lum_patch = luminance_px[y_local : y_local + ch, x_local : x_local + w_px]
            target_patch = glyph_mask * lum_patch
            spans.append(
                WordSpan(
                    row=r,
                    col_start=c,
                    length=take,
                    text=text,
                    final_x=x_canvas,
                    final_y=y_canvas,
                    width=w_px,
                    height=ch,
                    glyph_mask=glyph_mask,
                    letter_masks=letter_masks,
                    target_patch=target_patch,
                    mean_lum=float(lum_patch.mean()),
                    is_full_word=(take == wlen and text == word),
                )
            )
            c += take

    return spans


def create_atlas(cfg: PortraitConfig, scale: int = 1) -> GlyphAtlas:
    """Create a GlyphAtlas configured from PortraitConfig at integer scale factor."""
    font_path = resolve_font_path(cfg)
    return GlyphAtlas(
        font_path=font_path,
        font_size=cfg.font_size * scale,
        cell_w=cfg.cell_w * scale,
        cell_h=cfg.cell_h * scale,
        word=cfg.word,
    )
