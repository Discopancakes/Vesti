"""Generate the PWA icon set.

Pure standard library, so the icons can be regenerated on any machine without
installing an image library. Change ACCENT / the glyph and re-run.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "vesti" / "web" / "icons"
ACCENT = (124, 156, 255)     # --accent
ACCENT_2 = (181, 124, 255)
INK = (255, 255, 255)


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def in_v(x: float, y: float) -> bool:
    """Signed test for a chunky V glyph in a 0..1 box."""
    if not (0.22 <= y <= 0.78):
        return False
    # Two strokes converging at the bottom centre.
    progress = (y - 0.22) / 0.56
    half = 0.30 * (1 - progress)
    thickness = 0.115
    for centre in (0.5 - half, 0.5 + half):
        if abs(x - centre) <= thickness / 2:
            return True
    return False


def rounded(x: float, y: float, radius: float) -> bool:
    """Inside a rounded square covering the whole 0..1 box."""
    cx = min(max(x, radius), 1 - radius)
    cy = min(max(y, radius), 1 - radius)
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius**2 + 1e-9


def render(size: int, *, maskable: bool = False) -> bytes:
    """Return raw RGBA rows for one icon."""
    pad = 0.14 if maskable else 0.0     # maskable icons need a safe zone
    scale = 1 - pad * 2
    rows = []
    for py in range(size):
        row = bytearray()
        for px in range(size):
            x, y = (px + 0.5) / size, (py + 0.5) / size
            if not rounded(x, y, 0.0 if maskable else 0.23):
                row += bytes((0, 0, 0, 0))
                continue
            base = lerp(ACCENT, ACCENT_2, (x + y) / 2)
            gx, gy = (x - pad) / scale, (y - pad) / scale
            row += bytes(INK + (255,)) if in_v(gx, gy) else bytes(base + (255,))
        rows.append(bytes(row))
    return b"".join(b"\x00" + row for row in rows)


def write_png(path: Path, size: int, **kwargs) -> None:
    raw = render(size, **kwargs)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    print(f"  {path.name}  {size}x{size}  {len(png):,} bytes")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("writing icons to", OUT)
    write_png(OUT / "icon-192.png", 192)
    write_png(OUT / "icon-512.png", 512)
    write_png(OUT / "icon-maskable-512.png", 512, maskable=True)
    # iOS home-screen icon: square, no transparency around it.
    write_png(OUT / "apple-touch-icon.png", 180, maskable=True)


if __name__ == "__main__":
    main()
