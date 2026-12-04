"""Embed deterministic polygon masks from the baked gold overlay into preview.html.

This does not classify land cover. It recovers only the rendering overlay written by
src/validation/reference_imagery.py so the offline page does not need canvas pixel
readback, which browsers restrict for file:// pages.
"""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview.html"
REFERENCE = ROOT / "reference"
MARKER = "// EMBEDDED_GEOMETRY_GENERATED"


def rle(bits: bytearray) -> list[int]:
    runs: list[int] = []
    start = None
    for index, value in enumerate(bits):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.extend((start, index - start))
            start = None
    if start is not None:
        runs.extend((start, len(bits) - start))
    return runs


def recover(path: Path) -> dict[str, object]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    pixels = list(image.getdata())
    total = width * height
    gold = bytearray(pixel == (255, 215, 0) for pixel in pixels)
    outside = bytearray(total)
    queue: deque[int] = deque()

    def push(index: int) -> None:
        if not gold[index] and not outside[index]:
            outside[index] = 1
            queue.append(index)

    for x in range(width):
        push(x)
        push((height - 1) * width + x)
    for y in range(height):
        push(y * width)
        push(y * width + width - 1)
    while queue:
        index = queue.popleft()
        x, y = index % width, index // width
        if x:
            push(index - 1)
        if x + 1 < width:
            push(index + 1)
        if y:
            push(index - width)
        if y + 1 < height:
            push(index + width)

    inside = bytearray(not gold[i] and not outside[i] for i in range(total))
    inside_indices = [i for i, value in enumerate(inside) if value]
    if sum(gold) < 100 or len(inside_indices) < 200:
        return {"w": width, "h": height, "error": "POLYGON_NOT_CLOSED"}

    xs = [i % width for i in inside_indices]
    ys = [i // width for i in inside_indices]
    bbox = [min(xs), min(ys), max(xs) + 1, max(ys) + 1]
    weights = [0] * 100
    for index in inside_indices:
        x, y = index % width, index // width
        col = min(9, (x - bbox[0]) * 10 // (bbox[2] - bbox[0]))
        row = min(9, (y - bbox[1]) * 10 // (bbox[3] - bbox[1]))
        weights[row * 10 + col] += 1
    return {
        "w": width,
        "h": height,
        "g": rle(gold),
        "i": rle(inside),
        "b": bbox,
        "a": weights,
        "gc": sum(gold),
        "ic": len(inside_indices),
    }


def main() -> None:
    geometry: dict[str, object] = {}
    for path in sorted(REFERENCE.glob("*/*/cell_500m.png")):
        key = path.relative_to(ROOT).as_posix()
        geometry[key] = recover(path)

    text = PREVIEW.read_text(encoding="utf-8")
    payload = json.dumps(geometry, ensure_ascii=True, separators=(",", ":"))
    pattern = re.compile(r"  const EMBEDDED_GEOMETRY = .*?; // EMBEDDED_GEOMETRY_GENERATED")
    replacement = f"  const EMBEDDED_GEOMETRY = {payload}; {MARKER}"
    updated, count = pattern.subn(lambda _: replacement, text, count=1)
    if count != 1:
        raise RuntimeError("Embedded geometry marker not found exactly once")
    PREVIEW.write_text(updated, encoding="utf-8", newline="")
    failures = sum(isinstance(value, dict) and "error" in value for value in geometry.values())
    print(f"embedded={len(geometry)} failures={failures} bytes={len(payload)}")


if __name__ == "__main__":
    main()
