from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1] / "UrbanCool_AI_Drafts_Review_Interactive"
OUT = Path(__file__).resolve().parents[1] / ".tmp_unresolved_sheets"
PANEL = 300
HEADER = 42
ROW_HEIGHT = PANEL + HEADER + 18
COLS = 4
ROWS = 5


def fit(image: Image.Image, size: int, nearest: bool = False) -> Image.Image:
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    image = image.convert("RGB")
    scale = min(size / image.width, size / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), resample)
    canvas = Image.new("RGB", (size, size), "#171717")
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def main() -> None:
    data = json.loads((ROOT / "ai_results.json").read_text(encoding="utf-8"))
    unresolved = [d for d in data["drafts"] if d["proposed_primary_label"] is None]
    OUT.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)

    for sheet_index in range(0, len(unresolved), ROWS):
        subset = unresolved[sheet_index : sheet_index + ROWS]
        sheet = Image.new("RGB", (COLS * PANEL, len(subset) * ROW_HEIGHT), "#eeeeee")
        draw = ImageDraw.Draw(sheet)
        for row, draft in enumerate(subset):
            y = row * ROW_HEIGHT
            sample_id = draft["sample_id"]
            scenes = draft["scene_ids"]
            draw.rectangle((0, y, sheet.width, y + HEADER), fill="#101820")
            draw.text((8, y + 4), f"{sheet_index + row + 1:02d}. {sample_id}", fill="white", font=font)
            for scene_no, scene_id in enumerate(scenes[:2]):
                for kind_no, kind in enumerate(("cell_500m.png", "context.png")):
                    col = scene_no * 2 + kind_no
                    path = ROOT / "reference" / sample_id / scene_id / kind
                    panel = fit(Image.open(path), PANEL, nearest=(kind_no == 0))
                    sheet.paste(panel, (col * PANEL, y + HEADER))
                    label = f"S{scene_no + 1} {scene_id.split('_')[2]} {kind.removesuffix('.png')}"
                    draw.rectangle((col * PANEL, y + HEADER, (col + 1) * PANEL, y + HEADER + 22), fill="#000000")
                    draw.text((col * PANEL + 5, y + HEADER + 2), label, fill="#ffff66", font=small)
            if len(scenes) == 1:
                draw.rectangle((2 * PANEL, y + HEADER, 4 * PANEL, y + HEADER + PANEL), fill="#333333")
                draw.text((2 * PANEL + 12, y + HEADER + 12), "Only one scene", fill="white", font=font)
        number = sheet_index // ROWS + 1
        sheet.save(OUT / f"unresolved_{number:02d}.png", optimize=True)

    print(f"Created {(len(unresolved) + ROWS - 1) // ROWS} sheets for {len(unresolved)} samples in {OUT}")


if __name__ == "__main__":
    main()
