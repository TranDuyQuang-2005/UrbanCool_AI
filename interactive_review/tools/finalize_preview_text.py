"""Finalize small generated-preview text that spans minified JavaScript lines."""
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "preview.html"
text = path.read_text(encoding="utf-8")
old = "panel.querySelector('.qc-geometry-ok').textContent='Hình học hợp lệ: '+state.geometry.insideCount+' pixel trong polygon; '+state.geometry.goldCount+' pixel đường biên bị loại.';"
new = "panel.querySelector('.qc-geometry-ok').textContent=state.geometry.areaUnit==='m2'?'Hình học hợp lệ: '+state.geometry.insideCount.toFixed(1)+' m² trong polygon; trọng số 100 ô dùng giao diện tích thực.':'Hình học hợp lệ: '+state.geometry.insideCount+' pixel trong polygon; '+state.geometry.goldCount+' pixel đường biên bị loại.';"
if old in text:
    text = text.replace(old, new, 1)

old_fields = "polygon_interior_pixels:t.total,boundary_pixels_excluded:state.geometry.goldCount,annotated_polygon_pixels:t.annotated,known_class_pixels:t.known,unknown_pixels:t.unknown,unannotated_polygon_pixels:t.unannotated"
new_fields = "area_unit:state.geometry.areaUnit||'pixel',polygon_area_units:t.total,boundary_pixels_excluded:state.geometry.goldCount,annotated_area_units:t.annotated,known_class_area_units:t.known,unknown_area_units:t.unknown,unannotated_area_units:t.unannotated,polygon_interior_pixels:state.geometry.areaUnit==='m2'?null:t.total,annotated_polygon_pixels:state.geometry.areaUnit==='m2'?null:t.annotated,known_class_pixels:state.geometry.areaUnit==='m2'?null:t.known,unknown_pixels:state.geometry.areaUnit==='m2'?null:t.unknown,unannotated_polygon_pixels:state.geometry.areaUnit==='m2'?null:t.unannotated"
if text.count(old_fields) != 1:
    raise RuntimeError(f"area field marker mismatch: {text.count(old_fields)}")
text = text.replace(old_fields, new_fields, 1)
text = text.replace("class_pixel_counts:Object.fromEntries", "class_area_counts:Object.fromEntries", 1)
text = text.replace("?.class_pixel_counts?.WATER", "?.class_area_counts?.WATER", 1)
path.write_text(text, encoding="utf-8", newline="")
print("preview text finalized")
