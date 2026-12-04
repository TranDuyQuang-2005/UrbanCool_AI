"""Embed compact AUTO_QC metadata and deterministic UI hooks into preview.html."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview.html"
SOURCE = ROOT / "auto_qc" / "auto_drafts.json"
EVIDENCE_SOURCE = ROOT / "multispectral_evidence" / "multispectral_evidence.json"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def compact_payload() -> dict:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    evidence_by_scene = {}
    if EVIDENCE_SOURCE.exists():
        evidence = json.loads(EVIDENCE_SOURCE.read_text(encoding="utf-8"))
        evidence_by_scene = {
            (sample["sample_id"], scene["scene_id"]): scene
            for sample in evidence.get("samples", [])
            for scene in sample.get("scenes", [])
            if scene.get("status") == "EVIDENCE_READY"
        }
    output = {}
    for sample in source["samples"]:
        scenes = {}
        for scene in sample.get("scenes", []):
            if not scene.get("auto_overlay_path"):
                continue
            scene_payload = {
                "status": scene["status"],
                "dominant": scene["dominant_class_draft"],
                "dominance": scene["dominance_proof"],
                "fractions": scene["mutually_exclusive_area_fractions"],
                "valid": scene["valid_observable_fraction"],
                "classified": scene["classified_fraction"],
                "unclassified": scene["unclassified_fraction"],
                "grid": [
                    {"a": cell["polygon_area_m2"], "f": cell["fractions"]}
                    for cell in scene["grid_10x10"]
                ],
                "auto": scene["auto_overlay_path"],
                "scl": scene["scl_overlay_path"],
                "scl_resolution_m": scene["scl_native_resolution_m"],
                "method": scene["method"],
                "provenance": scene["provenance"],
            }
            spectral = evidence_by_scene.get((sample["sample_id"], scene["scene_id"]))
            if spectral:
                scene_payload.update({
                    "evidence_fractions": spectral["evidence_fractions"],
                    "evidence": spectral["evidence_overlay_path"],
                    "clusters": spectral["cluster_overlay_path"],
                    "bands": spectral["bands_used"],
                    "indices": spectral["indices_used"],
                    "semantic_status": spectral["semantic_status"],
                })
            scenes[scene["scene_id"]] = scene_payload
        output[sample["sample_id"]] = {
            "status": sample["status"], "dominant": sample.get("dominant_class_draft"), "scenes": scenes,
        }
    return output


def main() -> None:
    text = PREVIEW.read_text(encoding="utf-8")
    payload = json.dumps(compact_payload(), ensure_ascii=True, separators=(",", ":"))
    text, count = re.subn(
        r"  const AUTO_QC = .*?; // AUTO_QC_GENERATED",
        lambda _: f"  const AUTO_QC = {payload}; // AUTO_QC_GENERATED",
        text, count=1,
    )
    if count != 1:
        raise RuntimeError("AUTO_QC marker not found")

    # Once the UI hooks have been installed, subsequent runs only refresh the
    # generated payload.  This makes rerunning spectral preparation safe.
    if "function exportCorrections()" in text and "class=\"qc-auto-summary\"" in text:
        PREVIEW.write_text(text, encoding="utf-8", newline="")
        print(f"refreshed_samples={len(json.loads(payload))} payload_bytes={len(payload)}")
        return

    text = replace_once(
        text,
        "showBoundary=host.querySelector('.qc-show-boundary'),comparison=host.querySelector('.qc-comparison')",
        "showBoundary=host.querySelector('.qc-show-boundary'),showAuto=host.querySelector('.qc-show-auto'),showScl=host.querySelector('.qc-show-scl'),comparison=host.querySelector('.qc-comparison')",
        "overlay controls",
    )
    text = replace_once(
        text,
        "states:[],dates:[],showGrid,showBoundary,comparison,referenceSelect",
        "states:[],dates:[],showGrid,showBoundary,showAuto,showScl,comparison,referenceSelect",
        "tool controls",
    )
    text = replace_once(
        text,
        "<div class=\"qc-scene-summary\"></div>'",
        "<div class=\"qc-scene-summary\"></div><div class=\"qc-auto-summary\"></div>'",
        "auto summary container",
    )
    text = replace_once(
        text,
        "cells:cloneCells(saved[sceneId]?.cells),geometry:null,tool",
        "cells:cloneCells(saved[sceneId]?.cells),cellFractions:cloneCellFractions(saved[sceneId]?.cell_fractions),auto:autoScene(card.dataset.sampleId,sceneId),autoImage:null,sclImage:null,geometry:null,tool",
        "state metadata",
    )
    text = replace_once(
        text,
        "tool.states.push(state);state.enableInput.addEventListener",
        "tool.states.push(state);if(state.auto){state.autoImage=new Image();state.sclImage=new Image();state.autoImage.onload=()=>drawScene(state);state.sclImage.onload=()=>drawScene(state);state.autoImage.src=state.auto.auto;state.sclImage.src=state.auto.scl;const q=state.auto.fractions,fmt=n=>(100*(n||0)).toFixed(1)+'%';panel.querySelector('.qc-auto-summary').innerHTML='<b>AUTO_DRAFT_UNAPPROVED</b> · WATER '+fmt(q.WATER)+' · UNKNOWN '+fmt(q.UNKNOWN)+' · mây '+fmt(q.CLOUD)+' · bóng '+fmt(q.CLOUD_SHADOW)+' · nodata '+fmt(q.NODATA)+'<br><span class=\"qc-auto-warning\">'+(state.auto.dominance?'Ưu thế WATER được chứng minh trong bản nháp':'Chưa đủ căn cứ chốt nhãn theo diện tích')+'</span>';}else panel.querySelector('.qc-auto-summary').textContent='AUTO_QC chưa có cho cảnh này.';state.enableInput.addEventListener",
        "load auto overlays",
    )
    text = replace_once(
        text,
        "state.geometry=recoverPolygonMask(img);panel.querySelector('.qc-geometry-ok').textContent=",
        "state.geometry=recoverPolygonMask(img);if(state.auto?.grid?.length===100){state.geometry.weights=Float64Array.from(state.auto.grid.map(cell=>Number(cell.a)||0));state.geometry.insideCount=state.geometry.weights.reduce((a,b)=>a+b,0);state.geometry.areaUnit='m2';}panel.querySelector('.qc-geometry-ok').textContent=",
        "exact cell weights",
    )
    text = replace_once(
        text,
        "state.cells[idx]=activeClass==='ERASE'?null:activeClass;f.querySelector('.qc-method').value='MANUAL_GRID_ANNOTATION';",
        "state.cells[idx]=activeClass==='ERASE'?null:activeClass;state.cellFractions[idx]=null;f.querySelector('.qc-method').value='MANUAL_GRID_ANNOTATION';",
        "clear fraction on click",
    )
    text = replace_once(
        text,
        "drawScene(state);}catch(err)",
        "state.canvas.addEventListener('dblclick',e=>{if(!state.enabled)return;const rect=state.canvas.getBoundingClientRect(),x=(e.clientX-rect.left)*state.canvas.width/rect.width,y=(e.clientY-rect.top)*state.canvas.height/rect.height,b=state.geometry.bbox;if(x<b.x0||x>=b.x1||y<b.y0||y>=b.y1)return;const col=Math.min(9,Math.floor((x-b.x0)*10/(b.x1-b.x0))),row=Math.min(9,Math.floor((y-b.y0)*10/(b.y1-b.y0))),idx=row*10+col;if(!state.geometry.weights[idx])return;const raw=prompt('Nhập tỷ lệ ô hỗn hợp, ví dụ WATER=40,TREES=60, hoặc để trống để hủy:',state.cellFractions[idx]?Object.entries(state.cellFractions[idx]).map(x=>x[0]+'='+(x[1]*100).toFixed(1)).join(','):'');if(raw===null||!raw.trim())return;const values={};let sum=0;for(const part of raw.split(',')){const [name,value]=part.split('=').map(x=>x.trim()),number=Number(value);if(!ANNOTATION_LABELS.includes(name)||!Number.isFinite(number)||number<0){alert('Tỷ lệ không hợp lệ: '+part);return;}if(number){values[name]=number;sum+=number;}}if(!sum){alert('Tổng tỷ lệ phải lớn hơn 0.');return;}for(const name of Object.keys(values))values[name]/=sum;state.cellFractions[idx]=values;state.cells[idx]=Object.entries(values).sort((a,b)=>b[1]-a[1])[0][0];f.querySelector('.qc-method').value='MANUAL_GRID_ANNOTATION';drawScene(state);updateComparison(tool);});drawScene(state);}catch(err)",
        "mixed cell editor",
    )
    text = replace_once(
        text,
        "ctx.drawImage(g.image,0,0,g.width,g.height);const overlay=",
        "ctx.drawImage(g.image,0,0,g.width,g.height);if(state.tool.showScl?.checked&&state.sclImage?.complete)ctx.drawImage(state.sclImage,0,0,g.width,g.height);if(state.tool.showAuto?.checked&&state.autoImage?.complete)ctx.drawImage(state.autoImage,0,0,g.width,g.height);const overlay=",
        "overlay rendering",
    )
    text = replace_once(
        text,
        "showBoundary.addEventListener('change',()=>tool.states.forEach(drawScene));host.querySelector",
        "showBoundary.addEventListener('change',()=>tool.states.forEach(drawScene));showAuto.addEventListener('change',()=>tool.states.forEach(drawScene));showScl.addEventListener('change',()=>tool.states.forEach(drawScene));host.querySelector",
        "overlay listeners",
    )
    text = replace_once(
        text,
        "s.cells.fill(null);drawScene(s);",
        "s.cells.fill(null);s.cellFractions.fill(null);drawScene(s);",
        "clear mixed cells",
    )

    new_progress = "function renderProgress(){if(!progressTable)return;const ids=[...new Set([...Object.keys(byId),...MISSING_IMAGE_IDS])],autoGroups={DRAFT_AVAILABLE:[],DRAFT_INSUFFICIENT:[],AUTO_FAILED:[],MISSING_IMAGE:[]},userGroups={UNCHECKED:[],CONFIRMED:[],NEEDS_CORRECTION:[],UNRESOLVED:[],CORRECTED_CONFIRMED:[]};for(const id of ids){if(MISSING_IMAGE_IDS.includes(id))autoGroups.MISSING_IMAGE.push(id);else if(AUTO_QC[id]?.status==='AUTO_DRAFT_AVAILABLE')autoGroups.DRAFT_AVAILABLE.push(id);else if(AUTO_QC[id]?.status==='AUTO_DRAFT_INSUFFICIENT_EVIDENCE')autoGroups.DRAFT_INSUFFICIENT.push(id);else autoGroups.AUTO_FAILED.push(id);const status=reviews[id]?.status;if(status==='REVIEWED')userGroups.CONFIRMED.push(id);else if(status==='NEEDS_CORRECTION')userGroups.NEEDS_CORRECTION.push(id);else if(status==='UNRESOLVED')userGroups.UNRESOLVED.push(id);else if(status==='CORRECTED_CONFIRMED')userGroups.CORRECTED_CONFIRMED.push(id);else userGroups.UNCHECKED.push(id);}const table=(title,groups,labels)=>'<h4>'+title+'</h4><table class=\"qc-progress-table\"><thead><tr><th>Trạng thái</th><th>Số mẫu</th><th>Sample ID</th></tr></thead><tbody>'+Object.keys(groups).map(key=>'<tr><td>'+labels[key]+'</td><td>'+groups[key].length+'</td><td><div class=\"qc-progress-ids\">'+(groups[key].join(', ')||'—')+'</div></td></tr>').join('')+'</tbody><tfoot><tr><th>Tổng</th><th>'+ids.length+'</th><th>Hai bảng độc lập; bản nháp không được tính là người dùng đã xác nhận.</th></tr></tfoot></table>';progressTable.innerHTML=table('Chuẩn bị tự động',autoGroups,{DRAFT_AVAILABLE:'Có nháp đủ điều kiện WATER',DRAFT_INSUFFICIENT:'Nháp chưa đủ bằng chứng',AUTO_FAILED:'Lỗi/chưa phân tích',MISSING_IMAGE:'Thiếu ảnh'})+table('Kiểm chứng người dùng',userGroups,{UNCHECKED:'Chưa kiểm tra',CONFIRMED:'Đã xác nhận đúng',NEEDS_CORRECTION:'Đã kiểm tra, cần sửa',UNRESOLVED:'Chưa đủ bằng chứng',CORRECTED_CONFIRMED:'Đã sửa và xác nhận lại'}); }".replace("; }", ";}")
    text, progress_count = re.subn(
        r"function renderProgress\(\)\{.*?\}\n  function refresh",
        lambda _: new_progress + "\n  function refresh",
        text, count=1, flags=re.S,
    )
    if progress_count != 1:
        raise RuntimeError(f"dual progress dashboard: expected one function, found {progress_count}")

    text = replace_once(
        text,
        "[['IN_PROGRESS','Đang rà soát'],['REVIEWED','Đã chốt nhãn'],['UNRESOLVED','Chưa xác định']]",
        "[['IN_PROGRESS','Đang rà soát'],['REVIEWED','Đã xác nhận đúng'],['NEEDS_CORRECTION','Đã kiểm tra, cần sửa'],['UNRESOLVED','Chưa đủ bằng chứng'],['CORRECTED_CONFIRMED','Đã sửa và xác nhận lại']]",
        "review statuses",
    )
    text = replace_once(
        text,
        "!['REVIEWED','UNRESOLVED','IN_PROGRESS'].includes(r.status)",
        "!['REVIEWED','UNRESOLVED','IN_PROGRESS','NEEDS_CORRECTION','CORRECTED_CONFIRMED'].includes(r.status)",
        "import statuses",
    )
    text = replace_once(
        text,
        "<div class=\"qc-suggestion\" hidden></div><div class=\"qc-actions\">",
        "<div class=\"qc-suggestion\" hidden></div><div class=\"qc-fast-actions\"><button type=\"button\" class=\"qc-btn qc-btn--primary qc-confirm-next\">Xác nhận đúng & mẫu tiếp</button><button type=\"button\" class=\"qc-btn qc-btn--danger qc-needs-correction\">Nhãn chưa hợp lý — cần sửa</button><button type=\"button\" class=\"qc-btn qc-unresolved-fast\">Chưa đủ bằng chứng</button><button type=\"button\" class=\"qc-btn qc-export-corrections\">Xuất JSON/CSV cần sửa</button></div><div class=\"qc-actions\">",
        "fast actions",
    )
    text = replace_once(
        text,
        "function showForm(card){",
        "function nextUnchecked(card){const start=cards.indexOf(card);for(let step=1;step<=cards.length;step++){const next=cards[(start+step)%cards.length],status=reviews[next.dataset.sampleId]?.status;if(!['REVIEWED','CORRECTED_CONFIRMED'].includes(status)){showForm(next);next.scrollIntoView({behavior:'smooth',block:'start'});return;}}}\n  function exportCorrections(){const rows=Object.values(reviews).filter(r=>r.status==='NEEDS_CORRECTION'),payload={schema_version:'urbancool-correction-queue-v1',exported_at_utc:new Date().toISOString(),reviews:rows};downloadData('urbancool_samples_needing_correction.json',JSON.stringify(payload,null,2),'application/json;charset=utf-8');const keys=['sample_id','primary_label','unresolved_reason','notes','reference_scene_id','saved_at_utc'],csv='\\ufeff'+[keys.join(','),...rows.map(r=>keys.map(k=>csvCell(r[k])).join(','))].join('\\r\\n');downloadData('urbancool_samples_needing_correction.csv',csv,'text/csv;charset=utf-8');}\n  function showForm(card){",
        "workflow helpers",
    )
    text = replace_once(
        text,
        "f.querySelector('.qc-save').addEventListener('click',()=>saveForm(card,f));",
        "f.querySelector('.qc-save').addEventListener('click',()=>saveForm(card,f));f.querySelector('.qc-confirm-next').addEventListener('click',()=>{f.querySelector('.qc-status').value='REVIEWED';if(saveForm(card,f)!==false)nextUnchecked(card);});f.querySelector('.qc-needs-correction').addEventListener('click',()=>{f.querySelector('.qc-status').value='NEEDS_CORRECTION';if(!f.querySelector('.qc-notes').value.trim())f.querySelector('.qc-notes').focus();saveForm(card,f);});f.querySelector('.qc-unresolved-fast').addEventListener('click',()=>{f.querySelector('.qc-status').value='UNRESOLVED';f.querySelector('.qc-primary').value='';if(!f.querySelector('.qc-reason').value)f.querySelector('.qc-reason').value='INSUFFICIENT_EVIDENCE';saveForm(card,f);});f.querySelector('.qc-export-corrections').addEventListener('click',exportCorrections);",
        "fast action listeners",
    )
    text = replace_once(
        text,
        "if(error){f.querySelector('.qc-error').textContent=error;return;}",
        "if(error){f.querySelector('.qc-error').textContent=error;return false;}",
        "save return false",
    )
    text = replace_once(
        text,
        "persist(REVIEW_KEY,reviews);refresh();}",
        "persist(REVIEW_KEY,reviews);refresh();return true;}",
        "save return true",
    )

    PREVIEW.write_text(text, encoding="utf-8", newline="")
    print(f"embedded_samples={len(json.loads(payload))} payload_bytes={len(payload)}")


if __name__ == "__main__":
    main()
