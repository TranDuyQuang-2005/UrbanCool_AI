"""Install idempotent multispectral evidence controls in the existing preview."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "preview.html"


def one(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def main() -> None:
    text = PREVIEW.read_text(encoding="utf-8")
    if "qc-show-evidence" in text:
        print("multispectral_ui_already_installed")
        return
    text = one(
        text,
        "showAuto=host.querySelector('.qc-show-auto'),showScl=host.querySelector('.qc-show-scl'),comparison=host.querySelector('.qc-comparison')",
        "showAuto=host.querySelector('.qc-show-auto'),showScl=host.querySelector('.qc-show-scl'),showEvidence=host.querySelector('.qc-show-evidence'),showClusters=host.querySelector('.qc-show-clusters'),comparison=host.querySelector('.qc-comparison')",
        "selectors",
    )
    text = one(
        text,
        "states:[],dates:[],showGrid,showBoundary,showAuto,showScl,comparison,referenceSelect",
        "states:[],dates:[],showGrid,showBoundary,showAuto,showScl,showEvidence,showClusters,comparison,referenceSelect",
        "tool fields",
    )
    text = one(
        text,
        "autoImage:null,sclImage:null,geometry:null,tool",
        "autoImage:null,sclImage:null,evidenceImage:null,clusterImage:null,geometry:null,tool",
        "state images",
    )
    text = one(
        text,
        "state.autoImage=new Image();state.sclImage=new Image();state.autoImage.onload=()=>drawScene(state);state.sclImage.onload=()=>drawScene(state);state.autoImage.src=state.auto.auto;state.sclImage.src=state.auto.scl;const q=state.auto.fractions,fmt=n=>(100*(n||0)).toFixed(1)+'%';",
        "state.autoImage=new Image();state.sclImage=new Image();state.evidenceImage=new Image();state.clusterImage=new Image();[state.autoImage,state.sclImage,state.evidenceImage,state.clusterImage].forEach(image=>image.onload=()=>drawScene(state));state.autoImage.src=state.auto.auto;state.sclImage.src=state.auto.scl;if(state.auto.evidence)state.evidenceImage.src=state.auto.evidence;if(state.auto.clusters)state.clusterImage.src=state.auto.clusters;const q=state.auto.fractions,ef=state.auto.evidence_fractions||{},fmt=n=>(100*(n||0)).toFixed(1)+'%';",
        "load evidence images",
    )
    text = one(
        text,
        "'<b>AUTO_DRAFT_UNAPPROVED</b> · WATER '+fmt(q.WATER)+' · UNKNOWN '+fmt(q.UNKNOWN)+' · mây '+fmt(q.CLOUD)+' · bóng '+fmt(q.CLOUD_SHADOW)+' · nodata '+fmt(q.NODATA)+'<br><span class=\"qc-auto-warning\">'",
        "'<b>AUTO_DRAFT_UNAPPROVED</b> · WATER semantic '+fmt(q.WATER)+' · UNKNOWN semantic '+fmt(q.UNKNOWN)+' · mây '+fmt(q.CLOUD)+' · bóng '+fmt(q.CLOUD_SHADOW)+' · nodata '+fmt(q.NODATA)+(state.auto.evidence?'<br><b>Bằng chứng phổ (không phải nhãn 9 lớp):</b> thực vật dày '+fmt(ef.DENSE_GREEN_VEGETATION)+' · thân thảo/cây trồng '+fmt(ef.HERBACEOUS_OR_CROP_VEGETATION)+' · khoáng/xây dựng '+fmt(ef.DRY_MINERAL_OR_IMPERVIOUS)+' · ẩm hỗn hợp '+fmt(ef.MOIST_MIXED_SURFACE)+' · mơ hồ '+fmt(ef.SPECTRAL_AMBIGUOUS):'')+'<br><span class=\"qc-auto-warning\">'",
        "summary",
    )
    text = one(
        text,
        "if(state.tool.showScl?.checked&&state.sclImage?.complete)ctx.drawImage(state.sclImage,0,0,g.width,g.height);if(state.tool.showAuto?.checked&&state.autoImage?.complete)ctx.drawImage(state.autoImage,0,0,g.width,g.height);",
        "if(state.tool.showScl?.checked&&state.sclImage?.complete)ctx.drawImage(state.sclImage,0,0,g.width,g.height);if(state.tool.showClusters?.checked&&state.clusterImage?.complete&&state.clusterImage.naturalWidth)ctx.drawImage(state.clusterImage,0,0,g.width,g.height);if(state.tool.showEvidence?.checked&&state.evidenceImage?.complete&&state.evidenceImage.naturalWidth)ctx.drawImage(state.evidenceImage,0,0,g.width,g.height);if(state.tool.showAuto?.checked&&state.autoImage?.complete)ctx.drawImage(state.autoImage,0,0,g.width,g.height);",
        "render layers",
    )
    text = one(
        text,
        "showAuto.addEventListener('change',()=>tool.states.forEach(drawScene));showScl.addEventListener('change',()=>tool.states.forEach(drawScene));",
        "showAuto.addEventListener('change',()=>tool.states.forEach(drawScene));showScl.addEventListener('change',()=>tool.states.forEach(drawScene));showEvidence.addEventListener('change',()=>tool.states.forEach(drawScene));showClusters.addEventListener('change',()=>tool.states.forEach(drawScene));",
        "layer listeners",
    )
    text = one(
        text,
        '<label><input type="checkbox" class="qc-show-auto"> Lớp WATER nháp</label><label><input type="checkbox" class="qc-show-scl"> SCL QA</label>',
        '<label><input type="checkbox" class="qc-show-auto"> WATER semantic nháp</label><label><input type="checkbox" class="qc-show-evidence" checked> Bằng chứng đa phổ</label><label><input type="checkbox" class="qc-show-clusters"> Cụm phổ không tên</label><label><input type="checkbox" class="qc-show-scl"> SCL QA</label>',
        "controls",
    )
    PREVIEW.write_text(text, encoding="utf-8", newline="")
    print("multispectral_ui_installed")


if __name__ == "__main__":
    main()
