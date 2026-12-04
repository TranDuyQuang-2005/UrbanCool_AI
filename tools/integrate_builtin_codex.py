from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "preview.html"
CODEX_PATH = ROOT / "UrbanCool_AI_Drafts_Review_Interactive" / "codex_unresolved_suggestions.json"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one occurrence, found {count}")
    return text.replace(old, new, 1)


def replace_re(text: str, pattern: str, replacement: str, label: str) -> str:
    text, count = re.subn(pattern, lambda _match: replacement, text, count=1, flags=re.S)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text


raw = json.loads(CODEX_PATH.read_text(encoding="utf-8"))
suggestions = raw["suggestions"]
if len(suggestions) != 75:
    raise RuntimeError(f"Expected 75 Codex suggestions, found {len(suggestions)}")
by_id = {item["sample_id"]: item for item in suggestions}
if len(by_id) != len(suggestions):
    raise RuntimeError("Duplicate sample_id in Codex suggestions")
if sum(item.get("proposed_primary_label") is not None for item in suggestions) != 67:
    raise RuntimeError("Expected exactly 67 labeled Codex suggestions")

html = HTML_PATH.read_text(encoding="utf-8")

# Remove an earlier generated block so this script is idempotent.
html = re.sub(
    r"\n  const BUILTIN_CODEX = .*?; // BUILTIN_CODEX_GENERATED\n",
    "\n",
    html,
    count=1,
    flags=re.S,
)
embedded = json.dumps(by_id, ensure_ascii=False, separators=(",", ":"))
html = replace_once(
    html,
    "  const CODEX_KEY = 'urbancool_offline_codex_proposals_v1';\n",
    "  const CODEX_KEY = 'urbancool_offline_codex_proposals_v1';\n"
    f"  const BUILTIN_CODEX = {embedded}; // BUILTIN_CODEX_GENERATED\n",
    "embed Codex data",
)

# On a previously integrated file, refreshing the embedded source is the only
# generated change required. This keeps repeated runs safe and avoids touching
# hand-edited UI logic.
if "function combinedProposal(id)" in html:
    HTML_PATH.write_text(html, encoding="utf-8", newline="\n")
    print(f"Refreshed built-in Codex data in {HTML_PATH}")
    print("Built-in Codex: 75 total, 67 labeled, 8 unresolved")
    raise SystemExit(0)

html = replace_once(
    html,
    "<select id=\"filter\"><option value=\"all\">Tất cả 397 mẫu có ảnh</option><option value=\"null\">75 mẫu ban đầu chưa chốt (còn lại)</option><option value=\"review\">Cần xem kỹ (còn lại)</option><option value=\"pending\">Chưa hoàn thành trong HTML</option><option value=\"saved\">Đã chốt trong HTML</option><option value=\"unresolved\">Đã lưu Chưa xác định</option></select>",
    "<select id=\"filter\"><option value=\"all\">Tất cả 397 mẫu có ảnh</option><option value=\"labeled_pending\">Có nhãn – Chờ xác nhận</option><option value=\"confirmed\">Đã xác nhận</option><option value=\"needs_correction\">Nhãn chưa hợp lý – Cần sửa</option><option value=\"unresolved\">Chưa xác định</option><option value=\"missing\">Thiếu ảnh (xem trong dashboard)</option></select>",
    "filter options",
)
html = html.replace("Xem mẫu chưa chốt", "Xem 8 mẫu chưa xác định")

css = """
.qc-state--pending {background:#fff4cf;color:#725000;border-color:#e2c05b}
.qc-state--correction {background:#ffe7e3;color:#8b2720;border-color:#db8178}
.qc-proposal-source {display:inline-block;margin-left:7px;padding:2px 6px;border-radius:10px;background:#e9f1ff;color:#234f8a;font-size:.72rem;font-weight:700;vertical-align:middle}
.qc-conflict-warning {margin:8px 0;padding:8px 10px;border:1px solid #d88b42;border-radius:6px;background:#fff1e5;color:#7b3108;font-weight:650}
.qc-conflict-warning small {display:block;margin-top:3px;font-weight:400}
"""
if ".qc-proposal-source" not in html:
    html = replace_once(html, "</style>", css + "</style>", "append status CSS")

html = replace_once(
    html,
    "  let codex = readStorage(CODEX_KEY);",
    "  let codex = {...BUILTIN_CODEX,...readStorage(CODEX_KEY)};",
    "merge built-in Codex",
)

workflow = r'''  function parseOriginalProposal(card){
    const primary=card.dataset.originalLabel||card.dataset.label;
    if(!primary||primary==='UNRESOLVED')return null;
    const meta=Array.from(card.children).find(el=>el.tagName==='P'&&!el.classList.contains('note'))?.textContent||'';
    const confidence=meta.match(/confidence\s+(HIGH|MEDIUM|LOW)/i)?.[1]?.toUpperCase()||'LOW';
    const secondaryText=meta.match(/lớp phụ\/ứng viên:\s*(.*?)\s*·/i)?.[1]||'';
    const secondary=secondaryText.split(',').map(v=>v.trim()).filter(v=>CLASS_NAMES.includes(v)&&v!==primary);
    const note=card.querySelector(':scope > .note')?.textContent?.trim()||'';
    return {sample_id:card.dataset.sampleId,proposed_primary_label:primary,secondary_labels:secondary,confidence,mixed_cover:/cần xem kỹ:\s*True/i.test(meta),notes:note,scene_ids:inspect(card),proposal_source:'ORIGINAL_AI'};
  }
  function combinedProposal(id){const card=byId[id];if(!card)return null;const original=parseOriginalProposal(card);if(original)return original;const supplement=codex[id];return supplement?.proposed_primary_label?supplement:null;}
  function proposalPrefill(proposal){return proposal?{status:'IN_PROGRESS',primary_label:proposal.proposed_primary_label||null,secondary_labels:[...(proposal.secondary_labels||[])],confidence:proposal.confidence||'',mixed_cover:Boolean(proposal.mixed_cover),confirmation_method:'VISUAL_INTERPRETATION',evidence_sources:(proposal.proposal_source||'AI_PROPOSAL')+'; ảnh Sentinel-2 trong phiếu QC',notes:proposal.notes||''}:{status:'IN_PROGRESS',secondary_labels:[]};}
  function proposalState(id){
    if(MISSING_IMAGE_IDS.includes(id))return 'MISSING';
    const review=reviews[id];
    if(review?.status==='REVIEWED'||review?.status==='CORRECTED_CONFIRMED')return 'CONFIRMED';
    if(review?.status==='NEEDS_CORRECTION')return 'NEEDS_CORRECTION';
    if(review?.status==='UNRESOLVED')return 'UNRESOLVED';
    if(review?.primary_label||combinedProposal(id))return 'LABELED_PENDING';
    return 'UNRESOLVED';
  }
  function effectiveLabel(id){const review=reviews[id];if(review?.status==='UNRESOLVED')return null;if(review?.primary_label)return review.primary_label;return combinedProposal(id)?.proposed_primary_label||null;}
  function stateLabel(v){return v==='CONFIRMED'?'Đã xác nhận':v==='NEEDS_CORRECTION'?'Nhãn chưa hợp lý – Cần sửa':v==='UNRESOLVED'?'Chưa xác định':v==='MISSING'?'Thiếu ảnh':'Có nhãn – Chờ xác nhận';}
  function spectralConflict(id,label){
    const sample=AUTO_QC[id],scene=sample?.scenes?Object.values(sample.scenes)[0]:null,e=scene?.evidence_fractions;
    if(!e||!label)return null;
    const water=Number(e.OPEN_WATER||0),vegetation=Number(e.DENSE_GREEN_VEGETATION||0)+Number(e.HERBACEOUS_OR_CROP_VEGETATION||0),dry=Number(e.DRY_MINERAL_OR_IMPERVIOUS||0);
    if(label==='WATER'&&water<0.15&&Math.max(vegetation,dry)>0.50)return 'Đề xuất WATER nhưng bằng chứng đa phổ cảnh tham chiếu cho thấy WATER thấp và một nhóm bề mặt khác chiếm ưu thế.';
    if(label!=='WATER'&&water>0.60)return 'Đề xuất '+label+' nhưng bằng chứng đa phổ cảnh tham chiếu cho thấy ứng viên WATER chiếm tỷ lệ rất cao.';
    if(['BUILT','BARE'].includes(label)&&dry<0.15&&vegetation>0.55)return 'Đề xuất '+label+' nhưng nhóm phổ khô/khoáng–không thấm thấp hơn rõ rệt so với thực vật.';
    if(['TREES','GRASS','CROPS','SHRUB_SCRUB'].includes(label)&&vegetation<0.15&&Math.max(water,dry)>0.55)return 'Đề xuất '+label+' nhưng bằng chứng đa phổ hỗ trợ thực vật thấp hơn rõ rệt so với nhóm bề mặt khác.';
    return null;
  }
  function updateBadge(card){const id=card.dataset.sampleId,badge=card.querySelector('.qc-state');if(!badge)return;const st=proposalState(id);badge.textContent=stateLabel(st);badge.className='qc-state '+(st==='CONFIRMED'?'qc-state--reviewed':st==='UNRESOLVED'?'qc-state--unresolved':st==='NEEDS_CORRECTION'?'qc-state--correction':'qc-state--pending');}
  function applyCombinedPresentation(){for(const card of cards){
    if(!card.dataset.originalLabel)card.dataset.originalLabel=card.dataset.label;
    const id=card.dataset.sampleId,proposal=combinedProposal(id),label=proposal?.proposed_primary_label||'';
    card.dataset.combinedLabel=label||'UNRESOLVED';card.dataset.proposalSource=proposal?.proposal_source||'PENDING_REFERENCE';
    const h2=card.querySelector('h2');
    if(h2&&card.dataset.originalLabel==='UNRESOLVED'&&label){const node=Array.from(h2.childNodes).find(n=>n.nodeType===Node.TEXT_NODE);if(node)node.textContent=node.textContent.replace(/—\s*CHƯA CHỐT\s*$/,'— '+label+' ');if(!h2.querySelector('.qc-proposal-source')){const tag=document.createElement('span');tag.className='qc-proposal-source';tag.textContent='CODEX';h2.appendChild(tag);}}
    card.querySelector('.qc-conflict-warning')?.remove();const conflict=spectralConflict(id,effectiveLabel(id));if(conflict){const box=document.createElement('div');box.className='qc-conflict-warning';box.innerHTML='⚠ '+escapeHTML(conflict)+'<small>Cảnh báo heuristic hỗ trợ QC, không phải kết luận phân loại và không tự thay đổi nhãn.</small>';h2?.insertAdjacentElement('afterend',box);}
  }}
  function filterCards(){const v=search.value.toLowerCase().trim(),f=filterSelect.value;let visible=0;for(const card of cards){const id=card.dataset.sampleId,st=proposalState(id),matchText=id.toLowerCase().includes(v);const matchType=f==='all'||f==='labeled_pending'&&st==='LABELED_PENDING'||f==='confirmed'&&st==='CONFIRMED'||f==='needs_correction'&&st==='NEEDS_CORRECTION'||f==='unresolved'&&st==='UNRESOLVED'||f==='missing'&&st==='MISSING';card.hidden=!(matchText&&matchType);if(!card.hidden)visible++;}filterCount.textContent=' Hiện '+visible+' mẫu'+(f==='missing'?' (3 ID thiếu ảnh nằm trong dashboard)':'');}
'''
html = replace_re(
    html,
    r"  function stateLabel\(v\).*?  function embeddedForScene",
    workflow + "  function embeddedForScene",
    "replace workflow state/filter block",
)

dashboard = r'''  function renderProgress(){if(!progressTable)return;
    const ids=[...new Set([...Object.keys(byId),...MISSING_IMAGE_IDS])],sourceGroups={ORIGINAL_AI:[],CODEX_SUPPLEMENTARY:[],UNRESOLVED:[],PENDING_REFERENCE:[]},stateGroups={LABELED_PENDING:[],CONFIRMED:[],NEEDS_CORRECTION:[],UNRESOLVED:[],MISSING:[]};
    for(const id of ids){if(MISSING_IMAGE_IDS.includes(id))sourceGroups.PENDING_REFERENCE.push(id);else{const proposal=combinedProposal(id);if(!proposal)sourceGroups.UNRESOLVED.push(id);else if(proposal.proposal_source==='ORIGINAL_AI')sourceGroups.ORIGINAL_AI.push(id);else sourceGroups.CODEX_SUPPLEMENTARY.push(id);}stateGroups[proposalState(id)].push(id);}
    const table=(title,groups,labels)=>'<h4>'+title+'</h4><table class="qc-progress-table"><thead><tr><th>Trạng thái</th><th>Số mẫu</th><th>Sample ID</th></tr></thead><tbody>'+Object.keys(groups).map(key=>'<tr><td>'+labels[key]+'</td><td>'+groups[key].length+'</td><td><div class="qc-progress-ids">'+(groups[key].join(', ')||'—')+'</div></td></tr>').join('')+'</tbody><tfoot><tr><th>Tổng</th><th>'+ids.length+'</th><th>AI/Codex chỉ là đề xuất; chỉ review của người dùng mới được tính là đã xác nhận.</th></tr></tfoot></table>';
    progressTable.innerHTML=table('Nguồn nhãn đề xuất tổng hợp',sourceGroups,{ORIGINAL_AI:'ORIGINAL_AI – có nhãn',CODEX_SUPPLEMENTARY:'CODEX_SUPPLEMENTARY – có nhãn',UNRESOLVED:'Chưa xác định',PENDING_REFERENCE:'Thiếu ảnh / PENDING_REFERENCE'})+table('Trạng thái kiểm tra hiện tại',stateGroups,{LABELED_PENDING:'Có nhãn – Chờ xác nhận',CONFIRMED:'Đã xác nhận',NEEDS_CORRECTION:'Nhãn chưa hợp lý – Cần sửa',UNRESOLVED:'Chưa xác định',MISSING:'Thiếu ảnh'});
  }
  function refresh(){applyCombinedPresentation();const ids=[...Object.keys(byId),...MISSING_IMAGE_IDS],states=ids.map(proposalState),proposalCount=Object.keys(byId).filter(id=>Boolean(combinedProposal(id))).length,unresolved=Object.keys(byId).filter(id=>!combinedProposal(id)).length,confirmed=states.filter(v=>v==='CONFIRMED').length,correction=states.filter(v=>v==='NEEDS_CORRECTION').length;
    stats.innerHTML='<div class="qc-stat"><strong>'+proposalCount+'</strong><small>Có nhãn đề xuất</small></div><div class="qc-stat"><strong>'+unresolved+'</strong><small>Chưa xác định</small></div><div class="qc-stat"><strong>'+confirmed+'</strong><small>Đã xác nhận</small></div><div class="qc-stat"><strong>'+correction+'</strong><small>Cần sửa</small></div><div class="qc-stat"><strong>3</strong><small>Thiếu ảnh</small></div><div class="qc-stat"><strong>400</strong><small>Tổng bộ QC</small></div>';
    for(const card of cards)updateBadge(card);renderProgress();filterCards();}
'''
html = replace_re(
    html,
    r"  function renderProgress\(\).*?  function toClassOptions",
    dashboard + "  function toClassOptions",
    "replace dashboard",
)

html = replace_once(
    html,
    "    const id=card.dataset.sampleId,r=reviews[id]||{},original=card.dataset.label==='UNRESOLVED'?'UNRESOLVED':card.dataset.label,supplement=codex[id];",
    "    const id=card.dataset.sampleId,hasReview=Object.prototype.hasOwnProperty.call(reviews,id),r=reviews[id]||{},proposal=combinedProposal(id),formValue=hasReview?r:proposalPrefill(proposal),original=card.dataset.originalLabel==='UNRESOLVED'?'UNRESOLVED':card.dataset.originalLabel,supplement=codex[id],conflict=spectralConflict(id,effectiveLabel(id));",
    "form model",
)
html = replace_once(
    html,
    "'<div class=\"qc-provenance\"><div class=\"qc-source-box\"><strong>ORIGINAL_AI</strong>'+(escapeHTML(original))+' · giải đoán RGB, NOT_MEASURED</div><div class=\"qc-source-box\"><strong>CODEX_SUPPLEMENTARY</strong>'+(supplement?escapeHTML(supplement.proposed_primary_label||'UNRESOLVED')+' · '+escapeHTML(supplement.confidence||'LOW'):'Không có')+'</div><div class=\"qc-source-box\"><strong>USER_CONFIRMATION</strong>'+(r.primary_label?escapeHTML(r.primary_label)+' · '+escapeHTML(r.status||'IN_PROGRESS'):'Chưa có nhãn người dùng')+'</div></div>'+ ",
    "'<div class=\"qc-provenance\"><div class=\"qc-source-box\"><strong>ORIGINAL_AI</strong>'+(escapeHTML(original))+' · giải đoán RGB, NOT_MEASURED</div><div class=\"qc-source-box\"><strong>CODEX_SUPPLEMENTARY</strong>'+(supplement?escapeHTML(supplement.proposed_primary_label||'UNRESOLVED')+' · '+escapeHTML(supplement.confidence||'LOW'):'Không có')+'</div><div class=\"qc-source-box\"><strong>ĐỀ XUẤT ĐANG HIỂN THỊ</strong>'+(proposal?escapeHTML(proposal.proposed_primary_label)+' · '+escapeHTML(proposal.proposal_source||'AI_PROPOSAL'):'UNRESOLVED')+'</div><div class=\"qc-source-box\"><strong>USER_CONFIRMATION</strong>'+(r.primary_label?escapeHTML(r.primary_label)+' · '+escapeHTML(r.status||'IN_PROGRESS'):'Chưa có nhãn người dùng')+'</div></div>'+(conflict?'<div class=\"qc-conflict-warning\">⚠ '+escapeHTML(conflict)+'<small>Cảnh báo heuristic; cần người dùng đối chiếu ảnh và diện tích.</small></div>':'')+ ",
    "form provenance",
)
for old, new, label in [
    ("toStatusOptions(r.status||'IN_PROGRESS')", "toStatusOptions(formValue.status||'IN_PROGRESS')", "status prefill"),
    ("toClassOptions(r.primary_label||'')", "toClassOptions(formValue.primary_label||'')", "primary prefill"),
    ("secondaryChecks(r.secondary_labels||[])", "secondaryChecks(formValue.secondary_labels||[])", "secondary prefill"),
    ("r.confirmation_method==='VISUAL_INTERPRETATION'", "formValue.confirmation_method==='VISUAL_INTERPRETATION'", "visual method prefill"),
    ("r.confirmation_method==='MANUAL_GRID_ANNOTATION'", "formValue.confirmation_method==='MANUAL_GRID_ANNOTATION'", "area method prefill"),
    ("toConfOptions(r.confidence||'')", "toConfOptions(formValue.confidence||'')", "confidence prefill"),
    ("(r.mixed_cover?'checked':'')", "(formValue.mixed_cover?'checked':'')", "mixed prefill"),
    ("escapeHTML(r.reference_date||'')", "escapeHTML(formValue.reference_date||'')", "date prefill"),
    ("escapeHTML(r.evidence_sources||'')", "escapeHTML(formValue.evidence_sources||'')", "evidence prefill"),
    ("toReasons(r.unresolved_reason||'')", "toReasons(formValue.unresolved_reason||'')", "reason prefill"),
    ("escapeHTML(r.notes||'')", "escapeHTML(formValue.notes||'')", "notes prefill"),
]:
    html = replace_once(html, old, new, label)

html = replace_once(
    html,
    "document.getElementById('goUnresolved').addEventListener('click',()=>{filterSelect.value='null';",
    "document.getElementById('goUnresolved').addEventListener('click',()=>{filterSelect.value='unresolved';",
    "unresolved button",
)

html = replace_once(
    html,
    "window.__urbancoolQC={openSample:id=>{const card=byId[id];if(!card)throw Error('Unknown sample');showForm(card);return card;},getReview:id=>reviews[id]||null,getCodex:id=>codex[id]||null,areaMeasurementFromTool,addCodexSuggestions,importReviews};",
    "window.__urbancoolQC={openSample:id=>{const card=byId[id];if(!card)throw Error('Unknown sample');showForm(card);return card;},getReview:id=>reviews[id]||null,getCodex:id=>codex[id]||null,getCombinedProposal:combinedProposal,getProposalState:proposalState,getEffectiveLabel:effectiveLabel,areaMeasurementFromTool,addCodexSuggestions,importReviews};",
    "test API",
)

selftest = r'''  if(pageParams.get('qc_label_selftest')==='1'){
    const output=document.createElement('pre');output.id='qcLabelSelfTest';output.className='qc-notice';document.body.prepend(output);
    try{const ids=Object.keys(byId),builtin=Object.values(BUILTIN_CODEX),labeled=ids.filter(id=>Boolean(combinedProposal(id))),unresolved=ids.filter(id=>!combinedProposal(id)),results=[];
      results.push(['builtin_total',builtin.length===75,builtin.length]);results.push(['builtin_labeled',builtin.filter(v=>v.proposed_primary_label).length===67,builtin.filter(v=>v.proposed_primary_label).length]);results.push(['original_labeled',ids.filter(id=>byId[id].dataset.originalLabel!=='UNRESOLVED').length===322,ids.filter(id=>byId[id].dataset.originalLabel!=='UNRESOLVED').length]);results.push(['combined_labeled',labeled.length===389,labeled.length]);results.push(['combined_unresolved',unresolved.length===8,unresolved.length]);results.push(['missing_reference',MISSING_IMAGE_IDS.length===3,MISSING_IMAGE_IDS.length]);
      const testId=builtin.find(v=>v.proposed_primary_label)?.sample_id,testProposal=combinedProposal(testId),had=Object.prototype.hasOwnProperty.call(reviews,testId),saved=reviews[testId];delete reviews[testId];showForm(byId[testId]);const form=byId[testId].querySelector('.qc-form'),selectedSecondary=[...form.querySelectorAll('.qc-checks input:checked')].map(el=>el.value);results.push(['codex_prefill_primary',form.querySelector('.qc-primary').value===testProposal.proposed_primary_label,form.querySelector('.qc-primary').value]);results.push(['codex_prefill_confidence',form.querySelector('.qc-confidence').value===testProposal.confidence,form.querySelector('.qc-confidence').value]);results.push(['codex_prefill_secondary',selectedSecondary.slice().sort().join('|')===(testProposal.secondary_labels||[]).slice().sort().join('|'),selectedSecondary.join('|')]);results.push(['codex_prefill_mixed',form.querySelector('.qc-mixed').checked===Boolean(testProposal.mixed_cover),form.querySelector('.qc-mixed').checked]);filterSelect.value='unresolved';filterCards();results.push(['unresolved_filter_count',cards.filter(card=>!card.hidden).length===8,cards.filter(card=>!card.hidden).length]);filterSelect.value='all';filterCards();reviews[testId]={status:'NEEDS_CORRECTION',primary_label:'TREES'};results.push(['manual_review_priority',proposalState(testId)==='NEEDS_CORRECTION'&&effectiveLabel(testId)==='TREES',proposalState(testId)+'/'+effectiveLabel(testId)]);if(had)reviews[testId]=saved;else delete reviews[testId];
      const ok=results.every(v=>v[1]);output.textContent=(ok?'LABEL SELFTEST PASS':'LABEL SELFTEST FAIL')+'\n'+results.map(v=>v[0]+': '+v[2]).join('\n');document.title=ok?'QC_LABEL_SELFTEST_PASS':'QC_LABEL_SELFTEST_FAIL';refresh();
    }catch(e){output.textContent='LABEL SELFTEST FAIL\n'+e.stack;document.title='QC_LABEL_SELFTEST_FAIL';}
  }
'''
html = replace_once(
    html,
    "  if(pageParams.get('qc_selftest')==='1'&&focusId&&byId[focusId]){",
    selftest + "  if(pageParams.get('qc_selftest')==='1'&&focusId&&byId[focusId]){",
    "label browser selftest",
)

HTML_PATH.write_text(html, encoding="utf-8", newline="\n")
print(f"Updated {HTML_PATH}")
print("Built-in Codex: 75 total, 67 labeled, 8 unresolved")
