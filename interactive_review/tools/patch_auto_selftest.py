"""One-time deterministic insertion of AUTO_QC browser self-tests."""
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "preview.html"
text = path.read_text(encoding="utf-8")
old = "const progressCells=[...document.querySelectorAll('.qc-progress-table tbody tr td:nth-child(2)')].reduce((sum,td)=>sum+Number(td.textContent),0);results.push(['progress_total_400',progressCells===400]);"
new = "const progressTables=[...document.querySelectorAll('.qc-progress-table')],progressOk=progressTables.length===2&&progressTables.every(table=>[...table.querySelectorAll('tbody tr td:nth-child(2)')].reduce((sum,td)=>sum+Number(td.textContent),0)===400);results.push(['dual_progress_each_total_400',progressOk]);"
if text.count(old) != 1:
    raise RuntimeError("area progress self-test marker mismatch")
text = text.replace(old, new, 1)
marker = "\n})();\n</script></html>"
block = r'''
  if(pageParams.get('qc_auto_selftest')==='1'&&focusId&&byId[focusId]){const output=document.createElement('pre');output.id='qcAutoSelfTest';output.className='qc-notice';output.textContent='AUTO QC SELFTEST RUNNING';document.body.prepend(output);(async()=>{const f=byId[focusId].querySelector('.qc-form');for(let i=0;i<160&&!f._areaReady;i++)await new Promise(r=>setTimeout(r,50));const results=[],tool=f._areaTool,ref=tool?.states.find(s=>s.sceneId===tool.referenceSceneId&&s.geometry);results.push(['auto_sample_count_400',Object.keys(AUTO_QC).length===400]);results.push(['auto_scene_count_777',Object.values(AUTO_QC).reduce((n,s)=>n+Object.keys(s.scenes||{}).length,0)===777]);results.push(['overlay_controls_present',!!tool?.showAuto&&!!tool?.showScl]);results.push(['auto_summary_present',!!f.querySelector('.qc-auto-summary')?.textContent.includes('AUTO_DRAFT_UNAPPROVED')]);results.push(['fast_workflow_buttons',f.querySelectorAll('.qc-fast-actions button').length===4]);results.push(['dual_progress_tables',document.querySelectorAll('.qc-progress-table').length===2]);if(ref){const expected=ref.auto?.grid?.reduce((n,c)=>n+Number(c.a||0),0)||0;results.push(['exact_polygon_area_weights',expected>240000&&Math.abs(ref.geometry.insideCount-expected)<.001]);ref.cells.fill(null);ref.cellFractions.fill(null);const idx=Array.from(ref.geometry.weights).findIndex(Boolean);ref.cellFractions[idx]={WATER:.4,TREES:.35,BARE:.25};ref.cells[idx]='WATER';const totals=sceneTotals(ref),weight=ref.geometry.weights[idx];results.push(['mixed_cell_fraction_water',Math.abs(totals.counts.WATER-weight*.4)<1e-7]);results.push(['mixed_cell_fraction_trees',Math.abs(totals.counts.TREES-weight*.35)<1e-7]);results.push(['mixed_cell_fraction_bare',Math.abs(totals.counts.BARE-weight*.25)<1e-7]);results.push(['mixed_cell_no_double_count',Math.abs(totals.annotated-weight)<1e-7]);}const ok=results.every(([,v])=>v===true);output.textContent=(ok?'AUTO QC SELFTEST PASS':'AUTO QC SELFTEST FAIL')+'\n'+results.map(x=>x[0]+': '+x[1]).join('\n');document.title=ok?'QC_AUTO_SELFTEST_PASS':'QC_AUTO_SELFTEST_FAIL';})().catch(e=>{output.textContent='AUTO QC SELFTEST FAIL\n'+e.stack;document.title='QC_AUTO_SELFTEST_FAIL';});}
'''
if text.count(marker) != 1:
    raise RuntimeError("script closing marker mismatch")
text = text.replace(marker, block + marker, 1)
path.write_text(text, encoding="utf-8", newline="")
print("auto self-test inserted")
