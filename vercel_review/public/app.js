"use strict";

const LABELS=["WATER","TREES","GRASS","FLOODED_VEGETATION","CROPS","SHRUB_SCRUB","BUILT","BARE","SNOW_ICE"];
const LABEL_VI={WATER:"Nước",TREES:"Cây gỗ",GRASS:"Cỏ",FLOODED_VEGETATION:"Thực vật ngập nước",CROPS:"Cây trồng",SHRUB_SCRUB:"Cây bụi",BUILT:"Bề mặt xây dựng",BARE:"Đất trống",SNOW_ICE:"Tuyết và băng"};
const STATUS_VI={UNPROCESSED:"Chưa xử lý",COMPLETED:"Đã hoàn thành",UNDETERMINED:"Chưa xác định",PENDING_REFERENCE:"Thiếu ảnh"};
const state={account:null,csrf:sessionStorage.getItem("urbancoolCsrf")||"",samples:[],filtered:[],currentId:null};
const $=id=>document.getElementById(id);
const esc=value=>String(value??"").replace(/[&<>'"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[c]));

async function api(path,options={}){
  const headers={"Content-Type":"application/json",...(options.headers||{})};
  if(options.mutation)headers["X-CSRF-Token"]=state.csrf;
  const response=await fetch(path,{credentials:"same-origin",...options,headers});
  if(!response.ok){let message=`HTTP ${response.status}`;try{message=(await response.json()).detail||message}catch{}const error=new Error(message);error.status=response.status;throw error}
  return response;
}
function toast(message,error=false){const node=$("toast");node.textContent=message;node.className=error?"show error":"show";clearTimeout(toast.timer);toast.timer=setTimeout(()=>node.className="",4000)}
function showLogin(message=""){$("login-view").classList.remove("hidden");$("app-view").classList.add("hidden");$("login-message").textContent=message}
function showApp(){$("login-view").classList.add("hidden");$("app-view").classList.remove("hidden");$("account-name").textContent=`@${state.account.username}`}

async function init(){
  bindEvents();renderLabels();
  try{state.account=await api("/api/auth/me").then(r=>r.json());if(!state.csrf){showLogin("Vui lòng đăng nhập lại để khôi phục phiên bảo mật.");return}showApp();await loadSamples()}catch{showLogin()}
}
function bindEvents(){
  $("login-form").addEventListener("submit",login);
  $("logout-button").addEventListener("click",logout);
  $("export-button").addEventListener("click",exportCsv);
  $("status-filter").addEventListener("change",applyFilters);
  $("sample-search").addEventListener("input",applyFilters);
  $("sample-list").addEventListener("click",event=>{const button=event.target.closest("button[data-sample]");if(button){state.currentId=button.dataset.sample;hideConflict();renderAll()}});
  $("scene-select").addEventListener("change",renderScene);
  $("save-button").addEventListener("click",()=>save(false));
  $("save-next-button").addEventListener("click",()=>save(true));
  $("reload-button").addEventListener("click",reloadAfterConflict);
  document.querySelectorAll(".expand").forEach(button=>button.addEventListener("click",()=>$(button.dataset.image).requestFullscreen?.()));
}
async function login(event){
  event.preventDefault();$("login-message").textContent="Đang xác thực…";
  try{const data=await api("/api/auth/login",{method:"POST",body:JSON.stringify({username:$("login-username").value,password:$("login-password").value})}).then(r=>r.json());state.account=data.account;state.csrf=data.csrf_token;sessionStorage.setItem("urbancoolCsrf",state.csrf);$("login-password").value="";showApp();await loadSamples()}catch(error){$("login-message").textContent=error.message}
}
async function logout(){try{await api("/api/auth/logout",{method:"POST",mutation:true})}catch{}sessionStorage.removeItem("urbancoolCsrf");state.csrf="";state.account=null;showLogin("Bạn đã đăng xuất.")}

async function loadSamples(){
  const current=state.currentId;
  state.samples=(await api("/api/samples").then(r=>r.json())).samples;
  state.currentId=current&&state.samples.some(s=>s.sample_id===current)?current:null;
  renderStats();applyFilters();
}
function renderStats(){
  const counts={UNPROCESSED:0,COMPLETED:0,UNDETERMINED:0,PENDING_REFERENCE:0};state.samples.forEach(s=>counts[s.status]++);
  const cards=[["Tổng số mẫu",state.samples.length],["Có ảnh tham chiếu",state.samples.filter(s=>s.scenes.length).length],["Chưa xử lý",counts.UNPROCESSED],["Đã hoàn thành",counts.COMPLETED],["Chưa xác định",counts.UNDETERMINED],["Thiếu ảnh",counts.PENDING_REFERENCE]];
  $("stats-strip").innerHTML=cards.map(([label,value])=>`<div><span>${label}</span><strong>${value}</strong></div>`).join("");
}
function applyFilters(){
  const status=$("status-filter").value,term=$("sample-search").value.trim().toLowerCase();
  state.filtered=state.samples.filter(s=>(status==="ALL"||s.status===status)&&(!term||s.sample_id.toLowerCase().includes(term)));
  if(!state.currentId||!state.filtered.some(s=>s.sample_id===state.currentId))state.currentId=state.filtered[0]?.sample_id||null;
  renderAll();
}
function currentSample(){return state.samples.find(s=>s.sample_id===state.currentId)}
function renderAll(){renderSampleList();renderSample()}
function renderSampleList(){
  $("queue-count").textContent=state.filtered.length;
  $("sample-list").innerHTML=state.filtered.map(s=>`<button data-sample="${s.sample_id}" class="${s.sample_id===state.currentId?"selected":""}"><span><strong>${s.sample_id}</strong><small>${esc(s.former_region||"Chưa xác định khu vực")}</small></span><i class="dot ${s.status.toLowerCase()}"></i></button>`).join("")||'<p class="empty-state">Không có mẫu phù hợp.</p>';
}
function renderSample(){
  const s=currentSample();
  if(!s){$("sample-header").className="sample-header empty-state";$("sample-header").textContent="Không có mẫu để hiển thị.";$("imagery-panel").classList.add("hidden");$("review-form").classList.add("hidden");$("missing-reference").classList.add("hidden");return}
  $("sample-header").className="sample-header";$("sample-header").innerHTML=`<div><p class="eyebrow">MẪU ĐANG XEM</p><h2>${s.sample_id}</h2></div><div class="sample-facts"><span>Ô lưới <strong>${esc(s.cell_id)}</strong></span><span>Khu vực <strong>${esc(s.former_region||"—")}</strong></span><span>Khối <strong>${esc(s.spatial_block_id||"—")}</strong></span></div>`;
  $("status-badge").textContent=STATUS_VI[s.status];$("status-badge").className=`status-pill ${s.status.toLowerCase()}`;
  const ready=s.scenes.length>0;$("imagery-panel").classList.toggle("hidden",!ready);$("review-form").classList.toggle("hidden",!ready);$("missing-reference").classList.toggle("hidden",ready);
  if(!ready)return;
  $("scene-select").innerHTML=s.scenes.map(scene=>`<option value="${esc(scene.reference_scene_id)}">${esc(scene.reference_scene_id)} · ${scene.acquisition_timestamp.slice(0,10)}</option>`).join("");
  const selected=s.review?.scene_id;if(selected&&s.scenes.some(scene=>scene.reference_scene_id===selected))$("scene-select").value=selected;
  renderScene();fillForm(s);renderReference(s.reference);
}
function renderScene(){
  const s=currentSample();if(!s)return;const scene=s.scenes.find(item=>item.reference_scene_id===$("scene-select").value)||s.scenes[0];
  $("context-image").src=scene.context_image_url;$("cell-image").src=scene.cell_image_url;$("scene-date").textContent=new Date(scene.acquisition_timestamp).toLocaleDateString("vi-VN");
  $("scene-metadata").innerHTML=[["Mây",`${Number(scene.cloud_percent).toFixed(1)}%`],["Bóng mây",`${Number(scene.cloud_shadow_percent).toFixed(1)}%`],["Độ phủ hợp lệ",`${Number(scene.valid_coverage_percent).toFixed(1)}%`],["Độ phân giải",`${scene.spatial_resolution_m} m/pixel`]].map(([label,value])=>`<div><span>${label}</span><strong>${value}</strong></div>`).join("");
  $("google-link").href=s.google_satellite_url;$("bing-link").href=s.bing_aerial_url;
}
function renderLabels(){
  $("primary-labels").innerHTML=LABELS.map(label=>`<label><input type="radio" name="primary" value="${label}"><span>${LABEL_VI[label]}</span></label>`).join("");
  $("secondary-labels").innerHTML=LABELS.map(label=>`<label><input type="checkbox" name="secondary" value="${label}"> ${LABEL_VI[label]}</label>`).join("");
  document.querySelectorAll('input[name="primary"]').forEach(node=>node.addEventListener("change",syncSecondaryLabels));
}
function syncSecondaryLabels(){
  const primary=document.querySelector('input[name="primary"]:checked')?.value;
  document.querySelectorAll('input[name="secondary"]').forEach(node=>{node.disabled=node.value===primary;if(node.disabled)node.checked=false});
}
function fillForm(s){
  const review=s.review||{};document.querySelectorAll('input[name="primary"]').forEach(node=>node.checked=node.value===review.primary_label);document.querySelectorAll('input[name="secondary"]').forEach(node=>node.checked=(review.secondary_labels||[]).includes(node.value));syncSecondaryLabels();$("confidence").value=review.confidence||"";$("mixed-cover").checked=!!review.mixed_cover;$("uncertain").checked=!!review.uncertain;$("notes").value=review.notes||"";
}
function renderReference(reference){
  const box=$("reference-content");
  if(!reference){box.innerHTML='<p class="empty-state compact">Chưa có nhãn tham khảo cho mẫu này.</p>';return}
  box.innerHTML=`<dl><div><dt>Nhãn tham khảo</dt><dd>${esc(LABEL_VI[reference.proposed_primary_label]||"Chưa xác định")}</dd></div><div><dt>Độ tin cậy tham khảo</dt><dd>${esc(reference.confidence||"—")}</dd></div><div><dt>Cần kiểm tra bổ sung</dt><dd>${reference.needs_review?"Có":"Không"}</dd></div><div><dt>Nguồn / phương pháp</dt><dd>${esc(reference.proposal_source)}</dd></div></dl><p><strong>Căn cứ nhận diện:</strong> ${esc(reference.notes||"Không có ghi chú.")}</p>`;
}
function payload(){
  const s=currentSample();return {sample_id:s.sample_id,scene_id:$("scene-select").value,primary_label:document.querySelector('input[name="primary"]:checked')?.value||null,secondary_labels:[...document.querySelectorAll('input[name="secondary"]:checked')].map(node=>node.value),confidence:$("confidence").value,mixed_cover:$("mixed-cover").checked,uncertain:$("uncertain").checked,notes:$("notes").value,expected_updated_at:s.review?.updated_at_utc||null}
}
async function exportCsv(){
  try{const response=await api("/api/exports/reviews.csv");const blob=await response.blob();const url=URL.createObjectURL(blob);const link=document.createElement("a");link.href=url;link.download="urbancool-reviews.csv";link.click();URL.revokeObjectURL(url);toast("Đã xuất CSV.")}catch(error){toast(error.message,true)}
}
async function save(moveNext){
  const s=currentSample();if(!s)return;
  try{const result=await api(`/api/reviews/${encodeURIComponent(s.sample_id)}`,{method:"PUT",mutation:true,body:JSON.stringify(payload())}).then(r=>r.json());s.review=result.review;s.status=result.review.uncertain?"UNDETERMINED":"COMPLETED";toast("Đã lưu đánh giá.");hideConflict();renderStats();if(moveNext){advance()}else{applyFilters()}}catch(error){if(error.status===409){$("conflict-banner").classList.remove("hidden");toast("Có xung đột dữ liệu. Hãy tải lại trước khi lưu.",true)}else toast(error.message,true)}
}
function advance(){
  const index=state.filtered.findIndex(s=>s.sample_id===state.currentId);const remaining=state.filtered.filter((s,i)=>i>index&&s.status==="UNPROCESSED");state.currentId=(remaining[0]||state.filtered[index+1]||state.filtered[0])?.sample_id||null;applyFilters();
}
function hideConflict(){$("conflict-banner").classList.add("hidden")}
async function reloadAfterConflict(){try{await loadSamples();hideConflict();toast("Đã tải lại dữ liệu mới nhất.")}catch(error){toast(error.message,true)}}

init();
