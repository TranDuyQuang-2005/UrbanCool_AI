(()=>{
  'use strict';

  const manifest=window.URBANCOOL_MANIFEST;
  const grid=window.URBANCOOL_GRID;
  const annual=window.URBANCOOL_ANNUAL_HOTSPOTS;
  const provenance=window.URBANCOOL_PROVENANCE;
  const model=window.URBANCOOL_MODEL_A;
  if(!manifest||!grid||!annual||!provenance||!model){
    document.body.dataset.error='MISSING_LOCAL_DATA';
    throw new Error('Thiếu bundle dữ liệu Annual 2025 cục bộ.');
  }

  const $=id=>document.getElementById(id);
  const fmt=new Intl.NumberFormat('vi-VN');
  const pct=(value,digits=0)=>value==null?'—':`${(100*Number(value)).toLocaleString('vi-VN',{minimumFractionDigits:digits,maximumFractionDigits:digits})}%`;
  const temp=value=>value==null?'Chưa có dữ liệu':`${Number(value).toLocaleString('vi-VN',{minimumFractionDigits:1,maximumFractionDigits:1})} °C`;
  const monthLabel=period=>`Tháng ${Number(period.slice(5))}/2025`;
  const gridIndex=new Map(grid.records.map(record=>[record[0],record]));
  const annualIndex=new Map(annual.records.map(record=>[record[0],record]));
  const monthMaps=new Map();
  const canvas=$('mapCanvas');
  const ctx=canvas.getContext('2d');
  const seriesCanvas=$('seriesCanvas');
  const seriesCtx=seriesCanvas.getContext('2d');
  const state={
    view:'overview',period:manifest.periods[0],layer:'lst',currentData:new Map(),selected:null,hovered:null,
    map:{zoom:1,panX:0,panY:0,pointerDown:false,moved:false,startX:0,startY:0,lastX:0,lastY:0},
  };

  function localStatus(record,annualRecord){
    if(!record||record[1]==null)return{label:'Chưa đủ dữ liệu tháng này',className:'missing',detail:'Tháng đang xem không có quan sát qa_5 hợp lệ; không thể xem là nhiệt độ thấp.'};
    if(record[3]===true)return{label:'Điểm nóng tương đối tháng',className:'hot',detail:'Khu vực nằm trong nhóm nóng tương đối của tập quan sát hợp lệ trong tháng này.'};
    if(annualRecord&&annualRecord[4]===true)return{label:'Điểm nóng thường xuyên năm 2025',className:'hot',detail:'Khu vực có đủ hỗ trợ và đạt tiêu chí điểm nóng thường xuyên trong năm 2025.'};
    if(annualRecord&&annualRecord[1]==='NOT_ESTIMABLE')return{label:'Chưa đủ dữ liệu đánh giá năm',className:'missing',detail:'Số tháng quan sát chưa đủ để kết luận trạng thái điểm nóng thường xuyên.'};
    return{label:'Không đạt tiêu chí điểm nóng',className:'neutral',detail:'Khu vực có dữ liệu nhưng không đạt tiêu chí điểm nóng đang xét.'};
  }

  function setChip(element,status){
    element.className=`state-chip ${status.className||''}`.trim();
    element.textContent=status.label;
  }

  function locationLabel(cell){
    const east=Math.round((cell[1]+cell[3])/2);
    const north=Math.round((cell[2]+cell[4])/2);
    return `Vị trí lưới E ${fmt.format(east)} · N ${fmt.format(north)} (UTM 48N)`;
  }

  function initSummary(){
    const persistent=annual.records.filter(record=>record[4]===true).length;
    const insufficient=annual.records.filter(record=>record[1]==='NOT_ESTIMABLE').length;
    $('summaryCells').textContent=fmt.format(grid.cell_count||grid.records.length);
    $('summaryHotspots').textContent=fmt.format(persistent);
    $('summaryInsufficient').textContent=fmt.format(insufficient);
    $('summaryCoverage').textContent=pct(provenance.annual_audit.coverage,2);
  }

  function activateView(viewId,{updateHash=true}={}){
    const target=$(viewId);
    if(!target)return;
    document.querySelectorAll('.view').forEach(view=>view.classList.toggle('hidden',view.id!==viewId));
    document.querySelectorAll('.nav-button').forEach(button=>{
      const active=button.dataset.view===viewId;
      button.classList.toggle('active',active);
      button.setAttribute('aria-selected',String(active));
    });
    state.view=viewId;
    if(updateHash)history.replaceState(null,'',`#${viewId}`);
    if(viewId==='map')requestAnimationFrame(drawMap);
    if(viewId==='analysis')renderAnalysis();
    if(viewId==='priority')renderPriority();
    target.querySelector('h2')?.focus?.({preventScroll:true});
    window.scrollTo({top:0,behavior:'smooth'});
  }

  document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>activateView(button.dataset.view)));
  document.querySelectorAll('[data-go]').forEach(button=>button.addEventListener('click',()=>activateView(button.dataset.go)));

  function loadScript(src){
    return new Promise((resolve,reject)=>{
      const existing=document.querySelector(`script[data-src="${src}"]`);
      if(existing){resolve();return;}
      const script=document.createElement('script');
      script.src=src;script.dataset.src=src;script.onload=resolve;
      script.onerror=()=>reject(new Error(`Không thể tải ${src}`));
      document.body.appendChild(script);
    });
  }

  async function getMonthMap(period){
    if(monthMaps.has(period))return monthMaps.get(period);
    if(!window.URBANCOOL_MONTHS||!window.URBANCOOL_MONTHS[period])await loadScript(`data/months/${period}.js`);
    const map=new Map(window.URBANCOOL_MONTHS[period].records.map(record=>[record[0],record]));
    monthMaps.set(period,map);
    return map;
  }

  async function loadMonth(period){
    const status=$('monthStatus');
    status.textContent=`Đang tải ${monthLabel(period).toLowerCase()}…`;
    state.currentData=await getMonthMap(period);
    state.period=period;
    const valid=[...state.currentData.values()].filter(record=>record[1]!=null).length;
    status.textContent=`${monthLabel(period)} · ${fmt.format(valid)} ô có quan sát`;
    $('priorityPeriodLabel').textContent=monthLabel(period).toLowerCase();
    renderSelection();
    if(state.view==='priority')renderPriority();
  }

  const monthSelect=$('monthSelect');
  manifest.periods.forEach(period=>{
    const option=document.createElement('option');option.value=period;option.textContent=monthLabel(period);monthSelect.appendChild(option);
  });
  monthSelect.value=state.period;
  monthSelect.addEventListener('change',async()=>{
    await loadMonth(monthSelect.value);drawMap();if(state.view==='analysis')renderAnalysis();
  });
  $('layerSelect').addEventListener('change',event=>{state.layer=event.target.value;drawMap();});

  function quantile(sorted,q){
    if(!sorted.length)return null;
    const position=(sorted.length-1)*q,base=Math.floor(position),rest=position-base;
    return sorted[base+1]!==undefined?sorted[base]+rest*(sorted[base+1]-sorted[base]):sorted[base];
  }

  function lstDomain(){
    const values=[...state.currentData.values()].map(record=>record[1]).filter(value=>value!=null).sort((a,b)=>a-b);
    if(!values.length)return[20,50];
    const low=quantile(values,.05),high=quantile(values,.95);
    return[low,high>low?high:low+1];
  }

  const heatStops=['#2c7bb6','#84c6d6','#fff2a8','#f79553','#bd2d24'];
  function hexRgb(hex){return[parseInt(hex.slice(1,3),16),parseInt(hex.slice(3,5),16),parseInt(hex.slice(5,7),16)];}
  function mixColor(stops,t){
    const clamped=Math.max(0,Math.min(1,t));
    const scaled=clamped*(stops.length-1),index=Math.min(stops.length-2,Math.floor(scaled)),fraction=scaled-index;
    const a=hexRgb(stops[index]),b=hexRgb(stops[index+1]);
    return`rgb(${a.map((value,i)=>Math.round(value+(b[i]-value)*fraction)).join(',')})`;
  }
  function lstColor(value,domain){return value==null?'#90999c':mixColor(heatStops,(value-domain[0])/(domain[1]-domain[0]));}
  function coverageColor(value){return value==null?'#90999c':mixColor(['#efe9dd','#d7b66f','#75b8ad','#086b66'],value);}

  function baseProject(x,y){
    const [xmin,ymin,xmax,ymax]=grid.bbox,padding=28,w=canvas.width,h=canvas.height;
    const scale=Math.min((w-2*padding)/(xmax-xmin),(h-2*padding)/(ymax-ymin));
    const ox=(w-(xmax-xmin)*scale)/2,oy=(h-(ymax-ymin)*scale)/2;
    return{x:ox+(x-xmin)*scale,y:h-(oy+(y-ymin)*scale),baseScale:scale,ox,oy};
  }
  function project(x,y){
    const base=baseProject(x,y),cx=canvas.width/2,cy=canvas.height/2;
    return{x:(base.x-cx)*state.map.zoom+cx+state.map.panX,y:(base.y-cy)*state.map.zoom+cy+state.map.panY,scale:base.baseScale*state.map.zoom};
  }
  function unproject(px,py){
    const cx=canvas.width/2,cy=canvas.height/2;
    const bx=(px-cx-state.map.panX)/state.map.zoom+cx,by=(py-cy-state.map.panY)/state.map.zoom+cy;
    const [xmin,ymin,xmax,ymax]=grid.bbox,base=baseProject(xmin,ymin);
    return{x:xmin+(bx-base.ox)/base.baseScale,y:ymin+(canvas.height-by-base.oy)/base.baseScale};
  }

  function cellColor(cell,domain){
    const monthly=state.currentData.get(cell[0]),year=annualIndex.get(cell[0]);
    if(state.layer==='lst')return lstColor(monthly?monthly[1]:null,domain);
    if(state.layer==='coverage')return coverageColor(monthly?monthly[2]:null);
    if(state.layer==='monthly-hotspot')return !monthly||monthly[1]==null?'#90999c':monthly[3]===true?'#d95431':'#367984';
    return !year||year[1]==='NOT_ESTIMABLE'?'#90999c':year[4]===true?'#d95431':'#367984';
  }

  function drawBoundary(){
    const geometry=window.URBANCOOL_BOUNDARY.geometry;
    const polygons=geometry.type==='MultiPolygon'?geometry.coordinates:[geometry.coordinates];
    ctx.strokeStyle='#f6d979';ctx.lineWidth=Math.max(1.2,2/state.map.zoom);
    polygons.forEach(polygon=>polygon.forEach(ring=>{
      ctx.beginPath();ring.forEach((point,index)=>{const screen=project(point[0],point[1]);index?ctx.lineTo(screen.x,screen.y):ctx.moveTo(screen.x,screen.y);});ctx.stroke();
    }));
  }

  function drawCellOutline(id,color,width){
    const cell=gridIndex.get(id);if(!cell)return;
    const topLeft=project(cell[1],cell[4]);const size=(cell[3]-cell[1])*topLeft.scale;
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.strokeRect(topLeft.x,topLeft.y,size,size);
  }

  function drawMap(){
    if(!state.currentData.size)return;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle='#0a2d31';ctx.fillRect(0,0,canvas.width,canvas.height);
    const domain=lstDomain();
    for(const cell of grid.records){
      const point=project(cell[1],cell[4]);const cellWidth=Math.max(.75,(cell[3]-cell[1])*point.scale);const cellHeight=Math.max(.75,(cell[4]-cell[2])*point.scale);
      if(point.x+cellWidth<0||point.x>canvas.width||point.y+cellHeight<0||point.y>canvas.height)continue;
      ctx.fillStyle=cellColor(cell,domain);ctx.fillRect(point.x,point.y,cellWidth+.15,cellHeight+.15);
    }
    drawBoundary();
    if(state.hovered&&state.hovered!==state.selected)drawCellOutline(state.hovered,'rgba(255,255,255,.75)',1.3);
    if(state.selected)drawCellOutline(state.selected,'#ffffff',3);
    renderLegend(domain);
  }

  function renderLegend(domain){
    const legend=$('legend');
    if(state.layer==='lst'){
      legend.innerHTML=`<div class="legend-title"><b>Nhiệt độ bề mặt</b><span>°C · ${monthLabel(state.period)}</span></div><div class="gradient-bar" style="background:linear-gradient(90deg,${heatStops.join(',')})"></div><div class="legend-scale"><span>${domain[0].toFixed(1)}°C</span><span>${domain[1].toFixed(1)}°C</span></div><div class="legend-categories"><span><i style="background:#90999c"></i>Chưa có dữ liệu</span></div>`;
    }else if(state.layer==='coverage'){
      legend.innerHTML='<div class="legend-title"><b>Diện tích có quan sát hợp lệ</b><span>Tỷ lệ</span></div><div class="gradient-bar" style="background:linear-gradient(90deg,#efe9dd,#d7b66f,#75b8ad,#086b66)"></div><div class="legend-scale"><span>0%</span><span>100%</span></div><div class="legend-categories"><span><i style="background:#90999c"></i>Chưa có dữ liệu</span></div>';
    }else{
      const annualLayer=state.layer==='annual-hotspot';
      legend.innerHTML=`<div class="legend-title"><b>${annualLayer?'Điểm nóng thường xuyên 2025':'Điểm nóng tương đối theo tháng'}</b><span>${annualLayer?'Một năm, không phải đa năm':monthLabel(state.period)}</span></div><div class="legend-categories"><span><i style="background:#d95431"></i>Điểm nóng</span><span><i style="background:#367984"></i>Không đạt tiêu chí</span><span><i style="background:#90999c"></i>Chưa đủ dữ liệu</span></div>`;
    }
  }

  function canvasPoint(event){
    const rect=canvas.getBoundingClientRect();return{x:(event.clientX-rect.left)*canvas.width/rect.width,y:(event.clientY-rect.top)*canvas.height/rect.height,cssX:event.clientX-rect.left,cssY:event.clientY-rect.top};
  }
  function cellAt(point){
    const world=unproject(point.x,point.y);const id=`${Math.floor(world.x/500)}_${Math.floor(world.y/500)}`;return gridIndex.has(id)?id:null;
  }
  function showTooltip(id,point){
    const tooltip=$('mapTooltip');if(!id){tooltip.classList.add('hidden');return;}
    const monthly=state.currentData.get(id),year=annualIndex.get(id),status=localStatus(monthly,year);
    tooltip.innerHTML=`<b>${status.label}</b><span>${monthly&&monthly[1]!=null?temp(monthly[1]):'Nhiệt độ: chưa có dữ liệu'}</span><span>${monthly&&monthly[2]!=null?`Diện tích quan sát: ${pct(monthly[2],0)}`:'Diện tích quan sát: chưa có dữ liệu'}</span>`;
    tooltip.style.left=`${Math.min(point.cssX+14,canvas.clientWidth-220)}px`;tooltip.style.top=`${Math.max(8,point.cssY-15)}px`;tooltip.classList.remove('hidden');
  }

  canvas.addEventListener('pointerdown',event=>{
    const point=canvasPoint(event);state.map.pointerDown=true;state.map.moved=false;state.map.startX=state.map.lastX=point.x;state.map.startY=state.map.lastY=point.y;canvas.setPointerCapture(event.pointerId);canvas.style.cursor='grabbing';
  });
  canvas.addEventListener('pointermove',event=>{
    const point=canvasPoint(event);
    if(state.map.pointerDown){
      const dx=point.x-state.map.lastX,dy=point.y-state.map.lastY;state.map.lastX=point.x;state.map.lastY=point.y;
      if(Math.hypot(point.x-state.map.startX,point.y-state.map.startY)>4)state.map.moved=true;
      if(state.map.moved){state.map.panX+=dx;state.map.panY+=dy;$('mapTooltip').classList.add('hidden');drawMap();}
      return;
    }
    const id=cellAt(point);if(id!==state.hovered){state.hovered=id;drawMap();}showTooltip(id,point);
  });
  canvas.addEventListener('pointerup',event=>{
    const point=canvasPoint(event);const shouldSelect=!state.map.moved;state.map.pointerDown=false;canvas.style.cursor='crosshair';
    if(shouldSelect){const id=cellAt(point);if(id)selectCell(id);}
  });
  canvas.addEventListener('pointerleave',()=>{state.map.pointerDown=false;state.hovered=null;$('mapTooltip').classList.add('hidden');canvas.style.cursor='crosshair';drawMap();});
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();const point=canvasPoint(event),world=unproject(point.x,point.y);const oldZoom=state.map.zoom;const next=Math.max(1,Math.min(8,oldZoom*(event.deltaY<0?1.22:.82)));if(next===oldZoom)return;state.map.zoom=next;const after=project(world.x,world.y);state.map.panX+=point.x-after.x;state.map.panY+=point.y-after.y;drawMap();
  },{passive:false});
  function zoomMap(factor){const center={x:canvas.width/2,y:canvas.height/2},world=unproject(center.x,center.y);state.map.zoom=Math.max(1,Math.min(8,state.map.zoom*factor));const after=project(world.x,world.y);state.map.panX+=center.x-after.x;state.map.panY+=center.y-after.y;drawMap();}
  $('zoomIn').addEventListener('click',()=>zoomMap(1.35));$('zoomOut').addEventListener('click',()=>zoomMap(.74));
  $('resetMap').addEventListener('click',()=>{state.map.zoom=1;state.map.panX=0;state.map.panY=0;drawMap();});

  function selectCell(id,{openAnalysis=false}={}){
    if(!gridIndex.has(id))return;state.selected=id;renderSelection();drawMap();if(openAnalysis)activateView('analysis');
  }
  function renderSelection(){
    if(!state.selected){$('selectionEmpty').classList.remove('hidden');$('selectionContent').classList.add('hidden');return;}
    $('selectionEmpty').classList.add('hidden');$('selectionContent').classList.remove('hidden');
    const id=state.selected,cell=gridIndex.get(id),monthly=state.currentData.get(id),year=annualIndex.get(id),status=localStatus(monthly,year);
    setChip($('selectionStatus'),status);$('selectionLocation').textContent=locationLabel(cell);$('selectionTemp').textContent=monthly?temp(monthly[1]):'—';$('selectionSupport').textContent=monthly&&monthly[2]!=null?pct(monthly[2],0):'Chưa có';$('selectionFrequency').textContent=year&&year[2]!=null?pct(year[2],0):'Chưa đủ';$('selectionMonths').textContent=year?`${year[3]}/12`:'—';$('selectionExplanation').textContent=status.detail;
  }
  $('openAnalysis').addEventListener('click',()=>activateView('analysis'));

  async function allSeries(id){
    const records=[];for(const period of manifest.periods){const map=await getMonthMap(period);records.push({period,record:map.get(id)||null});}return records;
  }
  function translatedReason(record){if(!record)return'Không xác định';const value=provenance.missing_reason_codes[String(record[5])]||'UNKNOWN';const labels={ACCEPTED_QA5:'Có quan sát qa_5 hợp lệ',SOURCE_PRESENT_NO_QA5_VALID_PIXEL:'Có ảnh nguồn nhưng không có pixel qa_5 hợp lệ',NO_L2SP_SOURCE_FOOTPRINT:'Không có footprint L2SP phù hợp',UNKNOWN:'Chưa xác định'};return labels[value]||value;}
  function translatedQuality(record){if(!record)return'Không xác định';const value=provenance.quality_codes[String(record[6])]||'UNKNOWN';const labels={NO_EXTREME_FLAG:'Không có cờ cực trị',MISSING:'Thiếu quan sát',ABOVE_60C_PRESERVED:'Trên 60°C — được giữ nguyên',ABOVE_60C_LOW_SUPPORT_PRESERVED:'Trên 60°C, support thấp — được giữ nguyên',OUTSIDE_PLAUSIBLE_RANGE_PRESERVED:'Ngoài khoảng thông thường — được giữ nguyên'};return labels[value]||value;}
  function completenessLabel(eligible){return eligible===12?'Rất đầy đủ':eligible>=10?'Đầy đủ':eligible>=8?'Đủ đánh giá':'Chưa đủ đánh giá';}

  async function renderAnalysis(){
    if(!state.selected){$('analysisEmpty').classList.remove('hidden');$('analysisContent').classList.add('hidden');return;}
    $('analysisEmpty').classList.add('hidden');$('analysisContent').classList.remove('hidden');
    const id=state.selected,cell=gridIndex.get(id),monthly=state.currentData.get(id),year=annualIndex.get(id),status=localStatus(monthly,year);
    setChip($('analysisStatus'),status);$('analysisLocation').textContent=locationLabel(cell);$('analysisCurrentTemp').textContent=monthly?temp(monthly[1]):'—';$('analysisCurrentMonth').textContent=monthLabel(state.period);$('analysisFrequency').textContent=year&&year[2]!=null?pct(year[2],0):'Chưa đủ dữ liệu';$('analysisEligible').textContent=year?`${year[3]}/12`:'—';$('analysisCompleteness').textContent=year?completenessLabel(year[3]):'—';
    $('qualityDetails').innerHTML=`<dt>Diện tích quan sát tháng</dt><dd>${monthly&&monthly[2]!=null?pct(monthly[2],1):'Chưa có dữ liệu'}</dd><dt>Lý do / trạng thái</dt><dd>${translatedReason(monthly)}</dd><dt>Cờ chất lượng</dt><dd>${translatedQuality(monthly)}</dd><dt>Độ thiếu hụt theo năm</dt><dd>${year&&year[5]!=null?pct(year[5],0):'Chưa đủ dữ liệu'}</dd>`;
    $('environmentDetails').innerHTML=`<dt>Vị trí trong ranh giới</dt><dd>${pct(cell[5],1)} diện tích ô</dd><dt>Ô giao ranh giới</dt><dd>${cell[7]?'Có':'Không'}</dd><dt>Phân vùng hành chính</dt><dd>Chưa dùng — dữ liệu legacy chưa xác minh đầy đủ</dd><dt>Lớp phủ môi trường</dt><dd>Chưa hiển thị — adapter chưa có độ phủ đủ</dd>`;
    $('technicalDetails').innerHTML=`<dt>Cell ID</dt><dd>${id}</dd><dt>CRS</dt><dd>EPSG:32648</dd><dt>Extent</dt><dd>${cell.slice(1,5).map(value=>Number(value).toFixed(1)).join(', ')}</dd><dt>former_region (legacy)</dt><dd>${cell[6]}</dd><dt>Mã trạng thái tháng</dt><dd>${monthly?provenance.status_codes[String(monthly[4])]:'UNKNOWN'}</dd>`;
    const series=await allSeries(id);drawSeries(series);renderMonthlyTable(series);
  }

  function drawSeries(series){
    const width=seriesCanvas.width,height=seriesCanvas.height,left=58,right=24,top=28,bottom=52;
    seriesCtx.clearRect(0,0,width,height);seriesCtx.fillStyle='#fff';seriesCtx.fillRect(0,0,width,height);
    const valid=series.map(item=>item.record&&item.record[1]).filter(value=>value!=null);
    const min=valid.length?Math.floor(Math.min(...valid)-2):20,max=valid.length?Math.ceil(Math.max(...valid)+2):50,range=Math.max(1,max-min);
    const x=index=>left+index*(width-left-right)/11,y=value=>height-bottom-(value-min)/range*(height-top-bottom);
    seriesCtx.font='12px Segoe UI';seriesCtx.textAlign='right';seriesCtx.textBaseline='middle';
    for(let i=0;i<=4;i++){const value=min+range*i/4,py=y(value);seriesCtx.strokeStyle='#dce5e0';seriesCtx.lineWidth=1;seriesCtx.beginPath();seriesCtx.moveTo(left,py);seriesCtx.lineTo(width-right,py);seriesCtx.stroke();seriesCtx.fillStyle='#647575';seriesCtx.fillText(`${value.toFixed(0)}°C`,left-8,py);}
    series.forEach((item,index)=>{if(item.record&&item.record[1]!=null)return;const cx=x(index);seriesCtx.fillStyle='#eef1ef';seriesCtx.fillRect(cx-17,top,34,height-top-bottom);seriesCtx.strokeStyle='#c3cbc7';seriesCtx.beginPath();seriesCtx.moveTo(cx-14,top+8);seriesCtx.lineTo(cx+14,top+36);seriesCtx.moveTo(cx-14,top+34);seriesCtx.lineTo(cx+14,top+62);seriesCtx.stroke();});
    let open=false;series.forEach((item,index)=>{const value=item.record&&item.record[1];if(value==null){open=false;return;}const px=x(index),py=y(value);seriesCtx.strokeStyle='#087d76';seriesCtx.lineWidth=2.5;if(!open){seriesCtx.beginPath();seriesCtx.moveTo(px,py);open=true;}else{seriesCtx.lineTo(px,py);}seriesCtx.stroke();});
    series.forEach((item,index)=>{const record=item.record,value=record&&record[1],px=x(index);seriesCtx.fillStyle='#647575';seriesCtx.textAlign='center';seriesCtx.textBaseline='top';seriesCtx.fillText(String(index+1),px,height-bottom+12);if(value==null)return;seriesCtx.beginPath();seriesCtx.arc(px,y(value),record[3]===true?5:4,0,Math.PI*2);seriesCtx.fillStyle=record[3]===true?'#d95431':'#087d76';seriesCtx.fill();seriesCtx.strokeStyle='#fff';seriesCtx.lineWidth=1.5;seriesCtx.stroke();});
    const observed=valid.length,hotMonths=series.filter(item=>item.record&&item.record[3]===true).length,mean=observed?valid.reduce((sum,value)=>sum+value,0)/observed:null;
    $('seriesSummary').innerHTML=`<span><b>${observed}/12</b> tháng có quan sát</span><span><b>${hotMonths}</b> tháng là điểm nóng tương đối</span><span><b>${mean==null?'—':temp(mean)}</b> trung bình trên tháng có quan sát</span>`;
  }
  function renderMonthlyTable(series){
    $('monthlyTableBody').innerHTML=series.map(item=>{const record=item.record;let label='Chưa đủ dữ liệu',klass='missing';if(record&&record[1]!=null){label=record[3]===true?'Điểm nóng tương đối':'Không đạt tiêu chí điểm nóng';klass=record[3]===true?'hot':'';}return`<tr><td>${monthLabel(item.period)}</td><td>${record?temp(record[1]):'Chưa có dữ liệu'}</td><td>${record&&record[2]!=null?pct(record[2],1):'—'}</td><td><span class="table-status ${klass}"><i></i>${label}</span></td></tr>`;}).join('');
  }

  const priorityControls=['frequencyFilter','eligibleFilter','uncertaintyFilter','prioritySort'];
  priorityControls.forEach(id=>$(id).addEventListener('change',renderPriority));
  $('temperatureFilter').addEventListener('input',()=>{$('temperatureOutput').value=`${Number($('temperatureFilter').value).toLocaleString('vi-VN')}°C`;renderPriority();});
  function renderPriority(){
    if(!state.currentData.size)return;
    const minFrequency=Number($('frequencyFilter').value),minEligible=Number($('eligibleFilter').value),maxUncertainty=Number($('uncertaintyFilter').value),minTemperature=Number($('temperatureFilter').value),sort=$('prioritySort').value;
    let records=annual.records.filter(record=>record[4]===true&&record[2]>=minFrequency&&record[3]>=minEligible&&record[5]<=maxUncertainty).map(record=>({annual:record,monthly:state.currentData.get(record[0])})).filter(item=>item.monthly&&item.monthly[1]!=null&&item.monthly[1]>=minTemperature);
    records.sort((a,b)=>sort==='temperature'?b.monthly[1]-a.monthly[1]:sort==='support'?a.annual[5]-b.annual[5]||b.annual[3]-a.annual[3]:b.annual[2]-a.annual[2]||b.annual[3]-a.annual[3]);
    $('priorityCount').textContent=`${fmt.format(records.length)} khu vực · ${monthLabel(state.period)}`;
    const visible=records.slice(0,100);$('priorityList').innerHTML=visible.length?visible.map((item,index)=>`<button class="priority-item" data-cell="${item.annual[0]}"><span class="priority-item-head"><strong>Khu vực phù hợp ${String(index+1).padStart(2,'0')}</strong><span>${pct(item.annual[2],0)}</span></span><span class="priority-item-metrics"><b>${temp(item.monthly[1])}</b><span>${item.annual[3]}/12 tháng đủ điều kiện</span><span>Thiếu hụt ${pct(item.annual[5],0)}</span></span><span class="priority-item-reason">Được đưa vào danh sách vì đạt tần suất điểm nóng, ngưỡng nhiệt tháng và điều kiện hỗ trợ bạn đã chọn.</span></button>`).join(''):'<div class="priority-empty"><h3>Không có khu vực phù hợp</h3><p>Hãy nới một trong các ngưỡng bằng chứng; hệ thống không tự hạ tiêu chí.</p></div>';
    $('priorityList').querySelectorAll('[data-cell]').forEach(button=>button.addEventListener('click',()=>selectCell(button.dataset.cell,{openAnalysis:true})));
  }

  function initModel(){
    const metrics=model.adaptive_evaluation_metrics;
    $('modelMetrics').innerHTML=`<article><span>Số mẫu đánh giá có dự đoán</span><b>${fmt.format(metrics.n)}</b></article><article><span>Sai số tuyệt đối trung bình</span><b>${metrics.mae.toLocaleString('vi-VN',{maximumFractionDigits:2})} °C</b></article><article><span>RMSE</span><b>${metrics.rmse.toLocaleString('vi-VN',{maximumFractionDigits:2})} °C</b></article><article><span>Coverage đánh giá</span><b>${pct(model.adaptive_evaluation_coverage,1)}</b></article>`;
  }
  function initMethods(){
    $('sourceObserved').textContent=provenance.sources.observed_lst.path;$('sourceHotspot').textContent=provenance.sources.annual_hotspot.path;$('sourceGrid').textContent=provenance.sources.grid.path;$('bundleGenerated').textContent=new Date(manifest.generated_at_utc).toLocaleString('vi-VN');$('provenance').textContent=JSON.stringify({generated_at_utc:provenance.generated_at_utc,sources:provenance.sources,annual_audit_status:provenance.annual_audit.status,missing_is_low_temperature:provenance.missing_is_low_temperature,missing_is_non_hotspot:provenance.missing_is_non_hotspot,model_predictions_displayed_as_observed:provenance.model_predictions_displayed_as_observed,blind_2026_accessed:provenance.blind_2026_accessed},null,2);
  }

  window.URBANCOOL_APP={state,activateView,selectCell,getMonthMap};
  initSummary();initModel();initMethods();
  const initialView=location.hash.slice(1);if(['overview','map','analysis','priority','models','methods'].includes(initialView))activateView(initialView,{updateHash:false});
  const initialCell=new URLSearchParams(location.search).get('cell');
  loadMonth(state.period).then(()=>{drawMap();renderPriority();if(initialCell&&gridIndex.has(initialCell))selectCell(initialCell,{openAnalysis:initialView==='analysis'});document.body.dataset.ready='true';}).catch(error=>{$('monthStatus').textContent=error.message;document.body.dataset.error=error.message;});
})();
