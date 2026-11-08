(async () => {
  const host=document.createElement('div');
  host.innerHTML=`<style>
  .navlive{font:14px/1.5 system-ui,sans-serif;color:#182739;max-width:1100px;margin:auto}
  .navlive button,.navlive select{font:inherit;padding:8px 12px;border:1px solid #bbcad8;border-radius:7px;background:white;margin:3px;cursor:pointer}
  .navlive button:disabled{opacity:.45;cursor:default}.navlive .start{background:#155f98;color:white}
  .navlive .panes{display:grid;grid-template-columns:1fr 1fr;gap:12px}.navlive video,.navlive img{display:block;width:100%;height:320px;object-fit:contain;background:#111;border-radius:8px}
  .navlive .stats,.navlive .status{background:#edf3f8;border-radius:7px;padding:10px;margin:10px 0}
  .navlive .warning{background:#fff1d2;padding:10px;border-radius:7px;margin:8px 0}
  .navlive .alert{color:#a31620;font-weight:700}.navlive ol{max-height:150px;overflow:auto;padding-left:25px}
  .navlive pre{white-space:pre-wrap;font-size:12px;background:#f4f6f8;padding:10px;max-height:200px;overflow:auto}
  @media(max-width:650px){.navlive .panes{grid-template-columns:1fr}}
  </style><div class="navlive">
  <h3>노트북 카메라 · 개선 규칙 Trigger 확인</h3>
  <p class="mode">모델 구성은 카메라 시작 후 표시됩니다.</p>
  <div><button class="start">카메라 시작</button><button class="stop" disabled>중지</button>
  <select class="camera"><option value="">기본 카메라</option></select>
  <label>전송 화질 <select class="resolution"><option value="1280">보통 · 1280</option><option value="1920">높음 · 1920</option></select></label>
  <label><input class="sound" type="checkbox" checked> 경고음</label>
  <label><input class="speech" type="checkbox"> 한국어 음성</label>
  <button class="soundtest">소리 시험 (Trigger 아님)</button></div>
  <div class="status">카메라 시작을 누르고 카메라 사용을 허용하세요.</div>
  <div class="panes"><div><b>실시간 카메라</b><video muted playsinline autoplay></video></div>
  <div><b>분석한 프레임 — 지연된 결과</b><img alt="카메라 분석 결과"></div></div>
  <div class="stats">분석 결과를 기다리고 있습니다.</div>
  <div class="warning">노란 박스: 검출 후보 · 녹색: 추정 통로 · 빨간 박스: 이번 프레임의 실제 경고<br>
  카메라 시작 시 프레임이 Colab으로 전송됩니다. 분석은 한 번에 한 장씩 요청하며 원본 사진은 저장하지 않습니다.</div>
  <div class="alert">발생한 경고</div><ol class="events"></ol>
  <details><summary>경고하지 않은 이유 / 신호등 상태</summary><pre class="details">아직 분석 기록이 없습니다.</pre></details>
  <p>같은 추적 물체의 반복 경고를 억제합니다. 재검출 시 중복이 생길 수 있습니다. 반복 시험은 중지 후 다시 시작하세요. 다른 셀을 실행하기 전에는 중지를 누르세요.</p>
  </div>`;
  document.body.appendChild(host);
  const q=s=>host.querySelector(s),video=q('video'),resultImage=q('img');
  const capture=document.createElement('canvas'),ctx=capture.getContext('2d');
  let stream=null,running=false,generation=0,audioContext=null,session='',received=[];
  const reasonNames={outside_walking_path:'보행 통로 밖',too_far:'근접 조건 미충족',low_confidence:'신뢰도 부족',
    insufficient_history:'관측 이력 부족',already_warned:'이미 경고한 물체',already_warned_reassociated:'이미 경고한 물체 재연결',
    no_approach_evidence:'접근 근거 부족',road_traffic:'차도 통행 차량 억제',warned:'경고 발생',
    no_light_detection:'신호등 미검출',awaiting_stable_color:'색상 안정 확인 중',unknown_color:'색상 불명',
    initial_color:'첫 색상 확인 (전환 아님)',unchanged_color:'색상 변화 없음',missing_current_color:'현재 색 정보 없음',
    sparse_color_observations:'색 관측 간격이 너무 김',unconfirmed_person_on_ground:'바닥·그림자 후보 억제',
    wearer_body_fragment:'촬영자 몸 일부로 판단해 억제',wearer_equipment:'촬영자 장비로 판단해 억제',
    peripheral_person_fragment:'화면 가장자리의 작은 사람 조각',stationary_lateral_traffic:'정지 중 옆으로 통과하는 차량',bottom_clipped_two_wheel_unconfirmed:'하단에 크게 잘린 이륜차 후보 — 온전한 관측 없음',unsupported_light_shape:'신호등 형태 조건 미충족'};
  const fit=()=>{try{google.colab.output.setIframeHeight(document.documentElement.scrollHeight,true);}catch{}};
  const sleep=ms=>new Promise(r=>setTimeout(r,ms));
  function parseReply(reply){
    const value=reply?.data?.['application/json'];
    if(value===undefined)throw new Error('Colab 분석 응답이 없습니다. 4번·5번 셀이 정상 실행됐는지 확인하세요.');
    return typeof value==='string'?JSON.parse(value):value;
  }
  async function rpc(name,payload){
    let timer;
    try{return parseReply(await Promise.race([
      google.colab.kernel.invokeFunction(name,[payload],{}),
      new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error('60초 동안 응답이 없습니다. Colab 실행 상태를 확인하세요. 자동 재요청은 중지했습니다.')),60000);})
    ]));}finally{clearTimeout(timer);}
  }
  async function unlockSound(){
    const AudioCtor=window.AudioContext||window.webkitAudioContext;
    if(!AudioCtor)return;
    if(!audioContext)audioContext=new AudioCtor();
    await audioContext.resume();
  }
  function beep(delay=0){
    if(!audioContext||audioContext.state!=='running')return;
    const o=audioContext.createOscillator(),g=audioContext.createGain(),t=audioContext.currentTime+delay;
    o.frequency.value=880;g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(.12,t+.02);g.gain.linearRampToValueAtTime(0,t+.20);
    o.connect(g);g.connect(audioContext.destination);o.start(t);o.stop(t+.22);
  }
  function stop(message='중지했습니다. 마지막 분석 화면은 그대로 표시됩니다.'){
    running=false;generation++;
    if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
    q('.start').disabled=false;q('.stop').disabled=true;q('.camera').disabled=false;
    q('.status').textContent=message;
    if(window.speechSynthesis)window.speechSynthesis.cancel();
    if(audioContext){audioContext.close().catch(()=>{});audioContext=null;}
  }
  async function refreshCameras(){
    const devices=await navigator.mediaDevices.enumerateDevices();const current=stream?.getVideoTracks()[0]?.getSettings().deviceId;
    q('.camera').replaceChildren();
    for(const d of devices.filter(x=>x.kind==='videoinput')){
      const o=document.createElement('option');o.value=d.deviceId;o.textContent=d.label||'카메라';o.selected=d.deviceId===current;q('.camera').append(o);
    }
  }
  function showEvents(events){
    events.forEach((e,i)=>{
      const li=document.createElement('li');li.textContent=`${e.time_s.toFixed(1)}초 · ${e.message||e.event}`;
      q('.events').prepend(li);if(q('.sound').checked)beep(i*.25);
    });
    while(q('.events').children.length>30)q('.events').lastChild.remove();
    if(events.length&&q('.speech').checked&&window.speechSynthesis){
      window.speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(events.map(e=>e.message||e.event).join('. '));u.lang='ko-KR';window.speechSynthesis.speak(u);
    }
  }
  async function loop(token,origin){
    let sequence=0,previousClientResult=null;
    while(running&&token===generation){
      const begin=performance.now();
      const scale=Math.min(1,Number(q('.resolution').value)/Math.max(video.videoWidth,video.videoHeight));
      capture.width=Math.round(video.videoWidth*scale);capture.height=Math.round(video.videoHeight*scale);
      ctx.drawImage(video,0,0,capture.width,capture.height);
      try{
        const r=await rpc('navigation.live_frame',{session,sequence:++sequence,capture_s:(begin-origin)/1000,jpeg:capture.toDataURL('image/jpeg',.80),previous_client_result:previousClientResult});
        if(!running||token!==generation)return;
        if(!r.ok)throw new Error(r.error||'분석에 실패했습니다.');
        resultImage.src=r.image;try{await resultImage.decode();}catch{}
        if(!running||token!==generation)return;
        const now=performance.now(),delay=now-begin;received.push(now);if(received.length>20)received.shift();
        previousClientResult={sequence:r.sequence,response_ms:delay};
        const hz=received.length>1?(received.length-1)*1000/(received.at(-1)-received[0]):0;
        q('.stats').textContent=`서버 분석 ${r.infer_ms.toFixed(0)} ms | 전송·화면 표시 포함 ${delay.toFixed(0)} ms | 분석 ${hz.toFixed(1)} FPS | 검출 후보 ${r.detections}개 | 경고 ${r.event_count}회`;
        q('.status').textContent=delay>1000?'분석 응답이 1초를 넘었습니다. 실시간 카메라와 분석 화면의 시간 차이에 유의하세요.':'카메라 분석 중입니다. 빨간 박스가 뜨면 실제 Trigger가 발생한 것입니다.';
        const reasons=Object.entries(r.reasons).map(([k,n])=>`${reasonNames[k]||k}: ${n}`).join('\n');
        const lights=r.light_decisions.map(d=>`${reasonNames[d.reason]||d.reason}${d.color?' · '+d.color:''}`).join('\n');
        const history=(r.history||[]).map(d=>`${d.class} #${d.track_id}: ${d.observations??'?'}회 / ${(d.history_span_s||0).toFixed(2)}초 · ${reasonNames[d.reason]||d.reason}`).join('\n');
        const stageNames={custom_crop_color:'우리 PT 부분 확대·색상',tracking_rules:'추적·규칙',custom_yolo:'우리 PT',public_yolo:'공개 YOLO',motion:'움직임 처리',mask2former:'Mask2Former',grounding_objects:'DINO 장애물',grounding_scooters:'DINO 킥보드',fusion_tracking_rules:'통합·추적·규칙'};
        const timings=Object.entries(r.stage_ms||{}).map(([k,v])=>`${stageNames[k]||k}: ${v.toFixed(0)} ms`).join('\n');
        const path=r.camera_mode==='fixed'?'고정 카메라 시험: 화면 정면을 사용 (보행방향 추정 없음)':(r.path_valid?'보행방향 추정 유효':'보행방향 불안정 — 화면 정면 임시 기준');
        q('.details').textContent=`${path}\n프레임 간격: ${r.capture_gap_s==null?'첫 프레임':r.capture_gap_s.toFixed(2)+'초'}\n\n객체 판단\n${reasons||'객체 후보 없음'}\n\n관측 이력\n${history}\n\n신호등\n${lights}\n\n단계별 서버 처리 시간 (CPU·GPU 포함)\n${timings}`;
        showEvents(r.events);fit();
      }catch(error){if(token===generation)stop('오류: '+error.message);return;}
      await sleep(Math.max(0,200-(performance.now()-begin)));
    }
  }
  q('.start').onclick=async()=>{
    if(running)return;running=true;const token=++generation;
    q('.start').disabled=true;q('.stop').disabled=false;q('.camera').disabled=true;
    q('.status').textContent='카메라를 여는 중입니다. 브라우저의 카메라 권한을 허용하세요.';
    try{
      await unlockSound();
      if(!navigator.mediaDevices?.getUserMedia)throw new Error('이 브라우저에서 카메라를 사용할 수 없습니다. Colab을 Chrome 또는 Edge에서 열어 주세요.');
      const selected=q('.camera').value;
      const opened=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:1920},height:{ideal:1080},...(selected?{deviceId:{exact:selected}}:{facingMode:'user'})}});
      if(!running||token!==generation){opened.getTracks().forEach(t=>t.stop());return;}
      stream=opened;video.srcObject=stream;await video.play();
      if(!video.videoWidth)await new Promise(r=>video.addEventListener('loadedmetadata',r,{once:true}));
      if(!running||token!==generation)return;
      await refreshCameras();
      session='cam_'+Date.now()+'_'+Math.random().toString(36).slice(2);
      const r=await rpc('navigation.reset',{session});
      if(!running||token!==generation)return;
      if(!r.ok)throw new Error(r.error);
      q('.mode').textContent=`${r.runtime_version||''} · ${r.camera_mode==='fixed'?'고정 카메라 시험':'보행 카메라'} · 우리 팀 PT 1개 · 보조 모델 없음`;
      q('.events').replaceChildren();received=[];
      q('.status').textContent=`${r.device}에 연결했습니다. 첫 분석을 기다리는 중입니다.`;
      fit();await loop(token,performance.now());
    }catch(error){
      if(token!==generation)return;
      const hint=error.name==='NotAllowedError'?'카메라 권한이 거부됐습니다. 주소창의 사이트 설정에서 카메라를 허용하세요.':error.message;
      stop('오류: '+hint);
    }
  };
  q('.stop').onclick=()=>stop();
  q('.soundtest').onclick=async()=>{await unlockSound();beep();};
  window.addEventListener('beforeunload',()=>{if(stream)stream.getTracks().forEach(t=>t.stop());});
  fit();
})();
