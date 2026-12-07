import {FireView} from './fire-view.js';

const get=id=>document.getElementById(id);
const status=get('status');
const number=new Intl.NumberFormat('ko-KR');
const phases={placing:'바닥을 눌러 불을 놓으세요.',running:'진압 중이에요.',paused:'일시정지 상태예요.',finished:'진압이 끝났어요.'};
let view;
try{view=new FireView(get('scene'));}catch{status.textContent='이 브라우저에서 3D 화면을 열 수 없어요.';}
if(view){
 let state,busy=false,revision=0,error='';
 const render=next=>{
  state=next;
  view.update(next.scene);
  const placing=next.phase==='placing';
  get('scene').dataset.placing=placing;
  get('start').disabled=!(placing&&next.fires>0||next.phase==='paused');
  get('start').textContent=next.phase==='paused'?'이어서 진압':'진압 시작';
  get('pause').disabled=next.phase!=='running';
  get('undo').disabled=!(placing&&next.fires>0);
  get('fires').textContent=placing?`${next.fires}곳 배치`:`${next.fires}곳 남음`;
  get('obstacles').textContent=`${next.obstacles}개`;
  get('water').textContent=`${next.water.toFixed(2)} L`;
  get('checkpoint').textContent=placing||next.model_steps==null?'시작할 때 불러옴':`${number.format(next.model_steps)} 스텝`;
  const message=error||next.message||phases[next.phase];
  if(status.textContent!==message)status.textContent=message;
 };
 async function load(body){
  const response=await fetch('/api/fire-playground',body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'});
  const next=await response.json();
  if(!response.ok||!next.scene)throw Error(next.error||'시뮬레이터에 연결하지 못했어요.');
  return next;
 }
 async function refresh(){
  const version=revision;
  if(!busy){
   try{const next=await load();if(version===revision)render(next);}
   catch{if(version===revision)status.textContent='시뮬레이터 연결을 다시 확인 중이에요.';}
  }
  setTimeout(refresh,state?.phase==='running'?130:550);
 }
 async function command(action,settings={}){
  if(busy)return;
  busy=true;revision++;error='';
  try{render(await load({action,...settings}));}
  catch(e){error=e.message;status.textContent=error;}
  finally{busy=false;}
 }
 get('layout').onclick=()=>command('layout');
 get('undo').onclick=()=>command('undo');
 get('start').onclick=()=>command('start');
 get('pause').onclick=()=>command('pause');
 get('camera').onclick=()=>view.reset();
 let tap;
 const canvas=view.canvas;
 canvas.addEventListener('pointerdown',e=>{
  tap=e.isPrimary&&e.button===0?{id:e.pointerId,x:e.clientX,y:e.clientY}:null;
 });
 canvas.addEventListener('pointermove',e=>{
  if(tap&&Math.hypot(tap.x-e.clientX,tap.y-e.clientY)>7)tap=null;
 });
 canvas.addEventListener('pointercancel',()=>tap=null);
 canvas.addEventListener('pointerup',e=>{
  if(tap?.id===e.pointerId&&state?.phase==='placing'){
   const point=view.floorPosition(e.clientX,e.clientY);
   if(point)command('ignite',{point});
  }
  tap=null;
 });
 refresh();
}
