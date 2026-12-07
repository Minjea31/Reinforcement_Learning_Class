import {
 AmbientLight, BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, DirectionalLight,
 Group, InstancedMesh, Line, LineBasicMaterial, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial,
 Object3D, PerspectiveCamera, Plane, Raycaster, Scene, SphereGeometry, Vector2, Vector3, WebGLRenderer,
} from './three.module.min.js';

const vertical=new Vector3(0,1,0);
const clamp=(value,min,max)=>Math.min(max,Math.max(min,value));

export class FireView {
 constructor(container){
  this.renderer=new WebGLRenderer({antialias:true});
  this.renderer.setPixelRatio(Math.min(window.devicePixelRatio,1.75));
  this.canvas=this.renderer.domElement;
  this.canvas.tabIndex=0;
  this.canvas.setAttribute('aria-label','소방 시뮬레이션 3D 장면. 화살표로 회전, 더하기와 빼기로 확대와 축소');
  this.pointers=new Map();
  this.scene=new Scene();
  this.scene.background=new Color(0x0c121b);
  this.camera=new PerspectiveCamera(46,1,.08,110);
  this.roomScale=1;
  this.camera.up.set(0,0,1);
  const sun=new DirectionalLight(0xffe2bf,2.6);sun.position.set(-4,-6,9);
  this.scene.add(sun,new AmbientLight(0xc0d8f4,1.65));
  this.arm=[];
  this.firePool=[];
  this.water=[];
  this.fanBasis=new Matrix4();
  this.unitBox=new BoxGeometry(1,1,1);
  this.unitSphere=new SphereGeometry(1,14,10);
  this.unitLink=new CylinderGeometry(1,1,1,16);
  this.floorModel=new Group();this.scene.add(this.floorModel);
  this.carriage=this.mesh(this.unitBox,0xe5a72a);
  this.carriage.scale.set(.28,.28,.14);
  for(const [color,radius] of [[0xe3ad57,.052],[0x2689c2,.057],[0x4d9ec4,.043]]){
   const segment=this.mesh(this.unitLink,color);
   const joint=this.mesh(this.unitSphere,color);
   joint.scale.setScalar(radius*1.55);
   this.arm.push({segment,joint,radius});
  }
  this.nozzle=this.mesh(this.unitBox,0xffc45d);
  this.nozzle.scale.set(.165,.078,.105);
  for(let index=0;index<3;index++){
   const geometry=new BufferGeometry();
   geometry.setAttribute('position',new BufferAttribute(new Float32Array(30),3));
   const material=new LineBasicMaterial({color:index===0?0x7ae9ff:0x318dd3,transparent:true,opacity:index===0?.95:.63});
   const line=new Line(geometry,material);line.frustumCulled=false;line.visible=false;
   this.water.push(line);this.scene.add(line);
  }
  container.append(this.canvas);
  this.reset();
  this.controls();
  this.resizeObserver=new ResizeObserver(()=>this.draw());
  this.resizeObserver.observe(container);
 }
 mesh(geometry,color,parent=this.scene,emissive=false){
  const material=emissive?new MeshBasicMaterial({color}):new MeshStandardMaterial({color,roughness:.78});
  const mesh=new Mesh(geometry,material);parent.add(mesh);return mesh;
 }
 setupRoom([x,y],[rx,ry],[verticalRails,horizontalRails],obstacles,racks,railSections,railGaps,key){
  const roomScale=Math.max(x,y)/5;
  this.distance*=roomScale/this.roomScale;
  this.roomScale=roomScale;
  for(const item of [...this.floorModel.children]){
   item.material.dispose();this.floorModel.remove(item);
  }
  const width=Math.round(2*x),height=Math.round(2*y);
  const floor=new InstancedMesh(this.unitBox,new MeshStandardMaterial({roughness:.9}),width*height);
  const pose=new Object3D();pose.scale.set(1,1,.075);
  const colors=[new Color(0x273341),new Color(0x334454)];
  for(let j=0;j<height;j++)for(let i=0;i<width;i++){
   const index=j*width+i;
   pose.position.set(i-x+.5,j-y+.5,-.038);pose.updateMatrix();
   floor.setMatrixAt(index,pose.matrix);floor.setColorAt(index,colors[(i+j)%2]);
  }
  this.floorModel.add(floor);
  const railBoxes=railSections?.map(([axis,line,lo,hi])=>axis===0?
   [(lo+hi)/2,line,3.2,hi-lo,.104,.104,0x9eafc4]:[line,(lo+hi)/2,3.2,.104,hi-lo,.104,0x9eafc4])??[
   ...horizontalRails.map(y=>[0,y,3.2,2*(rx+.08),.104,.104,0x9eafc4]),
   ...verticalRails.map(x=>[x,0,3.2,.104,2*(ry+.08),.104,0x9eafc4]),
  ];
  const gapEnds=railGaps.flatMap(([axis,line,lo,hi])=>[lo,hi].map(edge=>
   [...(axis===0?[edge,line]:[line,edge]),3.2,.146,.146,.146,0xf96831]));
  for(const [a,b,z,w,d,h,c] of [
   [0,y,.18,2*x,.07,.36,0x677481],[0,-y,.18,2*x,.07,.36,0x677481],
   [x,0,.18,.07,2*y,.36,0x677481],[-x,0,.18,.07,2*y,.36,0x677481],
   ...railBoxes,...gapEnds,
   ...obstacles.map(([x,y,hx,hy,height])=>[x,y,height/2,2*hx,2*hy,height,0xa4714c]),
   ...racks.map(([x,y,z,hx,hy,hz,tint])=>
    [x,y,z,2*hx,2*hy,2*hz,[0x345773,0x637887,0xa66638,0x6d7854,0xb48d4f,0x54858c,0x914d4a,0xa1915c][tint]]),
  ]){
   const box=this.mesh(this.unitBox,c,this.floorModel);
   box.position.set(a,b,z);box.scale.set(w,d,h);
  }
  this.roomKey=key;
 }
 newFire(){
  const group=new Group();
  const strands=[0xf9400c,0xff750a,0xffbf32,0xffe97e].map(color=>this.mesh(this.unitSphere,color,group,true));
  const smoke=[0,1].map(()=>{
   const item=this.mesh(this.unitSphere,0x6e645f,group,true);
   item.material.transparent=true;item.material.depthWrite=false;
   return item;
  });
  const ember=this.mesh(this.unitSphere,0xffc23a,group,true);
  this.scene.add(group);
  return {group,strands,smoke,ember};
 }
 update(frame){
  if(!frame?.arm||frame.arm.length!==4)return;
  const railLines=frame.rail_lines??[[0],[0]],obstacles=frame.obstacles??[],racks=frame.racks??[];
  const railSections=frame.rail_sections,railGaps=frame.rail_gaps??[];
  const key=JSON.stringify([frame.room,frame.rail,railLines,obstacles,racks,railGaps]);
  if(key!==this.roomKey)this.setupRoom(frame.room,frame.rail,railLines,obstacles,racks,railSections,railGaps,key);
  const points=frame.arm.map(point=>new Vector3(...point));
  this.carriage.position.copy(points[0]);
  this.arm.forEach(({joint,segment,radius},i)=>{
   const a=points[i],b=points[i+1],direction=b.clone().sub(a);
   joint.position.copy(b);
   segment.position.copy(a).lerp(b,.5);
   segment.scale.set(radius,direction.length(),radius);
   segment.quaternion.setFromUnitVectors(vertical,direction.normalize());
  });
  const nozzleAxis=points[2].clone().sub(points[3]).normalize();
  const fanAxis=new Vector3(...frame.fan_axis);
  this.fanBasis.makeBasis(fanAxis,nozzleAxis.clone().cross(fanAxis).normalize(),nozzleAxis);
  this.nozzle.quaternion.setFromRotationMatrix(this.fanBasis);
  this.nozzle.position.copy(points[3]).addScaledVector(nozzleAxis,.052);
  while(this.firePool.length<frame.fires.length)this.firePool.push(this.newFire());
  this.firePool.forEach(({group,strands,smoke,ember},index)=>{
   group.visible=index<frame.fires.length;
   if(!group.visible)return;
   const [x,y,intensity]=frame.fires[index];
   group.position.set(x,y,0);
   const scale=Math.sqrt(intensity),phase=frame.time*14+x*4+y*3;
   strands.forEach((strand,i)=>{
    strand.visible=!frame.compact_fire||i<2;
    const azimuth=phase*.22+i*2.4;
    const height=(.39-i*.059)*scale*(1+.18*Math.sin(phase+i*2));
    const dx=Math.cos(azimuth),dy=Math.sin(azimuth);
    strand.position.set(.092*dx*scale,.092*dy*scale,height+.007);
    strand.rotation.set(-.36*dy,.36*dx,0);strand.scale.set(.105*scale,.083*scale,height);
   });
   smoke.forEach((puff,i)=>{
    puff.visible=!frame.compact_fire||i===0;
    const life=(frame.time*.8+i*.48+index*.18)%1;
    puff.scale.setScalar((.13+life*.18)*scale);
    puff.position.set(.28*life,.075*life,(.73+.78*life)*scale);
    puff.material.opacity=.23*(1-life);
   });
   const drift=(frame.time*.95+index*.3)%1;
   ember.position.set(.29*drift,.084*Math.cos(phase),(.47+.65*drift)*scale);
   ember.scale.set(.012,.012,.03);
   ember.visible=!frame.compact_fire;
  });
  this.water.forEach((line,i)=>{
   const path=frame.water[i];
   line.visible=Boolean(path);
   if(path){
    const points=line.geometry.attributes.position;
    path.forEach((vertex,j)=>points.setXYZ(j,...vertex));
    points.needsUpdate=true;line.geometry.setDrawRange(0,path.length);
   }
  });
  this.draw();
 }
 reset(){
  this.azimuth=-2.26;this.elevation=.61;this.distance=14.6*this.roomScale;
  this.draw();
 }
 draw(){
  const width=this.canvas.clientWidth,height=this.canvas.clientHeight;
  if(!width||!height)return;
  if(width!==this.width||height!==this.height){
   this.renderer.setSize(width,height,false);this.camera.aspect=width/height;
   this.camera.updateProjectionMatrix();this.width=width;this.height=height;
  }
  const horizontal=this.distance*Math.cos(this.elevation);
  this.camera.position.set(horizontal*Math.cos(this.azimuth),horizontal*Math.sin(this.azimuth),
                           1.15+this.distance*Math.sin(this.elevation));
  this.camera.lookAt(0,0,1.15);
  this.renderer.render(this.scene,this.camera);
 }
 orbit(dx,dy){
  this.azimuth-=dx*.009;
  this.elevation=clamp(this.elevation+dy*.009,.09,1.48);
  this.draw();
 }
 zoom(ratio){
  this.distance=clamp(this.distance*ratio,2.3,28*this.roomScale);
  this.draw();
 }
 floorPosition(clientX,clientY){
  const box=this.canvas.getBoundingClientRect();
  const mouse=new Vector2(2*(clientX-box.left)/box.width-1,1-2*(clientY-box.top)/box.height);
  const ray=new Raycaster();
  ray.setFromCamera(mouse,this.camera);
  const point=ray.ray.intersectPlane(new Plane(new Vector3(0,0,1),0),new Vector3());
  return point?[point.x,point.y]:null;
 }
 controls(){
  const el=this.canvas;
  const span=()=>{
   const [a,b]=this.pointers.values();
   return b?Math.hypot(a[0]-b[0],a[1]-b[1]):0;
  };
  el.addEventListener('pointerdown',event=>{
   el.setPointerCapture(event.pointerId);
   this.pointers.set(event.pointerId,[event.clientX,event.clientY]);
  });
  el.addEventListener('pointermove',event=>{
   const old=this.pointers.get(event.pointerId);
   if(!old)return;
   const prior=span();
   this.pointers.set(event.pointerId,[event.clientX,event.clientY]);
   if(this.pointers.size===1)this.orbit(event.clientX-old[0],event.clientY-old[1]);
   if(this.pointers.size===2&&prior&&span())this.zoom(prior/span());
  });
  for(const name of ['pointerup','pointercancel','lostpointercapture']){
   el.addEventListener(name,event=>this.pointers.delete(event.pointerId));
  }
  el.addEventListener('wheel',event=>{event.preventDefault();this.zoom(Math.exp(event.deltaY*.0012));},{passive:false});
  el.addEventListener('keydown',event=>{
   switch(event.key){
    case 'ArrowLeft':this.orbit(-24,0);break;
    case 'ArrowRight':this.orbit(24,0);break;
    case 'ArrowUp':this.orbit(0,24);break;
    case 'ArrowDown':this.orbit(0,-24);break;
    case '+':case '=':this.zoom(.86);break;
    case '-':this.zoom(1.16);break;
    default:return;
   }
   event.preventDefault();
  });
 }
}
