"""Group the local training feeds and give each displayed model a free camera."""

import argparse
import fcntl
import queue
import signal
import threading
import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageTk

from web.dashboard_scene import Scene, receive_scene
from web.local_viewer import read_json, receive, trainer_alive
from web.training_history import CSVTail

BG, BAR, PANEL = '#10151d', '#18212b', '#1d2935'
TEXT, MUTED, TEAL = '#edf4f8', '#abbac7', '#8ae3c4'
FONTS = Path('/usr/share/fonts/truetype/nanum')
PHASES = {'training':'학습 중','evaluating':'검증 중','stopped':'중단','finished':'완료','error':'오류',
          'preparing_demonstrations':'시범 준비·모방학습','waiting_demonstrations':'시범 대기'}
TITLES = {
    'demonstration_study/tactile-shelf':'모방+강화 · 센서 책장',
    'demonstration_study/dual-arm':'모방+강화 · 양팔',
    'shelf_tactile/ppo_a2c_shelf_curriculum':'책장 센서 · 단계별',
    'shelf_tactile/ppo_a2c_shelf_unified':'책장 센서 · 통합',
    'shelf_no_obstacles/ppo_a2c_shelf_curriculum':'책장 · 단계별',
    'shelf_no_obstacles/ppo_a2c_shelf_unified':'책장 · 통합',
    'ppo_a2c_lift_progress':'양팔 · 단계별',
    'ppo_a2c_unified_milestones':'양팔 · 통합',
    'three_models_1kg_v3':'양팔 · PPO / A2C / SAC',
}


def running_groups(root):
    groups = {}
    for study in (*root.glob('*/study.json'), *root.glob('*/*/study.json')):
        folder = study.parent
        algorithms = read_json(study).get('algorithms', ())
        models = tuple(folder / name for name in algorithms if trainer_alive(folder / name))
        if models:
            key = folder.relative_to(root).as_posix()
            groups[key] = models
    demos = root.parent/'demonstration_study'
    study = read_json(demos/'study.json')
    for domain in ('tactile-shelf','dual-arm'):
        if domain in study.get('domains',()):
            models = tuple(demos/domain/name for name in study.get('algorithms',())
                           if trainer_alive(demos/domain/name))
            if models:
                groups[f'demonstration_study/{domain}'] = models
    return dict(sorted(groups.items(),key=lambda item: (item[0] not in TITLES,
                tuple(TITLES).index(item[0]) if item[0] in TITLES else item[0])))


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ('NanumGothicBold.ttf' if bold else 'NanumGothic.ttf')),size)


def caption(widget, value, style, bg, color=TEXT, pad=0):
    key = (value,style,bg,color)
    if getattr(widget,'caption_key',None)==key:
        return
    left,top,right,bottom = style.getbbox(value)
    image = Image.new('RGB',(max(1,right-left+pad*2),max(1,bottom-top+10)),bg)
    ImageDraw.Draw(image).text((pad-left,5-top),value,font=style,fill=color)
    widget.photo = ImageTk.PhotoImage(image,master=widget)
    widget.configure(image=widget.photo)
    widget.caption_key = key


def checkpoint_view(run):
    if run.parent.parent.name != 'demonstration_study':
        return False
    return read_json(run/'dashboard_stream.json').get('capture_mode') != 'live'


class ModelPanel:
    def __init__(self, parent, run, connection, mode, regular, heading):
        self.run,self.mode,self.regular = run,mode,regular
        self.frame = tk.Frame(parent,bg=PANEL,padx=12,pady=12)
        label = tk.Label(self.frame,bg=PANEL)
        label.pack(anchor='w')
        caption(label,run.name.upper(),heading,PANEL,TEAL)
        self.status = tk.Label(self.frame,bg=PANEL)
        self.status.pack(anchor='w',pady=(1,8))
        self.canvas = tk.Canvas(self.frame,bg='#0a0f16',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.picture = self.canvas.create_image(0,0)
        self.message = tk.Label(self.frame,bg=PANEL)
        self.message.pack(anchor='w',pady=(7,0))
        self.episodes = CSVTail(1)
        self.updates,self.stopped = queue.Queue(1),threading.Event()
        self.metrics = dict(frames=0,connected=False)
        self.scene = self.image = self.drag = self.photo = None
        self.scene_status = 'connecting'
        self.scene_steps = 0
        self.scene_at = 0.
        self.zoom = 1.
        self.pan = [0.,0.]
        self.dirty = True
        self.last_status = self.last_render = self.last_fallback = 0.
        self.last_jpeg = None
        if mode=='3d':
            target,args = receive_scene,(run,connection,self.updates,self.stopped)
        else:
            target,args = receive,(run,connection,self.updates,self.stopped,self.metrics)
        threading.Thread(target=target,args=args,daemon=True).start()
        self.canvas.bind('<Configure>',lambda event:self.invalidate())
        for sequence in ('<MouseWheel>','<Button-4>','<Button-5>'):
            self.canvas.bind(sequence,self.wheel)
        self.canvas.bind('<ButtonPress-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<Double-Button-1>',self.reset_view)

    def invalidate(self):
        self.dirty = True

    def press(self,event):
        self.drag = event.x,event.y

    def move(self,event):
        if self.drag is None:
            return
        dx,dy = event.x-self.drag[0],event.y-self.drag[1]
        self.drag = event.x,event.y
        if self.mode=='3d' and self.scene is not None:
            cam = self.scene.camera
            cam.azimuth = (cam.azimuth - dx*.42)%360.
            cam.elevation = min(88.,max(-88.,cam.elevation+dy*.36))
        elif self.mode=='video' and self.zoom>1.:
            limit = (1.-1./self.zoom)*.5
            for i,(pixels,size) in enumerate(((dx,self.canvas.winfo_width()),(dy,self.canvas.winfo_height()))):
                self.pan[i] = max(-limit,min(limit,self.pan[i]-pixels/max(1,size)/self.zoom))
        self.invalidate()

    def wheel(self,event):
        direction = 1 if event.num == 4 or (event.num != 5 and event.delta>0) else -1
        if self.mode=='3d' and self.scene is not None:
            cam = self.scene.camera
            cam.distance = min(8.,max(.28,cam.distance*.86**direction))
        elif self.mode=='video':
            self.zoom = min(5.,max(1.,self.zoom*1.16**direction))
            limit = (1.-1./self.zoom)*.5
            self.pan = [min(limit,max(-limit,value)) for value in self.pan]
        self.invalidate()

    def reset_view(self,_event=None):
        self.zoom,self.pan = 1.,[0.,0.]
        if self.scene:
            self.scene.reset_camera()
        self.invalidate()

    def update_status(self, now):
        state = read_json(self.run/'run_status.json')
        saved_pose = checkpoint_view(self.run)
        done = self.episodes.read(self.run/'episodes.csv')
        episode = int(done[-1]['episode'])+1 if done else 1
        step = state.get('steps',0)
        text = f'{PHASES.get(state.get("phase"),"연결 중")} · {step:,} 스텝 · 에피소드 {episode:,}'
        caption(self.status,text,self.regular,PANEL,MUTED)
        if self.mode=='3d':
            if self.scene_status=='live' and saved_pose:
                message = f'저장 자세 3D · {self.scene_steps:,} 스텝'
            elif self.scene_status=='needs_resume':
                message = '학습 재개 후 실시간 3D 연결'
            elif self.scene_status=='connecting':
                message = '실시간 3D 연결 중'
            elif time.time()-self.scene_at>3.:
                message = f'마지막 수신 자세 · {self.scene_steps:,} 스텝'
            else:
                message = f'실시간 3D · {self.scene_steps:,} 스텝'
        else:
            message = '체크포인트 학습 화면' if saved_pose else (
                '실제 학습 영상' if self.metrics['connected'] else '최근 학습 화면')
        caption(self.message,message,self.regular,PANEL,MUTED)
        self.last_status = now

    def apply_scene(self, update):
        if isinstance(update,str):
            self.scene_status = update
            return
        config,payload = update
        self.scene_status = 'live'
        if payload['captured_at']==self.scene_at:
            return
        if self.scene is None:
            self.scene = Scene(config)
        self.scene.pose(payload)
        self.scene_at,self.scene_steps = payload['captured_at'],payload['steps']
        self.invalidate()

    def update(self, now):
        if now-self.last_status >= .85:
            self.update_status(now)
        try:
            update = self.updates.get_nowait()
        except queue.Empty:
            update = None
        if self.mode=='3d':
            if update is not None:
                self.apply_scene(update)
            if self.scene and self.dirty and now-self.last_render>=.070:
                self.image = self.scene.frame()
                self.dirty = True
                self.last_render = now
        else:
            if update is not None:
                self.image = update
                self.dirty = True
            elif not self.metrics['connected'] and now-self.last_fallback>=1.:
                self.last_fallback = now
                path = self.run/'live_frame.jpg'
                try:
                    stamp = path.stat().st_mtime_ns
                    if stamp!=self.last_jpeg:
                        with Image.open(path) as source:self.image = source.convert('RGB')
                        self.last_jpeg = stamp
                        self.dirty = True
                except OSError:
                    pass
        if self.dirty and self.image is not None:
            width,height = self.canvas.winfo_width(),self.canvas.winfo_height()
            if width<4 or height<4:
                return
            frame = self.image
            if self.mode=='video' and self.zoom>1.:
                w,h = frame.size
                x,y = .5+self.pan[0],.5+self.pan[1]
                radius = .5/self.zoom
                frame = frame.crop((round(w*(x-radius)),round(h*(y-radius)),
                                    round(w*(x+radius)),round(h*(y+radius))))
            size = min(width/frame.width,height/frame.height)
            frame = frame.resize((max(1,int(frame.width*size)),max(1,int(frame.height*size))),Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(frame,master=self.canvas)
            self.canvas.itemconfigure(self.picture,image=self.photo)
            self.canvas.coords(self.picture,width//2,height//2)
            self.dirty = False

    def close(self):
        self.stopped.set()
        if self.scene:
            self.scene.close()
        self.frame.destroy()


class Dashboard:
    def __init__(self, root, study_root, connection):
        self.root,self.study_root,self.connection = root,study_root,connection
        self.regular,self.heading,self.brand = font(14),font(19,True),font(26,True)
        self.mode,self.selected,self.groups,self.panels = 'video',None,{},[]
        self.last_scan = 0.
        root.title('학습 모니터 · Dual Reacher')
        root.configure(bg=BG)
        root.geometry('1460x670+64+120')
        root.minsize(960,490)
        shell = tk.Frame(root,bg=BG,padx=18,pady=18)
        shell.pack(fill='both',expand=True)
        self.sidebar = tk.Frame(shell,bg=BAR,width=225,padx=10,pady=12)
        self.sidebar.pack(side='left',fill='y')
        self.sidebar.pack_propagate(False)
        title = tk.Label(self.sidebar,bg=BAR)
        title.pack(anchor='w',padx=6,pady=(1,14))
        caption(title,'학습 모니터',self.heading,BAR)
        self.nav = tk.Frame(self.sidebar,bg=BAR)
        self.nav.pack(fill='x')
        main = tk.Frame(shell,bg=BG)
        main.pack(side='left',fill='both',expand=True,padx=(16,0))
        header = tk.Frame(main,bg=BG)
        header.pack(fill='x')
        self.title = tk.Label(header,bg=BG)
        self.title.pack(side='left')
        self.toggles = {}
        for mode in ('3d','video'):
            button = tk.Button(header,bd=0,relief='flat',padx=10,pady=5,cursor='hand2',
                               command=lambda selected=mode:self.change_mode(selected))
            button.pack(side='right',padx=(6,0))
            self.toggles[mode] = button
        self.help = tk.Label(main,bg=BG)
        self.help.pack(anchor='w',pady=(6,12))
        self.grid = tk.Frame(main,bg=BG)
        self.grid.pack(fill='both',expand=True)
        self.grid.rowconfigure(0,weight=1)
        self.render_header()
        root.after(0,self.tick)

    def render_header(self):
        title = TITLES.get(self.selected,self.selected or '학습 화면 대기')
        caption(self.title,title,self.brand,BG)
        models = self.groups.get(self.selected,())
        checkpoint = bool(models) and all(map(checkpoint_view,models))
        labels = ('저장 3D','학습 화면') if checkpoint else ('실시간 3D','실시간 영상')
        for mode,button in self.toggles.items():
            color = PANEL if self.mode==mode else BAR
            button.configure(bg=color,activebackground=color)
            caption(button,labels[0 if mode=='3d' else 1],self.regular,color,
                    TEAL if self.mode==mode else TEXT,pad=4)
        hint = ('휠 확대 · 드래그로 회전 · 더블 클릭 초기화' if self.mode=='3d'
                else ('체크포인트 저장 때 화면 갱신 · 휠 확대' if checkpoint
                      else '휠 확대 · 드래그로 이동 · 실시간 3D에서 카메라 회전'))
        caption(self.help,hint,self.regular,BG,MUTED)

    def render_navigation(self):
        for widget in self.nav.winfo_children():
            widget.destroy()
        for key,models in self.groups.items():
            selected = key==self.selected
            color = PANEL if selected else BAR
            button = tk.Button(self.nav,bg=color,activebackground=PANEL,bd=0,pady=10,
                               relief='flat',anchor='w',cursor='hand2',
                               command=lambda group=key:self.select(group))
            button.pack(fill='x',pady=2)
            caption(button,f'{TITLES.get(key,key.split("/")[-1])}  ·  {len(models)}',self.regular,
                    color,TEAL if selected else TEXT,pad=6)

    def render_panels(self):
        for panel in self.panels:
            panel.close()
        self.panels = []
        models = self.groups.get(self.selected,())
        for column in range(3):
            self.grid.columnconfigure(column,weight=1 if column<len(models) else 0,uniform='model')
        for column,run in enumerate(models):
            panel = ModelPanel(self.grid,run,self.connection,self.mode,self.regular,self.heading)
            panel.frame.grid(row=0,column=column,sticky='nsew',padx=(0 if column==0 else 10,0))
            self.panels.append(panel)

    def select(self,key):
        if key!=self.selected:
            self.selected = key
            self.render_header()
            self.render_navigation()
            self.render_panels()

    def change_mode(self,mode):
        if mode!=self.mode:
            self.mode = mode
            self.render_header()
            self.render_panels()

    def tick(self):
        now = time.monotonic()
        if now-self.last_scan>=2.:
            self.last_scan = now
            groups = running_groups(self.study_root)
            if groups!=self.groups:
                previous = self.groups.get(self.selected)
                self.groups = groups
                if self.selected not in groups:
                    self.selected = next(iter(groups),None)
                self.render_header()
                self.render_navigation()
                if previous!=groups.get(self.selected):
                    self.render_panels()
            else:
                self.render_header()
        for panel in self.panels:
            try:
                panel.update(now)
            except (OSError,ValueError,RuntimeError) as fault:
                caption(panel.message,f'화면을 갱신하는 중 · {type(fault).__name__}',self.regular,PANEL,MUTED)
        self.root.after(48,self.tick)

    def close(self):
        for panel in self.panels:
            panel.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,default=Path('runs/studies'))
    parser.add_argument('--connection-dir',default='runtime/web_connection')
    args = parser.parse_args()
    runtime = Path('runtime')
    runtime.mkdir(exist_ok=True)
    with (runtime/'training_dashboard.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('학습 모니터가 이미 열려 있습니다.')
            return
        root = tk.Tk()
        dashboard = Dashboard(root,args.study_root.resolve(),args.connection_dir)
        root.protocol('WM_DELETE_WINDOW',dashboard.close)
        signal.signal(signal.SIGTERM,lambda *_:root.after(0,dashboard.close))
        root.mainloop()


if __name__=='__main__':
    main()
