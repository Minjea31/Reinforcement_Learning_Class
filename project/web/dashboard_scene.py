"""Stream actual render states from running trainers to the local dashboard."""

import json
import queue
from urllib import error, request

from web.live_access import read_credentials
from web.local_viewer import read_json, stream_port


def receive_scene(run, connection_dir, updates, stopped):
    """Fetch the live MuJoCo pose without stepping a second simulation."""
    while not stopped.is_set():
        config = read_json(run / 'config.json')
        port = stream_port(run)
        delay = .10
        try:
            if not isinstance(port,int) or not 0 < port <= 65535:
                raise ValueError('Missing stream port')
            token = read_credentials(connection_dir)['stream_token']
            req = request.Request(f'http://127.0.0.1:{port}/scene',headers={'Authorization':'Bearer '+token})
            with request.urlopen(req,timeout=.8) as response:
                blob = response.read(512_001)
            if len(blob)>512_000:
                raise ValueError('Oversized 3D frame')
            frame = config['env_config'],json.loads(blob)
        except error.HTTPError as exc:
            frame = 'needs_resume' if exc.code==404 else 'connecting'
            delay = 2.
        except (OSError,ValueError,KeyError):
            frame = 'connecting'
            delay = .75
        if not stopped.is_set():
            try:
                updates.get_nowait()
            except queue.Empty:
                pass
            updates.put_nowait(frame)
        stopped.wait(delay)


class Scene:
    """Display the training model's pose with a camera independent of the trainer."""

    def __init__(self, config):
        import mujoco
        from simulation.dual_reacher import DualReacherEnv
        from simulation.shelf_sorting import ShelfSortingEnv, shelf_scene_options

        self.shelf = config.get('task_mode')=='shelf_sorting'
        self.camera = mujoco.MjvCamera()
        self.options = shelf_scene_options() if self.shelf else None
        self.env = (ShelfSortingEnv(shelf_version=config.get('shelf_version',1),
                                    shelf_extra_height=config.get('shelf_extra_height',0.))
                    if self.shelf else DualReacherEnv())
        try:
            self.renderer = mujoco.Renderer(self.env.model,height=350,width=560)
        except BaseException:
            self.env.close()
            raise
        self.reset_camera()

    def reset_camera(self):
        if self.shelf:
            from simulation.shelf_sorting import shelf_camera
            shelf_camera(self.env.model,self.camera)
        else:
            self.camera.lookat[:] = [0,0,.78]
            self.camera.distance,self.camera.azimuth,self.camera.elevation = 2.45,90,-40

    def pose(self, pose):
        import mujoco
        import numpy as np
        env = self.env
        flag = mujoco.mjtState.mjSTATE_INTEGRATION
        physics = np.asarray(pose['physics'],dtype=float)
        if physics.shape != (mujoco.mj_stateSize(env.model,flag),) or not np.isfinite(physics).all():
            raise ValueError('Invalid pose')
        model = pose['model']
        for field in ('geom_size','site_pos','site_size','body_mass','body_inertia'):
            if field in model:
                getattr(env.model,field)[:] = model[field]
        if model:
            mujoco.mj_setConst(env.model,env.data)
        if self.shelf and pose['color'] is not None:
            env.model.geom_rgba[env.payload_geom] = env.palette[pose['color']]
        mujoco.mj_setState(env.model,env.data,physics,flag)
        mujoco.mj_forward(env.model,env.data)

    def frame(self):
        from PIL import Image
        self.renderer.update_scene(self.env.data,camera=self.camera,scene_option=self.options)
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()
        self.env.close()
