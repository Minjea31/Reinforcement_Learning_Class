"""Manual viewer for the single-arm shelf sorting simulation."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import mujoco.viewer
import numpy as np

from simulation.shelf_sorting import COLOR_NAMES, DEFAULT_CATALOG, MOTION, ShelfSortingEnv, shelf_camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=31)
    parser.add_argument('--catalog',type=Path,default=DEFAULT_CATALOG)
    args = parser.parse_args()
    env = ShelfSortingEnv(shelf_catalog=args.catalog if args.catalog.is_file() else None)
    window = tk.Tk()
    window.title('한 팔 · 세로 3×3 책장')
    window.geometry('480x355')
    controls = ttk.Frame(window,padding=16)
    controls.pack(fill='both',expand=True)
    status = tk.StringVar()
    ttk.Label(controls,textvariable=status).pack(anchor='w')
    sliders = []
    for title in ('어깨 X','어깨 Y','어깨 Z','팔꿈치 X','팔꿈치 Y','팔꿈치 Z','집게 열기'):
        row = ttk.Frame(controls)
        row.pack(fill='x')
        ttk.Label(row,text=title,width=12).pack(side='left')
        entry = tk.DoubleVar()
        sliders.append(entry)
        ttk.Scale(row,from_=-1.,to=1.,variable=entry).pack(side='left',fill='x',expand=True)
    seed = args.seed
    done = False

    def reset(new=False):
        nonlocal seed,done
        seed += int(new)
        env.reset(seed=seed)
        for slider,value in zip(sliders,env.target_action):
            slider.set(value)
        done = False
        update_label()

    def update_label():
        target = f'목표 칸 {COLOR_NAMES[env.color]}'
        if env.has_obstacle:
            target += f' · 장애물 {COLOR_NAMES[env.obstacle_color]}'
        status.set(f'{target}\n'
                   f'누적 보상 {env.episode_return:.2f} · {env.steps}스텝')

    buttons = ttk.Frame(controls)
    buttons.pack(fill='x',pady=8)
    ttk.Button(buttons,text='같은 배치 다시 시작',command=reset).pack(side='left',padx=(0,8))
    ttk.Button(buttons,text='새 배치',command=lambda:reset(True)).pack(side='left')
    reset()
    try:
        with mujoco.viewer.launch_passive(env.model,env.data,show_left_ui=False,show_right_ui=False) as viewer:
            with viewer.lock():
                shelf_camera(env.model,viewer.cam)
                viewer.opt.sitegroup[3] = 1

            def tick():
                nonlocal done
                if not viewer.is_running():
                    window.destroy()
                    return
                if not done:
                    action = (np.array([slider.get() for slider in sliders])-env.target_action)/MOTION
                    _,_,terminated,truncated,_ = env.step(action)
                    done = terminated or truncated
                    update_label()
                viewer.sync()
                window.after(20,tick)

            window.after(20,tick)
            window.mainloop()
    finally:
        env.close()


if __name__ == '__main__':
    main()
