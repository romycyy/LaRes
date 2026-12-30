"""Pose playback only. No mj_step, release resampling, policy calls or scoring."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg as ff
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import ROOT, verify_source
from paired import load

protocol = verify_source()
folder, dest = map(Path,sys.argv[1:])
dest.mkdir(exist_ok=False)
rows = [json.loads(line) for line in (folder/'fresh.jsonl').read_text().splitlines()]
_, m, d, _ = load()
# Playback-only illumination and synchronized framing. No scoring model is touched.
m.vis.headlight.ambient[:] = .42
m.vis.headlight.diffuse[:] = 1.1
camera = mujoco.MjvCamera()
camera.lookat[:] = [-.07, 0, .19]
camera.distance, camera.azimuth, camera.elevation = .66, 27., -54.
font = ImageFont.load_default(size=16)
small = ImageFont.load_default(size=13)
width, height = 480, 352
labels = ['Original','Random phase','First pose held']
with mujoco.Renderer(m,height=height,width=width) as renderer:
    for case in json.loads((ROOT/'fresh.json').read_text())[:2]:
        seed = case['seed']
        inputs = [r for r in rows if r['seed']==seed]
        assert [r['arm'] for r in inputs] == protocol['arms']
        qpos = [np.load(folder/f"{seed}-{r['arm']}.npz")['qpos'] for r in inputs]
        assert all(len(q)==1500 for q in qpos)
        frames = set(range(100)) | set(range(1450,1500))
        for r in inputs:
            if r['floor_s'] is not None:
                i = int(r['floor_s']*25)
                frames.update(range(max(0,i-25),min(1500,i+10)))
        video = ff.write_frames(str(dest/f'{seed}.mp4'), (3*width,height+80), fps=25,
                                codec='libx264', quality=8, pix_fmt_in='rgb24')
        video.send(None)
        for i in sorted(frames):
            zoom = min(1., i / 9)
            camera.distance = .83 - .41*zoom
            camera.lookat[:] = [-.09, 0, .27 - .15*zoom]
            frame = Image.new('RGB',(3*width,height+80),'#0c1a2b')
            draw = ImageDraw.Draw(frame)
            for j, r in enumerate(inputs):
                d.qpos[:] = qpos[j][i]
                mujoco.mj_forward(m,d)
                renderer.update_scene(d, camera=camera)
                frame.paste(Image.fromarray(renderer.render()),(width*j,40))
                x = width*j+16
                color = '#72e0c4' if r['passed'] else '#ffad84'
                draw.text((x,11),labels[j],font=font)
                draw.text((x+310,12),f"Seed {seed}   {(i+1)/25:05.2f} s",font=small)
                outcome = 'PASS' if r['passed'] else 'FAIL'
                floor = f"floor at {r['floor_s']:.3f} s" if r['floor_s'] is not None else 'off floor'
                draw.text((x,height+51),f"{outcome}    {r['turns']:.2f} effective turns    {floor}",font=font,fill=color)
            video.send(np.asarray(frame).tobytes())
        video.close()
        print(seed, len(frames), 'frames')
