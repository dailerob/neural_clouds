"""Encode a PNG frame sequence to H.264 MP4 with Blender's video sequencer (Blender bundles FFmpeg).
  "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe" -b -P movie/encode.py -- <frames dir> <out.mp4> [fps]
"""
import glob
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
src, out = os.path.abspath(args[0]), os.path.abspath(args[1])
fps = int(args[2]) if len(args) > 2 else 30
files = sorted(glob.glob(os.path.join(src, "*.png")))
assert files, "no frames in " + src

sc = bpy.context.scene
sc.sequence_editor_create()
strip = sc.sequence_editor.strips.new_image("frames", files[0], channel=1, frame_start=1)
for f in files[1:]:
    strip.elements.append(os.path.basename(f))
sc.frame_start, sc.frame_end = 1, len(files)
sc.render.fps, sc.render.fps_base = fps, 1
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
sc.view_settings.view_transform = "Standard"          # frames are already tone-mapped sRGB: pass them through
sc.view_settings.look = "None"
sc.view_settings.exposure, sc.view_settings.gamma = 0.0, 1.0
sc.render.image_settings.file_format = "FFMPEG"
ff = sc.render.ffmpeg
ff.format, ff.codec = "MPEG4", "H264"
ff.constant_rate_factor = "PERC_LOSSLESS"
ff.ffmpeg_preset = "GOOD"
ff.gopsize = fps
sc.render.filepath = out
bpy.ops.render.render(animation=True)
print("wrote", out, len(files), "frames")
