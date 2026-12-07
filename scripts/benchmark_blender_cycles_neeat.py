"""Static F12 comparison: Cycles OptiX and Photara samplers at equal SPP.

Open the source blend with background Blender. Outputs go to --output; the
source is never saved. Report the first/training frame separately from warm
frames instead of dividing a many-frame training job into an alleged FPS.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import addon_utils
import bpy
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--samples', type=int, default=64)
parser.add_argument('--width', type=int, default=640)
parser.add_argument('--height', type=int, default=360)
parser.add_argument('--frames', type=int, default=8)
parser.add_argument('--training', type=int, default=32)
parser.add_argument('--reference-samples', type=int, default=4096)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
assert min(args.samples, args.width, args.height, args.frames, args.reference_samples) > 0
args.output.mkdir(parents=True, exist_ok=True)
addon_utils.enable('photara_rs_engine')
from photara_rs_engine import native_backend, native_engine
from cycles import engine as cycles_engine
import _photara_native

scene = bpy.context.scene
source = bpy.data.filepath
original_frame = scene.frame_current
# Freeze this pose in the disposable scene. No source blend is written.
depsgraph = bpy.context.evaluated_depsgraph_get()
matrices = {o.name: o.evaluated_get(depsgraph).matrix_world.copy() for o in scene.objects}
for datablocks in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                   bpy.data.worlds, bpy.data.node_groups, bpy.data.cameras, bpy.data.lights):
    for data in datablocks:
        if hasattr(data, 'animation_data_clear'):
            data.animation_data_clear()
        if getattr(data, 'node_tree', None):
            data.node_tree.animation_data_clear()
def parent_depth(obj):
    depth = 0
    while obj.parent:
        depth += 1
        obj = obj.parent
    return depth


for obj in sorted(scene.objects, key=parent_depth):
    obj.matrix_world = matrices[obj.name]
bpy.context.view_layer.update()
scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
scene.render.resolution_percentage = 100
scene.render.use_border = False
scene.render.use_motion_blur = False
scene.render.use_multiview = False
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '32'
c = scene.cycles
c.device = 'GPU'
c.use_adaptive_sampling = False
c.use_denoising = False
c.use_pixel_jitter = False
c.seed = 42
c.use_animated_seed = True
c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 8
c.use_light_tree = True
c.pixel_filter_type, c.filter_width = 'BLACKMAN_HARRIS', 1.5
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.get_devices()
devices = []
for device in prefs.devices:
    device.use = device.type == 'OPTIX'
    if device.use:
        devices.append(device.name)
assert devices, 'No enabled OptiX GPU'
p = scene.photara_rs
p.denoise = p.adaptive_sampling = False
p.history_samples = 0
p.samples = args.samples
p.max_bounces = 8
p.seed = 42
p.film_exposure = c.film_exposure
p.pixel_filter_type, p.filter_width = 'BLACKMAN_HARRIS', 1.5
configure = native_backend._configure


def configure_aligned(scene):
    configure(scene)
    scene.photara_native.use_pixel_jitter = False


native_backend._configure = configure_aligned
# Verify this actually remains a static pose before allowing history reuse.
scene.frame_set(1)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
frozen = {o.name: np.array(o.evaluated_get(dg).matrix_world) for o in scene.objects}


def configure_static_frame(depsgraph):
    for obj in scene.objects:
        actual = np.array(obj.evaluated_get(depsgraph).matrix_world)
        assert np.allclose(actual, frozen[obj.name], rtol=0, atol=1e-6), obj.name
    native_backend.configure(depsgraph.scene_eval.original)


native_backend.configure_frame = configure_static_frame
captures = []
render_photara, render_cycles = native_engine.render, cycles_engine.render


def measure(fn, engine, depsgraph, native):
    start = time.perf_counter()
    fn(engine, depsgraph)
    row = dict(frame=scene.frame_current, render_ms=(time.perf_counter() - start) * 1000)
    if native:
        row['session'] = dict(_photara_native.session_stats(engine.session))
    captures.append(row)
    print('STATIC_FRAME', json.dumps(row), flush=True)


native_engine.render = lambda e, d: measure(render_photara, e, d, True)
cycles_engine.render = lambda e, d: measure(render_cycles, e, d, False)


def read_image(path, png=None):
    image = bpy.data.images.load(str(path), check_existing=False)
    values = np.empty(args.width * args.height * 4, np.float32)
    image.pixels.foreach_get(values)
    result = values.reshape(args.height, args.width, 4)[..., :3].copy()
    assert np.isfinite(result).all()
    if png:
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_depth = '16'
        image.save_render(str(png), scene=scene)
        scene.render.image_settings.file_format = 'OPEN_EXR'
        scene.render.image_settings.color_depth = '32'
    bpy.data.images.remove(image)
    return result


scene.render.engine = 'CYCLES'
c.samples = args.reference_samples
scene.render.filepath = str(args.output / 'reference.exr')
print('STATIC_CASE', 'reference', flush=True)
bpy.ops.render.render(write_still=True)
reference = read_image(scene.render.filepath, args.output / 'reference.png')
cases = {}
for name, engine_id, mode, enabled, pure in (
    ('cycles', 'CYCLES', 'REFERENCE', False, False),
    ('photara_reference', 'PHOTARA_RS', 'REFERENCE', False, False),
    ('photara_tree', 'PHOTARA_RS', 'REALTIME', False, False),
    ('photara_hybrid', 'PHOTARA_RS', 'REALTIME', True, False),
    ('photara_pure', 'PHOTARA_RS', 'REALTIME', True, True)):
    print('STATIC_CASE', name, flush=True)
    captures.clear()
    scene.render.engine = engine_id
    c.samples = args.samples
    p.render_mode, p.realtime_neeat = mode, enabled
    p.realtime_neeat_mode = 'PURE' if pure else 'HYBRID'
    p.realtime_warmup_frames = args.training if enabled else 0
    scene.frame_start, scene.frame_end = 1, args.frames + 1
    scene.render.filepath = str(args.output / (name + '_'))
    bpy.ops.render.render(animation=True)
    assert len(captures) == args.frames + 1, captures
    mse = []
    for frame in range(2, args.frames + 2):
        png = args.output / (name + '.png') if frame == args.frames + 1 else None
        rgb = read_image(args.output / f'{name}_{frame:04d}.exr', png)
        mse.append(float(np.mean((rgb.astype(np.float64) - reference) ** 2)))
    cases[name] = dict(first_frame_ms=captures[0]['render_ms'],
                       warm_median_ms=float(np.median([x['render_ms'] for x in captures[1:]])),
                       mean_mse=float(np.mean(mse)), frames=list(captures), frame_mse=mse)
    if enabled:
        assert captures[-1]['session']['neeat_emitters'] > 0
        assert captures[-1]['session']['neeat_tree_fraction'] == (0.0 if pure else .25)
    print('STATIC_CASE_DONE', name, json.dumps(cases[name]), flush=True)
    (args.output / 'results.json').write_text(json.dumps(dict(cases=cases), indent=2))
result = dict(metadata=dict(source=source, original_frame=original_frame,
    blender=bpy.app.binary_path, version=bpy.app.version_string, gpu=devices,
    width=args.width, height=args.height, samples=args.samples, measured_frames=args.frames,
    reference_samples=args.reference_samples, neeat_training=args.training,
    film_exposure=c.film_exposure, max_bounces=8, pixel_filter='BLACKMAN_HARRIS 1.5',
    denoising=False, history_frames=0, frame_pixel_jitter=False,
    scene='Static pose; animation removed only in disposable scene',
    timing='Native render callback including scene sync; excludes output encoding, file writes and UI'), cases=cases)
(args.output / 'results.json').write_text(json.dumps(result, indent=2))
print('CYCLES_NEEAT_STATIC_COMPARISON_PASS', flush=True)
