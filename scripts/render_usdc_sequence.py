"""Render baked rigid USD meshes with the standalone Photara sequence executable.

Requires usd-core. Uses displayColor and neutral environment illumination.
"""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from pxr import Usd, UsdGeom, Gf


def numbers(values):
    return " ".join(format(float(v), ".9g") for v in values)


def matrix_text(matrix):
    return numbers(matrix[col][row] for row in range(3) for col in range(4))


def render(args):
    stage = Usd.Stage.Open(str(args.input.resolve()))
    start = args.start if args.start is not None else math.ceil(stage.GetStartTimeCode())
    end = args.end if args.end is not None else math.floor(stage.GetEndTimeCode())
    if end < start or min(args.width, args.height, args.samples) < 1:
        raise ValueError("Invalid frame range, dimensions or samples")
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    cameras = [p for p in prims if p.IsA(UsdGeom.Camera)]
    camera = stage.GetPrimAtPath(args.camera) if args.camera else next(iter(cameras), None)
    if not camera or not camera.IsA(UsdGeom.Camera):
        raise ValueError("A USD perspective camera is required")
    lens = UsdGeom.Camera(camera).GetCamera(start)
    if lens.projection != Gf.Camera.Perspective:
        raise ValueError("Only perspective cameras are supported")
    # Photara specifies the field of view along the shorter image dimension.
    aperture = lens.horizontalAperture * min(1, args.height / args.width)
    root = ET.Element("cycles")
    ET.SubElement(root, "camera", width=str(args.width), height=str(args.height),
                  fov=str(2 * math.atan(aperture / (2 * lens.focalLength))))
    bg = ET.SubElement(root, "background")
    ET.SubElement(bg, "background", name="sky", color="1 1 1", strength="1")
    ET.SubElement(bg, "connect", {"from": "sky background", "to": "output surface"})
    meshes = []
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility(start) == UsdGeom.Tokens.invisible:
            continue
        attrs = [mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()]
        if any(attr.ValueMightBeTimeVarying() for attr in attrs):
            raise ValueError(f"Animated mesh data needs a deformation cache: {prim.GetPath()}")
        points, counts, indices = [attr.Get(start) for attr in attrs]
        if not points or not counts:
            continue
        name = str(prim.GetPath())
        colors = mesh.GetDisplayColorAttr().Get(start)
        shader = ET.SubElement(root, "shader", name=name)
        ET.SubElement(shader, "diffuse_bsdf", name="surface",
                      color=numbers(colors[0] if colors else (.7, .7, .7)))
        ET.SubElement(shader, "connect", {"from": "surface bsdf", "to": "output surface"})
        obj = ET.SubElement(ET.SubElement(root, "state", shader=name), "object", name=name)
        ET.SubElement(obj, "mesh", P=numbers(c for p in points for c in p),
                      nverts=" ".join(map(str, counts)), verts=" ".join(map(str, indices)))
        meshes.append(prim)
    if not meshes:
        raise ValueError("No visible polygon meshes found")
    dynamic = []
    for prim in meshes:
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            xf = UsdGeom.Xformable(ancestor)
            if xf and xf.TransformMightBeTimeVarying():
                dynamic.append(prim)
                break
            ancestor = ancestor.GetParent()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        scene = Path(directory) / "scene.xml"
        manifest = Path(directory) / "frames.txt"
        ET.ElementTree(root).write(scene, encoding="utf-8")
        flip = Gf.Matrix4d().SetScale(Gf.Vec3d(1, 1, -1))
        cache = UsdGeom.XformCache()
        with manifest.open("w", encoding="utf-8") as file:
            for frame, tick in enumerate(range(start, end + 1), 1):
                cache.SetTime(Usd.TimeCode(tick))
                transforms = meshes if frame == 1 else dynamic
                pose = flip * cache.GetLocalToWorldTransform(camera)
                print(frame, matrix_text(pose), len(transforms), file=file)
                for prim in transforms:
                    print(f'"{prim.GetPath()}"', matrix_text(cache.GetLocalToWorldTransform(prim)), file=file)
        subprocess.run([str(args.renderer.resolve()), "--background", "--render-mode", "REALTIME",
                        "--samples-per-frame", str(args.samples), "--width", str(args.width),
                        "--height", str(args.height), "--sequence", str(manifest),
                        "--output", str(args.output.resolve() / "frame_"), str(scene)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--renderer", type=Path, default=Path(__file__).resolve().parents[1]
                        / "install" / "photara_rs_sequence.exe")
    parser.add_argument("--camera", help="USD camera prim path (default: first camera)")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=1)
    render(parser.parse_args())
