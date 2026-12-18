"""Generate mixed public Blender scenes and measure untransformed, bottom-up linear RGB."""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
N = 32
CASES = ("shutter", "ring", "wax", "bounce")


def generate(folder, seed):
    import bpy
    s = bpy.context.scene
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    s.camera.location = (0, 0, 3)
    s.camera.rotation_euler = (0, 0, 0)
    s.camera.data.lens = 54
    r = s.render
    r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = N
    r.resolution_percentage = 100
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    cy = s.cycles
    cy.use_adaptive_sampling = cy.use_denoising = False
    cy.pixel_filter_type = "BOX"
    cy.seed, cy.samples, cy.max_bounces = seed, 256, 5
    cy.sample_clamp_indirect = 0
    s.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (.52, .65, .9, 1)
    s.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 1

    def shader(kind, socket="Surface"):
        mat = bpy.data.materials.new(kind)
        mat.use_nodes = True
        bpy.context.object.data.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        node = tree.nodes.new("ShaderNode" + kind)
        tree.links.new(node.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[socket])
        return node.inputs

    def save(name):
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")))
        r.filepath = str(folder / (name + ".exr"))
        bpy.ops.render.render(write_still=True)
        data = bpy.data.images.load(r.filepath, check_existing=False).pixels[:]
        (folder / (name + ".json")).write_text(json.dumps([data[i:i+3] for i in range(0, len(data), 4)]))

    bpy.ops.mesh.primitive_plane_add(size=1.22)
    card = bpy.context.object
    shader("Emission")["Color"].default_value = (1.8, .14, .26, 1)
    card.shape_key_add(name="Basis")
    key = card.shape_key_add(name="Shear")
    for p in key.data:
        p.co.x += .85 * p.co.y
    for frame, value in ((1, 0), (2, 1)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
        s.camera.location.x = .1 * (value - .5)
        s.camera.keyframe_insert("location", frame=frame)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, .65))
    bpy.context.object.scale = (1.5, 1.5, .18)
    fog = shader("VolumeAbsorption", "Volume")
    fog["Color"].default_value = (.1, .55, .8, 1)
    fog["Density"].default_value = 1.3
    r.use_motion_blur, r.motion_blur_shutter = True, 1
    s.frame_set(1, subframe=.5)
    save("shutter")
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    r.use_motion_blur = False
    bpy.ops.mesh.primitive_torus_add(major_segments=24, minor_segments=10, major_radius=.53,
                                    minor_radius=.19, location=(0, 0, .42))
    fog = shader("VolumeAbsorption", "Volume")
    fog["Color"].default_value = (0, .42, .94, 1)
    fog["Density"].default_value = 4.2
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=.66, location=(0, 0, -.52))
    paint = shader("BsdfPrincipled")
    paint["Base Color"].default_value = (.82, .38, .16, 1)
    paint["Metallic"].default_value = .42
    paint["Coat Weight"].default_value = .3
    paint["Roughness"].default_value = .38
    bpy.ops.object.light_add(type="POINT", location=(-1, 1, 1.8))
    bpy.context.object.data.energy = 24
    bpy.context.object.data.shadow_soft_size = .14
    save("ring")
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    s.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = .08
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.75)
    bpy.context.object.scale.z = .055
    wax = shader("BsdfPrincipled")
    wax["Base Color"].default_value = (.8, .5, .3, 1)
    wax["Subsurface Weight"].default_value = 1
    wax["Subsurface Scale"].default_value = 1
    wax["Subsurface Radius"].default_value = (.3, .25, .2)
    bpy.ops.object.light_add(type="AREA", location=(.12, -.1, -.8))
    bpy.context.object.rotation_euler.x = math.pi
    bpy.context.object.data.energy = 3
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = .8
    save("wax")
    # Light cannot contribute directly in the medium. A phase ray must
    # reach the off-camera wall before the Sun can illuminate the fog.
    for ob in list(s.objects):
        if ob != s.camera:
            bpy.data.objects.remove(ob, do_unlink=True)
    s.world = None
    cy.volume_bounces = 1
    cy.samples = 1024
    s.camera.data.lens = 800
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.scale = (.5, .5, .2)
    scatter = shader("VolumeScatter", "Volume")
    scatter["Color"].default_value = (1, 1, 1, 1)
    scatter["Density"].default_value = 1
    bpy.ops.mesh.primitive_plane_add(size=4, location=(.6,0,0), rotation=(0,-math.pi/2,0))
    shader("BsdfDiffuse")["Color"].default_value = (1, .5, .125, 1)
    bpy.ops.object.light_add(type="SUN", rotation=(0,-math.pi/2,0))
    bpy.context.object.data.angle = 0
    bpy.context.object.data.energy = math.pi
    bpy.context.object.visible_volume_scatter = False
    save("bounce")


def check(args, folder):
    from cycles_parity import Render
    def run(name, *cmd):
        proc = subprocess.run([args.blender, "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1",
                               *cmd], capture_output=True, text=True, timeout=180)
        log = proc.stdout + proc.stderr
        (folder / (name + ".log")).write_text(log)
        if proc.returncode:
            raise AssertionError(log[-1200:])
        return [line for line in log.splitlines() if "export_blender: warning:" in line]

    live = args.blender != "none"
    if not live:
        folder = ROOT / "tests/mixed_parity"
    elif not args.reuse:
        run("cycles", "-P", __file__, "--", folder, str(args.seed))
    with Render(args.exe) as render:
        for name in CASES:
            scene = folder / (name + ".br")
            report = folder / (name + ".report.json")
            extra = [] if args.baseline else ["--report", report]
            warnings = run(name, scene.with_suffix(".blend"), "-P", args.exporter, "--", scene, *extra) if live else []
            pixels = render.file(scene, N, N, 1024 if name == "bounce" else 256, 5, args.seed)
            ref = json.loads(scene.with_suffix(".json").read_text())
            assert len(ref) == len(pixels) and max(map(max, ref)) > {"wax": .1, "bounce": .03}.get(name, .5)
            rmse = math.sqrt(sum((a-b)**2 for p, q in zip(pixels, ref) for a, b in zip(p, q))/(N*N*3))
            print(f"{args.seed} {name} Cycles linear RGB RMSE {rmse:.7f}, warnings {warnings}", flush=True)
            if not args.baseline and live:
                info = json.loads(report.read_text())
                assert info["version"] == 1 and info["warnings"] == [] and not warnings
                active = {issue["feature"] for issue in info["issues"]}
                assert {"shutter": "motion_blur", "ring": "volume_transport", "wax": "subsurface", "bounce": "volume_transport"}[name] in active
            if not args.baseline:
                assert rmse < {"shutter": .015, "ring": .018, "wax": .055, "bounce": .015}[name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe")
    p.add_argument("--blender", default="blender")
    p.add_argument("--exporter", default=ROOT / "tools/export_blender.py")
    p.add_argument("--seed", type=int, default=3989)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    folder = args.folder or Path(tempfile.mkdtemp(prefix="mixed-"))
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "replay.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n")
    try:
        check(args, folder.resolve())
    except Exception:
        print("Saved replay", folder)
        raise
    if not args.folder:
        import shutil
        shutil.rmtree(folder)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        generate(Path(sys.argv[-2]), int(sys.argv[-1]))
    else:
        main()
