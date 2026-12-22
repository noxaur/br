# SPDX-License-Identifier: GPL-3.0-or-later
"""Closed OSL grammar for single-closure shader adapters.

No external sources, stored OSO, general preprocessor, expressions, or calls
outside the table. The reference compiler receives only our own literals.
"""
import re

NORMAL = "normal Normal = N"
ROUGH = "float Roughness = 0.5"
IOR = "float IOR = 1.5"
# The default of a float input is overridden by the actual Blender socket.
CLOSURES = {
    "microfacet": (('string Distribution = "ggx"', NORMAL, "normal Tangent = normalize(dPdu)",
                    "float AlphaX = 0.0", "float AlphaY = 0.0", IOR, "int Refract = 0"),
                   "microfacet(Distribution, Normal, Tangent, AlphaX, AlphaY, IOR, Refract)"),
    "diffuse": ((NORMAL,), "diffuse(Normal)"),
    "oren_nayar": ((NORMAL, ROUGH), "oren_nayar(Normal, Roughness)"),
    "reflection": ((NORMAL,), "reflection(Normal)"),
    "refraction": ((IOR, NORMAL), "refraction(Normal, IOR)"),
    "transparent": ((), "transparent()"),
    "translucent": ((NORMAL,), "translucent(Normal)"),
    "isotropic": ((), "henyey_greenstein(0.0)"),
}


def definition(kind):
    inputs, call = CLOSURES[kind]
    output = "Volume" if kind == "isotropic" else "BSDF"
    args = ", ".join((*inputs, "output closure color " + output + " = 0"))
    return f'#include "stdcycles.h"\nshader br_{kind}({args}) {{ {output} = {call}; }}'


def signature(source):
    # Bound the input before scanning comments. Match whole tokens so a
    # comment cannot join two parts of an identifier into an allowed one.
    if len(source) > 8192:
        raise ValueError("OSL adapter too large")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S).strip()
    source = re.sub(r'^#include[ \t]+"stdcycles.h"[ \t]*\r?\n', '', source).strip()
    match = re.fullmatch(r"shader\s+[A-Za-z_]\w*\s*(\(.*)", source, re.S | re.ASCII)
    if not match:
        raise ValueError("unsupported OSL declaration")
    return re.findall(r"\d+\.\d+|\w+|[^\s\w]", match[1])


def recognize(node):
    if node.mode != "INTERNAL" or not node.script:
        raise ValueError("external OSL disabled")
    tokens = signature(node.script.as_string())
    for kind, (params, _) in CLOSURES.items():
        if tokens != signature(definition(kind)):
            continue
        sockets = {"normal": "VECTOR", "float": "VALUE", "int": "INT", "string": "STRING"}
        expected = [(p.split()[1], sockets[p.split()[0]]) for p in params]
        output = "Volume" if kind == "isotropic" else "BSDF"
        if (sorted((s.name, s.type) for s in node.inputs) == sorted(expected)
                and [(s.name, s.type) for s in node.outputs] == [(output, "SHADER")]):
            if kind == "microfacet":
                fixed = ("Distribution", "Refract", "AlphaX", "AlphaY")
                if any(node.inputs[name].is_linked for name in fixed):
                    raise ValueError("dynamic OSL microfacet parameters")
                dist, mode, ax, ay = (node.inputs[name].default_value for name in fixed)
                if dist not in {"ggx", "beckmann"} or mode not in {0, 1, 2} or ax != ay or not 0 <= ax <= 1:
                    raise ValueError("unsupported OSL microfacet distribution, mode or anisotropy")
            return kind
    raise ValueError("OSL outside the single-closure subset")


def prepare_reference(nodes):
    """Discard embedded bytecode even if it claims to match the text."""
    import bpy
    from cycles import osl

    adapters = [(node, recognize(node)) for node in nodes]
    for node, kind in adapters:
        trusted = bpy.data.texts.new("br_reference.osl")
        trusted.write(definition(kind))
        node.use_auto_update = False
        node.bytecode = node.bytecode_hash = ""
        node.script = trusted
        from pathlib import Path
        ok, path, bytecode, digest = osl.update_internal_script(lambda _level, msg: print(msg), trusted)
        if path:
            Path(path).unlink(missing_ok=True)
        if not ok or not bytecode:
            raise ValueError("reference OSL compiler unavailable")
        node.bytecode, node.bytecode_hash = bytecode, digest
    return [kind for _, kind in adapters]


def cube_cross(scale):
    # A four-by-three horizontal cross. Build the trusted reference from
    # signed axis permutations, with no source or identifiers from the file.
    source = """shader br_cross(output point position=0.0, output vector direction=0.0,
                                 output color throughput=1.0) {
        vector st = camera_shader_raster_position() * vector(4,3,0) * SCALE;
        float s = fmod(st.x,1.0)-0.5;
        float t = fmod(st.y,1.0)-0.5;
        int s_face = int(floor(st.x));
        int t_face = int(floor(st.y));
    """.replace("SCALE", scale)
    faces = [(0, 1, "-0.5,t,s"), (1, 1, "s,t,0.5"), (2, 1, "0.5,t,-s"),
             (3, 1, "-s,t,-0.5"), (1, 2, "s,0.5,-t"), (1, 0, "s,-0.5,t")]
    for x, y, vector in faces:
        source += (f"if (s_face=={x} && t_face=={y}) {{"
                   f"direction=normalize(vector({vector})); }} else ")
    return source + "{ throughput=color(0.0); } }"


def camera_model(camera, aspect):
    if camera.custom_mode == "INTERNAL" and camera.custom_shader and not camera.dof.use_dof:
        tokens = signature(camera.custom_shader.as_string())
        pattern = signature(cube_cross("SCALE"))
        index = pattern.index("SCALE")
        if len(tokens) == len(pattern) and tokens[:index] == pattern[:index] and tokens[index+1:] == pattern[index+1:]:
            scale = float(tokens[index])
            if not 0 < scale <= 1000:
                raise ValueError("invalid cubemap scale")
            return {"cross": scale}
    return perspective(camera, aspect)


def perspective(camera, aspect):
    """Reduce straight-line raster arithmetic to an affine pinhole camera.

    A scalar is (bias, du, dv). Only linear expressions and constant
    divisors are allowed. No code object is ever compiled or evaluated.
    """
    import ast
    import math

    if (camera.custom_mode != "INTERNAL" or not camera.custom_shader or camera.shift_x
            or camera.shift_y or camera.dof.use_dof or aspect <= 0):
        raise ValueError("unsupported custom camera configuration")
    text = camera.custom_shader.as_string()
    if len(text) > 8192:
        raise ValueError("custom camera program too large")
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
    match = re.fullmatch(r"\s*shader\s+\w+\s*\(([^()]*)\)\s*\{([^{}]*)\}\s*", text)
    if not match:
        raise ValueError("unsupported custom camera declaration")
    variables = {}
    outputs = set()
    for parameter in match[1].split(","):
        typ, sep, default = parameter.partition("=")
        words = typ.split()
        if not sep:
            raise ValueError("expected a camera parameter initializer")
        if words in (["output", "point", "position"], ["output", "vector", "direction"],
                     ["output", "color", "throughput"]):
            if float(default) != float(words[-1] == "throughput"):
                raise ValueError("unsupported custom camera defaults")
            outputs.add(words[-1])
        elif len(words) == 2 and words[0] == "float" and words[1].isidentifier():
            variables[words[1]] = [(float(camera.cycles_custom.get(words[1], float(default))), 0., 0.)]
        else:
            raise ValueError("unsupported custom camera parameter")
    if outputs != {"position", "direction", "throughput"}:
        raise ValueError("incomplete custom camera outputs")
    sensor = camera.sensor_height if camera.sensor_fit == "VERTICAL" else camera.sensor_width
    if camera.sensor_fit == "VERTICAL" or (camera.sensor_fit == "AUTO" and aspect < 1):
        sensor *= aspect

    def combine(a, b, op):
        result = []
        size = max(len(a), len(b))
        for x, y in zip(a * (size // len(a)), b * (size // len(b))):
            if isinstance(op, (ast.Add, ast.Sub)):
                sign = -1 if isinstance(op, ast.Sub) else 1
                result.append(tuple(i + sign*j for i, j in zip(x, y)))
            elif isinstance(op, ast.Mult) and not any(x[1:]):
                result.append(tuple(x[0]*v for v in y))
            elif isinstance(op, (ast.Mult, ast.Div)) and not any(y[1:]):
                factor = y[0] if isinstance(op, ast.Mult) else 1 / y[0]
                result.append(tuple(factor*v for v in x))
            else:
                raise ValueError("nonlinear camera expression")
        return result

    def lower(expr):
        if isinstance(expr, ast.Constant) and type(expr.value) in {float, int}:
            return [(float(expr.value), 0., 0.)]
        if isinstance(expr, ast.Name) and expr.id in variables and expr.id != "direction":
            return variables[expr.id]
        if isinstance(expr, ast.BinOp):
            return combine(lower(expr.left), lower(expr.right), expr.op)
        if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant) and expr.slice.value in (0, 1, 2):
            return [lower(expr.value)[expr.slice.value]]
        if isinstance(expr, ast.Attribute) and expr.attr in ("x", "y", "z"):
            return [lower(expr.value)["xyz".index(expr.attr)]]
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.keywords:
            if expr.func.id == "camera_shader_raster_position" and not expr.args:
                return [(0., 1., 0.), (0., 0., 1.), (0., 0., 0.)]
            if expr.func.id in {"point", "vector"} and len(expr.args) in (1, 3):
                values = [lower(arg) for arg in expr.args]
                if all(len(v) == 1 for v in values):
                    return [v[0] for v in values] * (3 // len(values))
        raise ValueError("unsupported camera expression")

    variables["position"] = [(0., 0., 0.)] * 3
    for line in match[2].split(";"):
        line = line.strip()
        if not line or re.fullmatch(r"vector\s+\w+", line):
            continue
        attr = re.fullmatch(r'getattribute\(\s*"cam:sensor_size"\s*,\s*(\w+)\s*\)', line)
        if attr and attr[1] not in outputs:
            variables[attr[1]] = [(sensor, 0., 0.), (sensor/aspect, 0., 0.), (0., 0., 0.)]
            continue
        assignment = re.fullmatch(r"(?:(?:float|vector|point)\s+)?(\w+)\s*(\*?=)\s*(.+)", line, re.S)
        if not assignment or assignment[1] == "throughput":
            raise ValueError("unsupported camera statement")
        name, op, rhs = assignment.groups()
        expr = ast.parse(rhs, mode="eval").body
        if name == "direction":
            if op != "=" or name in variables:
                raise ValueError("expected one camera direction")
            if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                    and expr.func.id == "normalize" and len(expr.args) == 1 and not expr.keywords):
                raise ValueError("expected normalized camera direction")
            expr = expr.args[0]
        value = lower(expr)
        variables[name] = combine(variables[name], value, ast.Mult()) if op == "*=" else value
    x, y, z = variables["direction"]
    origin = variables["position"]
    if (len(origin) != 3 or any(any(v[1:]) for v in origin) or origin[0][0] or origin[1][0]
            or x[2] or y[1] or any(z[1:]) or min(x[1], y[2], z[0]) <= 0
            or not math.isclose(x[1], aspect*y[2], rel_tol=1e-6)
            or not math.isclose(x[0], -.5*x[1]) or not math.isclose(y[0], -.5*y[2])):
        raise ValueError("camera is outside the centred perspective subset")
    model = (x[1]/z[0], y[2]/z[0], origin[2][0])
    if not all(math.isfinite(v) and abs(v) < 1e6 for v in model):
        raise ValueError("invalid custom camera parameters")
    return model


def reference_camera(camera, model):
    """Only trusted camera source and finite numeric literals reach OSL."""
    import bpy
    from cycles import osl
    from pathlib import Path
    text = bpy.data.texts.new("br_camera.osl")
    if isinstance(model, dict):
        text.write('#include "stdcycles.h"\n' + cube_cross(repr(model["cross"])))
    else:
        width, height, offset = model
        text.write(f"""#include "stdcycles.h"
shader br_perspective(output point position=0, output vector direction=0, output color throughput=1)
{{
    point raster = camera_shader_raster_position();
    position = point(0, 0, {offset:.12g});
    direction = normalize(vector((raster.x - 0.5) * {width:.12g}, (raster.y - 0.5) * {height:.12g}, 1));
}}""")
    camera.custom_shader = text
    camera.custom_bytecode = camera.custom_bytecode_hash = ""
    ok, path, code, digest = osl.update_internal_script(lambda _level, msg: print(msg), text)
    if path:
        Path(path).unlink(missing_ok=True)
    if not ok or not code:
        raise ValueError("reference OSL camera compiler unavailable")
    camera.custom_bytecode, camera.custom_bytecode_hash = code, digest
    camera.update_tag()
