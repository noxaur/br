# SPDX-License-Identifier: GPL-3.0-or-later
"""Volume socket lowering and lattice sources for the Blender exporter."""
import math


def mie(d):
    """Cycles kernel/closure/volume_util.h, phase_mie_fitted_parameters.
    Adapted from Blender Foundation (2011–2024), Apache-2.0.
    """
    d = max(d, 0.)
    if d <= 0.10000000149011612:  # Cycles compares two single-precision values.
        hg, g = 13.8*d*d, 1.1456*d*math.sin(9.29044*d)
        alpha, weight = 250., .252977 - 312.983*d**4.3
    elif d < 1.5:
        x = math.log(d)
        hg = .862 - .143*x*x
        a = (x-.238604)*(x+1.00667)/(.507522-.15677*x)
        g = .379685*math.cos(1.19692*math.cos(a)+1.37932*x+.0625835)+.344213
        alpha, weight = 250., .146209*math.cos(3.38707*x+2.11193)+.316072+.0778917*x
    elif d < 5:
        x = math.log(d)
        hg = .0604931*math.log(x)+.940256
        g = .500411-.081287/(-2*x+math.tan(x)+1.27551)
        alpha = 7.30354*x+6.31675
        weight = .026914*(x-math.cos(5.68947*(math.log(x)-.0292149)))+.3764
    else:
        hg = math.exp(-.0990567/(d-1.67154))
        g = math.exp(-2.20679/(d+3.91029)-.428934)
        alpha = math.exp(3.62489-8.29288/(d+5.52825))
        weight = math.exp(-.599085/(d-.641583)-.665888)
    return [(hg, 0., 1-weight), (g, alpha, weight)]


class VolumeValues:
    """Mixin for ShaderGraph. Only spatial inputs and volume closures differ."""

    def emit(self, op, *args):
        # Host fields use scalar registers and never enter device shader code.
        if op == "window":
            raise ValueError("volume Window requires a spatial camera projection")
        if op == "clamp" and args[0] in args[1:]:
            if args[1:] == (self.nodes.get(("value", "0")), self.nodes.get(("value", "1"))):
                return args[0]
        if op == "mix":
            for i in range(2):
                if args[0] == self.nodes.get(("value", str(i))):
                    return args[i+1]
        key = (op, *args)
        if key not in self.nodes:
            if len(self.nodes) >= 192:
                raise ValueError("volume graph exceeds 192 nodes")
            self.nodes[key] = "n%d" % len(self.nodes)
        return self.nodes[key]

    def program(self, outputs):
        # Only dependencies of this phase enter the numeric register file.
        required = set(outputs)
        for expr, index in reversed(self.nodes.items()):
            if index in required:
                required.update(expr[1:])
        records, widths, registers = [], {}, 7
        for expr, index in self.nodes.items():
            if index not in required:
                continue
            op, *args = expr
            if registers > 253:
                raise ValueError("volume graph exceeds host register capacity")
            if op in {"x", "y", "z", "position", "combine"}:
                width, cost = (1 if op in {"x", "y", "z"} else 3), 0
            elif op in {"gradient", "checker", "voronoi", "voronoi1", "voronoi4", "voronoi1_w",
                        "voronoi4_w", "fractal", "fractal4", "wave"}:
                width, cost = 1, 3
            elif op == "noise":
                width, cost = 1, 2
            elif op == "value" or op.startswith("int_"):
                width = cost = 1
            elif op in {*self.arithmetic.values(), *self.unary.values(), "mix", "clamp",
                        "less", "greater", "equal", "atan2", "asin"}:
                width = cost = max(widths.get(a, 3) for a in args)
            else:
                width = cost = 3
            registers += cost
            widths[index] = width
            records.append("volume_node %s %s" % (index, " ".join(expr)))
        return records

    def grid(self, name, scalar=False):
        if not self.grids or not name:
            raise ValueError("missing volume grid %r" % name)
        if name not in self.grids:
            raise ValueError("missing volume grid %r (available: %s)" % (name, ", ".join(sorted(self.grids))))
        rgb = self.emit("attribute", self.attribute_slot(name))
        return self.emit("x", rgb) if scalar else rgb

    def lower(self, node, socket, path):
        if node.type == "VOLUME_INFO":
            return self.grid(socket.name.lower(), socket.name != "Color")
        if node.type == "ATTRIBUTE" and node.attribute_type == "GEOMETRY":
            if socket.name == "Alpha":
                raise ValueError("volume attribute alpha is unavailable")
            return self.grid(node.attribute_name, socket.identifier == "Fac")
        if node.type == "LIGHT_PATH":
            flag = {"Is Camera Ray": 1, "Is Shadow Ray": 32, "Is Volume Scatter Ray": 16}.get(socket.identifier)
            if not flag:
                raise ValueError("unsupported volume light path " + socket.name)
            self.ray_flags.add(flag)
            return self.constant(int(self.ray == flag))
        if node.type == "NEW_GEOMETRY" and socket.identifier != "Position":
            raise ValueError("unsupported volume geometry " + socket.name)
        if node.type == "TEX_COORD" and socket.identifier == "UV" and not node.from_instancer:
            # PRIMITIVE_VOLUME has no interpolated surface UV layer.
            return self.constant((0., 0., 0.))
        if node.type == "TEX_COORD" and socket.identifier not in {"Generated", "Object", "Camera", "Window"}:
            raise ValueError("unsupported volume coordinates " + socket.name)
        if node.type in {"BSDF_DIFFUSE", "BSDF_TRANSPARENT", "BSDF_GLOSSY"}:
            raise ValueError("unexpected surface closure in volume")
        return super().lower(node, socket, path)

    def local_position(self, generated):
        if generated and self.ob.type == "MESH":
            # Inside a medium there is no hit triangle to interpolate.
            local = super().local_position(False)
            mesh = self.ob.data
            centered = self.emit("sub", local, self.constant(mesh.texspace_location))
            relative = self.emit("div", centered, self.constant(mesh.texspace_size))
            return self.emit("add", self.emit("mul", relative, self.constant(.5)), self.constant(.5))
        if generated and self.grids:
            local = super().local_position(False)
            lo, hi = self.ob.bound_box[0], self.ob.bound_box[6]
            return self.emit("div", self.emit("sub", local, self.constant(lo)),
                             self.constant(tuple(b-a for a, b in zip(lo, hi))))
        return super().local_position(generated)

    def volume(self, socket, scale, grids, ray=0):
        self.grids, self.ray, self.ray_flags = grids, ray, set()
        self.remaining = 4096
        val, op = self.constant, self.emit
        zero = val((0.,)*3)
        phases = {}
        absorption = source = zero

        def add(a, b):
            return b if a == zero else op("add", a, b)

        def mul(a, b):
            return a if b is None else op("mul", a, b)

        def positive(a):
            return op("max", a, val(0.))

        def phase(g, alpha, scatter, parameters=()):
            key = (min(.999, max(-.999, g)), alpha, parameters)
            if not (math.isfinite(g) and 0 <= alpha <= 1e6):
                raise ValueError("invalid volume phase")
            phases[key] = add(phases.get(key, zero), scatter)

        stack = [(socket, (), val(scale) if scale != 1 else None)]
        for _ in range(4096):
            if not stack:
                break
            target, path, weight = stack.pop()
            if not target.is_linked:
                continue
            link = self.link(target)
            n, out = link.from_node, link.from_socket
            inputs = n.inputs

            def read(key):
                return self.input(inputs[key], path)

            def fixed(key):
                if not inputs[key].is_linked:
                    return float(inputs[key].default_value)
                try:
                    return float(self.uniform().input(inputs[key], path)[0])
                except ValueError as e:
                    raise ValueError("spatial phase parameter " + key) from e

            def enabled(key):
                return inputs[key].is_linked or inputs[key].default_value > 0

            if out.type != "SHADER":
                rgb = self.output(out, path)
                if out.type in {"VALUE", "INT"}:
                    rgb = op("combine", rgb, rgb, rgb)
                source = add(source, mul(rgb, weight))
            elif n.type == "GROUP":
                if not n.node_tree or len(path) >= 32:
                    raise ValueError("invalid volume group")
                branch = [s for node in n.node_tree.nodes if node.type == "GROUP_OUTPUT" and node.is_active_output
                          for s in node.inputs if s.identifier == out.identifier]
                if len(branch) != 1:
                    raise ValueError("missing volume group output")
                stack.append((branch[0], path+(n,), weight))
            elif n.type == "GROUP_INPUT" and path:
                branch = next((s for s in path[-1].inputs if s.identifier == out.identifier), None)
                if branch is None:
                    raise ValueError("missing volume group input")
                stack.append((branch, path[:-1], weight))
            elif n.type == "REROUTE":
                stack.append((inputs[0], path, weight))
            elif n.type == "ADD_SHADER":
                stack.extend((s, path, weight) for s in inputs)
            elif n.type == "MIX_SHADER":
                factor = self.saturate(read(0))
                stack.extend(((inputs[1], path, mul(op("sub", val(1), factor), weight)),
                              (inputs[2], path, mul(factor, weight))))
            elif n.type == "EMISSION":
                source = add(source, mul(mul(read("Color"), positive(read("Strength"))), weight))
            elif n.type == "SCRIPT" and self.script_kind(n) == "isotropic":
                phase(0., 0., mul(val((1., 1., 1.)), weight))
            elif n.type == "PRINCIPLED_VOLUME":
                density = positive(read("Density"))
                color = read("Color")
                if grids:
                    for field in ("Density", "Color"):
                        name = inputs[field+" Attribute"].default_value
                        if name:
                            if field == "Density":
                                density = mul(density, positive(self.grid(name, True)))
                            else:
                                color = mul(color, self.grid(name))
                density = mul(density, weight)
                phase(fixed("Anisotropy"), 0., mul(color, density))
                a = positive(op("sub", val(1), color))
                b = positive(op("sub", val(1), op("sqrt", read("Absorption Color"))))
                absorption = add(absorption, mul(mul(a, b), density))
                if enabled("Emission Strength"):
                    source = add(source, mul(mul(read("Emission Color"), positive(read("Emission Strength"))), weight))
                if enabled("Blackbody Intensity"):
                    temp = read("Temperature")
                    name = inputs["Temperature Attribute"].default_value
                    if name and grids:
                        temp = mul(temp, positive(self.grid(name, True)))
                    temp = positive(temp)
                    square = mul(temp, temp)
                    intensity = positive(read("Blackbody Intensity"))
                    energy = op("mix", intensity, val(1), mul(square, square))
                    energy = mul(energy, val(5.670373e-14/math.pi))
                    rgb = mul(op("blackbody", "0", temp), read("Blackbody Tint"))
                    source = add(source, mul(mul(rgb, energy), weight))
            elif n.type in {"VOLUME_SCATTER", "VOLUME_ABSORPTION", "VOLUME_COEFFICIENTS"}:
                if n.type == "VOLUME_COEFFICIENTS":
                    absorption = add(absorption, mul(read("Absorption Coefficients"), weight))
                    source = add(source, mul(read("Emission Coefficients"), weight))
                    scatter = mul(read("Scatter Coefficients"), weight)
                else:
                    density = mul(positive(read("Density")), weight)
                    if n.type == "VOLUME_ABSORPTION":
                        absorption = add(absorption, mul(positive(op("sub", val(1), read("Color"))), density))
                        continue
                    scatter = mul(read("Color"), density)
                if n.phase == "RAYLEIGH":
                    phase(0., 1., scatter)
                elif n.phase == "MIE":
                    if inputs["Diameter"].is_linked:
                        diameter = read("Diameter")
                        for component in ("mie_hg", "mie_draine"):
                            phase(0., 0., scatter, (component, diameter))
                    else:
                        for g, alpha, share in mie(fixed("Diameter")):
                            phase(g, alpha, mul(scatter, val(share)))
                elif n.phase == "FOURNIER_FORAND":
                    phase(0., 0., scatter, ("fournier_forand", read("IOR"), read("Backscatter")))
                elif n.phase in {"HENYEY_GREENSTEIN", "DRAINE"}:
                    g = fixed("Anisotropy")
                    if n.phase == "DRAINE" and inputs["Alpha"].is_linked:
                        # Normalized Draine is affine in alpha/(1+alpha*E[mu^2]).
                        # Two endpoint lobes span the whole admissible interval.
                        moment = (1 + 2*min(.999, abs(g))**2)/3
                        a = op("min", positive(read("Alpha")), val(1e6))
                        share = op("div", mul(a, val(moment+1e-6)), op("add", val(1), mul(a, val(moment))))
                        phase(g, 1e6, mul(scatter, share))
                        phase(g, 0., mul(scatter, op("sub", val(1), share)))
                    else:
                        phase(g, fixed("Alpha") if n.phase == "DRAINE" else 0., scatter)
                else:
                    raise ValueError("unsupported volume phase " + n.phase)
            else:
                raise ValueError("unsupported volume closure " + n.name)
        else:
            raise ValueError("volume graph exceeds 4096 expanded closures")
        if self.uv_layer is not None or any(name not in grids for name in self.attributes):
            raise ValueError("unavailable surface attribute in volume")
        # Separate lobes share a boundary. Only one carries absorption and emission.
        result = []
        for (g, alpha, params), scatter in (phases or {(0., 0., ()): zero}).items():
            result.append((g, alpha, scatter, absorption, source, params))
            absorption = source = zero
        return result


def complete_source_domain(socket, shape, samples, channels):
    """A constant Principled source persists between active regions of a grid.
    Retain a one-cell vacuum margin around the referenced grid bounds.
    """
    node = socket.links[0].from_node
    if node.type != "PRINCIPLED_VOLUME":
        return
    strength = node.inputs["Emission Strength"]
    if strength.is_linked or strength.default_value <= 0:
        return
    nx, ny, nz = shape
    if (nx-2)*(ny-2)*(nz-2) > 4194304:
        raise ValueError("constant volume emission exceeds supported grid domain")
    empty = [(0.,)*3]*channels
    for z in range(1, nz-1):
        for y in range(1, ny-1):
            for x in range(1, nx-1):
                samples.setdefault(x+nx*(y+ny*z), empty)


def vdb_grids(ob):
    """Blender resolves sequence start, offset, frame duration and sequence mode."""
    try:
        import openvdb
    except ImportError as e:
        raise ValueError("Blender Python lacks the openvdb module") from e
    if ob.modifiers:
        raise ValueError("evaluated modifier grids are unavailable through Blender RNA")
    try:
        volume = ob.data
        volume.grids.load()
        path = volume.grids.frame_filepath
        if not path:
            raise ValueError(volume.grids.error_message or "missing OpenVDB frame")
        return {grid.name: grid for grid in openvdb.readAll(path)[0]}
    except Exception as e:
        raise ValueError("cannot read OpenVDB frame (%s)" % e) from e


def aligned_grids(grids, names, clipping):
    """Sample independent affine grids in the last referenced grid's index space."""
    import itertools
    result = {}
    target = grids[names[-1]].transform
    for name in names:
        grid = grids[name]
        if not grid.transform.isLinear or not target.isLinear:
            raise ValueError("nonlinear VDB transform on " + name)
        if grid.valueTypeName not in {"float", "vec3s"} or grid.background not in (0., (0.,0.,0.)):
            raise ValueError("expected zero-background float or vec3s grid " + name)
        if grid.activeVoxelCount() > 4194304:
            raise ValueError("VDB exceeds 4194304 active voxels")
        if clipping:
            grid = grid.deepCopy()
            for tile in grid.iterOnValues():
                rgb = tile.value if isinstance(tile.value, tuple) else (tile.value,)
                if name == "density" and min(rgb) < 0:
                    raise ValueError("negative density in grid " + name)
                if max(map(abs, rgb)) <= clipping:
                    tile.active = False
                    tile.value = grid.background
        result[name] = grid
        if all(grid.transform.indexToWorld(p) == target.indexToWorld(p)
                for p in ((0,0,0), (1,0,0), (0,1,0), (0,0,1))):
            continue
        output = type(grid)()
        output.name, output.transform = name, target
        result[name] = output
        if not grid.activeVoxelCount():
            continue
        source, dest = grid.getConstAccessor(), output.getAccessor()
        corners = itertools.product(*[(a-1, b+1) for a,b in zip(*grid.evalActiveVoxelBoundingBox())])
        bounds = [target.worldToIndex(grid.transform.indexToWorld(p)) for p in corners]
        axes = [range(math.floor(min(axis)), math.ceil(max(axis))+1) for axis in zip(*bounds)]
        if max(map(len, axes)) > 1024 or math.prod(map(len, axes)) > 4194304:
            raise ValueError("resampled VDB exceeds supported grid domain")
        for p in itertools.product(*axes):
            q = grid.transform.worldToIndex(target.indexToWorld(p))
            lo = tuple(map(math.floor, q))
            value, active = [0.,0.,0.], False
            for delta in itertools.product((0,1), repeat=3):
                coord = tuple(a+b for a,b in zip(lo, delta))
                w = math.prod(1-abs(a-b) for a,b in zip(coord,q))
                if w <= 1e-7 or not source.isValueOn(coord):
                    continue
                active = True
                v = source.getValue(coord)
                for i in range(3):
                    value[i] += w*(v[i] if isinstance(v, tuple) else v)
            if active:
                dest.setValueOn(p, tuple(value) if grid.valueTypeName=="vec3s" else value[0])
    return result


def boundary_faces(grids, pad, march):
    """Cycles volume.cpp uses padded active bounds, or exposed clipped 8³ leaves."""
    from itertools import product
    from mathutils import Vector
    leaves = set()
    lo, hi = [math.inf]*3, [-math.inf]*3
    for grid in grids.values():
        if not grid.activeVoxelCount():
            continue
        a,b = grid.evalActiveVoxelBoundingBox()
        lo = [min(x,y-pad) for x,y in zip(lo,a)]
        hi = [max(x,y+pad+int(march)) for x,y in zip(hi,b)]
        if march:
            for tile in grid.citerOnValues():
                leaves.update(product(*(range((x-pad)//8,(y+pad)//8+1) for x,y in zip(tile.min,tile.max))))
    if not march:
        leaves.add((0,0,0))
    transform = next(iter(grids.values())).transform
    for leaf in sorted(leaves):
        lower = [max(a,8*i) for a,i in zip(lo,leaf)] if march else lo
        upper = [min(b,8*i+8) for b,i in zip(hi,leaf)] if march else hi
        for axis in range(3):
            for side in (-1,1):
                neighbor = list(leaf)
                neighbor[axis] += side
                if tuple(neighbor) in leaves:
                    continue
                p = list(lower)
                if side>0:
                    p[axis] = upper[axis]
                face = []
                for u,v in ((0,0),(1,0),(1,1),(0,1)):
                    q = list(p)
                    for k,on in ((1,u),(2,v)):
                        if on:
                            q[(axis+k)%3] = upper[(axis+k)%3]
                    face.append(Vector(transform.indexToWorld(q)))
                if side<0:
                    face.reverse()
                yield face


def sparse_samples(grids, names, active=None):
    """Union of active coordinates, with a zero border for interpolation."""
    from mathutils import Matrix, Vector
    if not names:
        raise ValueError("volume shader does not reference any grid")
    selected = [grids[name] for name in names]
    first = selected[0]
    if any(g.activeVoxelCount() > 4194304 for g in selected):
        raise ValueError("VDB exceeds 4194304 active voxels")
    bounds = [g.evalActiveVoxelBoundingBox() for g in selected if g.activeVoxelCount()]
    if not bounds:
        return None
    lo = [min(a[i] for a, b in bounds)-1 for i in range(3)]
    hi = [max(b[i] for a, b in bounds)+1 for i in range(3)]
    shape = [b-a+1 for a, b in zip(lo, hi)]
    if max(shape) > 1024:
        raise ValueError("VDB exceeds 1024 samples per axis")

    def matrix(grid):
        if not grid.transform.isLinear:
            raise ValueError("nonlinear VDB transform on " + grid.name)
        point = lambda p: Vector(grid.transform.indexToWorld(p))
        origin = point(lo)
        axes = [point([x+int(i == j) for j, x in enumerate(lo)])-origin for i in range(3)]
        result = Matrix(axes).transposed().to_4x4()
        result.translation = origin
        if not result.determinant():
            raise ValueError("singular VDB transform")
        return result

    transform = matrix(first)
    nx, ny, nz = shape
    samples = {}
    for j, grid in enumerate(selected):
        if grid.valueTypeName not in {"float", "vec3s"} or grid.background not in (0., (0., 0., 0.)):
            raise ValueError("expected zero-background float or vec3s grid " + grid.name)
        if matrix(grid) != transform:
            raise ValueError("mismatched VDB index transforms for %s and %s" % (first.name, grid.name))
        for tile in grid.citerOnValues():
            rgb = tile.value if isinstance(tile.value, tuple) else (tile.value,)*3
            if not all(math.isfinite(v) and abs(v) <= 1e12 for v in rgb):
                raise ValueError("invalid sample in grid " + grid.name)
            if grid.name == "density" and min(rgb) < 0:
                raise ValueError("negative density in grid " + grid.name)
            xs, ys, zs = [range(a-l, b-l+1) for a, b, l in zip(tile.min, tile.max, lo)]
            for z in zs:
                for y in ys:
                    for x in xs:
                        index = x+nx*(y+ny*z)
                        if index not in samples:
                            if len(samples) >= 4194304:
                                raise ValueError("too many active VDB sites")
                            samples[index] = [(0.,)*3]*len(names)
                        samples[index][j] = rgb
                        if active is not None:
                            active[index] = active.get(index, 0) | (1 << j)
    return shape, transform, samples


def fluid_grids(ob, domain, names):
    """Read evaluated Mantaflow arrays in X-fastest order at voxel centers."""
    import numpy as np
    from mathutils import Matrix, Vector
    dims = tuple(domain.domain_resolution)
    size = math.prod(dims)
    if not size or size > 4194304 or max(dims) > 1022:
        raise ValueError("missing or oversized evaluated fluid cache")
    arrays = []
    for name in names:
        data = getattr(domain, name+"_grid", None)
        if data is None or len(data) not in (size, 4*size):
            raise ValueError("missing evaluated fluid grid " + name)
        values = np.asarray(data[:], dtype=np.float32).reshape(size, -1)
        if values.shape[1] == 4:
            values = np.divide(values[:, :3], values[:, 3:], out=np.zeros_like(values[:, :3]), where=values[:, 3:] > 0)
        if not np.isfinite(values).all():
            raise ValueError("invalid evaluated fluid grid " + name)
        arrays.append(np.broadcast_to(values, (size, 3)))
    if not arrays:
        raise ValueError("fluid shader does not reference a grid")
    scale = Vector([2*s/n for s, n in zip(ob.data.texspace_size, dims)])
    transform = Matrix.Diagonal(scale).to_4x4()
    transform.translation = ob.data.texspace_location - ob.data.texspace_size - scale*.5
    nx, ny, nz = dims
    def index(i):
        return (i%nx+1)+(nx+2)*((i//nx%ny+1)+(ny+2)*(i//(nx*ny)+1))
    present = np.flatnonzero(np.any(np.concatenate(arrays, axis=1), axis=1))
    return [n+2 for n in dims], transform, {index(i): [a[i] for a in arrays] for i in present}


def grid_probes(scene, cleanup):
    """Expose evaluated grids which have no backing file through Grid to Points.

    Keep active tile extents and integer coordinates. No changes to the source
    modifier stack, and the temporary objects are excluded from scene export.
    """
    import bpy
    if not any(ob.modifiers and not ob.hide_render for ob in scene.objects):
        return {}
    dg = bpy.context.evaluated_depsgraph_get()
    layouts = {}
    # A Geometry Set may hold both a mesh and a volume. evaluated_get()
    # returns only the primary component, while instances expose both.
    for inst in dg.object_instances:
        evaluated = inst.object
        if evaluated.type != "VOLUME" or not evaluated.modifiers:
            continue
        volume = evaluated.data
        volume.grids.load()
        layouts[evaluated.original] = [(g.name, g.data_type) for g in volume.grids]
    result = {}
    for ob, layout in layouts.items():
        for name, dtype in layout:
            if dtype not in {"FLOAT", "VECTOR_FLOAT"}:
                continue
            mesh = bpy.data.meshes.new("br grid samples")
            cleanup.callback(bpy.data.meshes.remove, mesh)
            tree = bpy.data.node_groups.new("br grid samples", "GeometryNodeTree")
            cleanup.callback(bpy.data.node_groups.remove, tree)
            probe = bpy.data.objects.new("br grid samples", mesh)
            cleanup.callback(bpy.data.objects.remove, probe, do_unlink=True)
            scene.collection.objects.link(probe)
            tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
            probe.modifiers.new("br grid samples", "NODES").node_group = tree
            node = tree.nodes.new
            link = tree.links.new
            info = node("GeometryNodeObjectInfo")
            info.inputs["Object"].default_value = ob
            grid = node("GeometryNodeGetNamedGrid")
            points = node("GeometryNodeGridToPoints")
            grid.data_type = points.data_type = "FLOAT" if dtype == "FLOAT" else "FLOAT_VECTOR"
            grid.inputs["Name"].default_value = name
            link(info.outputs["Geometry"], grid.inputs["Volume"])
            link(grid.outputs["Grid"], points.inputs["Grid"])
            prev = points.outputs["Points"]
            for key in ("Value", "X", "Y", "Z", "Extent"):
                store = node("GeometryNodeStoreNamedAttribute")
                store.data_type = grid.data_type if key == "Value" else "INT"
                store.inputs["Name"].default_value = key
                link(points.outputs[key], store.inputs["Value"])
                link(prev, store.inputs["Geometry"])
                prev = store.outputs[0]
            vertices = node("GeometryNodePointsToVertices")
            link(prev, vertices.inputs[0])
            link(vertices.outputs[0], node("NodeGroupOutput").inputs[0])
            result[probe] = (ob, name)
    return result


def evaluated_grids(ob, probes, dg):
    import openvdb
    result = {}
    ob.data.grids.load()
    for probe, (source, name) in probes.items():
        if source != ob.original:
            continue
        grid = ob.data.grids.get(name)
        if not grid:
            raise ValueError("missing evaluated volume grid " + name)
        mesh = probe.evaluated_get(dg).data
        if len(mesh.vertices) > 4194304:
            raise ValueError("oversized evaluated volume grid " + name)
        vector = grid.data_type == "VECTOR_FLOAT"
        out = openvdb.Vec3SGrid() if vector else openvdb.FloatGrid()
        out.name = name
        out.transform = openvdb.createLinearTransform([list(row) for row in grid.matrix_object.transposed()])
        if mesh.vertices:
            attrs = [mesh.attributes[k].data for k in ("X", "Y", "Z", "Extent", "Value")]
            for x, y, z, extent, value in zip(*attrs):
                lo = (x.value, y.value, z.value)
                hi = tuple(a+extent.value-1 for a in lo)
                out.fill(lo, hi, tuple(value.vector) if vector else value.value)
        result[name] = out
    if not result:
        raise ValueError("no readable evaluated volume grids")
    return result
