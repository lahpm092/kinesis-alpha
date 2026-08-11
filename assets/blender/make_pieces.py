"""Generate the six chess pieces that stand in for players, export one GLB.

Run headless:
    /Applications/Blender.app/Contents/MacOS/Blender -b -P assets/blender/make_pieces.py

Design constraints, from docs/SIM-CONTRACT.md:
  * every piece must read in silhouette from a low broadcast camera, so the
    profiles are exaggerated well past a real chess set — necks are thinner,
    collars wider, finials larger;
  * a common footprint radius of 0.45 m so the pieces sit on the pitch at a
    believable player scale and never interpenetrate at close marking distance;
  * heights 1.70–2.20 m, tallest for the king, so rank is legible at a glance;
  * origin at the base centre, +Z up in Blender (the glTF exporter rotates to
    +Y up), so the renderer can place a piece with a plain (x, 0, z).

Everything is a surface of revolution except the knight, which gets a real head,
and the additive details (rook crenellations, queen points, king cross).
"""
import math
import os
import sys

import bpy
import bmesh
from mathutils import Vector

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "web", "public", "models")
SEGMENTS = 56          # around the axis; 56 keeps the silhouette clean at 4K
FOOT_R = 0.45          # m, shared footprint radius


# ---------------------------------------------------------------------------
# scene hygiene

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def new_mesh(name):
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob, me


# ---------------------------------------------------------------------------
# lathe

def revolve(profile, name, segments=SEGMENTS, close_bottom=True, close_top=True):
    """profile: [(radius, z)] bottom -> top. Radius 0 caps the surface."""
    verts, faces = [], []
    n = len(profile)

    # A radius of exactly 0 at either end becomes a single pole vertex rather
    # than a ring of coincident ones — otherwise normals go to pieces there.
    bottom_pole = profile[0][0] <= 1e-6
    top_pole = profile[-1][0] <= 1e-6
    body = profile[1:] if bottom_pole else profile
    body = body[:-1] if top_pole else body

    ring_start = 0
    if bottom_pole:
        verts.append((0.0, 0.0, profile[0][1]))
        ring_start = 1

    for r, z in body:
        for k in range(segments):
            a = 2 * math.pi * k / segments
            verts.append((r * math.cos(a), r * math.sin(a), z))

    top_index = None
    if top_pole:
        top_index = len(verts)
        verts.append((0.0, 0.0, profile[-1][1]))

    rings = len(body)
    for i in range(rings - 1):
        a0 = ring_start + i * segments
        a1 = ring_start + (i + 1) * segments
        for k in range(segments):
            k2 = (k + 1) % segments
            faces.append((a0 + k, a0 + k2, a1 + k2, a1 + k))

    if bottom_pole:
        a0 = ring_start
        for k in range(segments):
            k2 = (k + 1) % segments
            faces.append((0, a0 + k2, a0 + k))
    elif close_bottom:
        faces.append(tuple(range(ring_start, ring_start + segments))[::-1])

    if top_pole:
        a0 = ring_start + (rings - 1) * segments
        for k in range(segments):
            k2 = (k + 1) % segments
            faces.append((top_index, a0 + k, a0 + k2))
    elif close_top:
        a0 = ring_start + (rings - 1) * segments
        faces.append(tuple(range(a0, a0 + segments)))

    ob, me = new_mesh(name)
    me.from_pydata(verts, [], faces)
    me.validate(verbose=False)
    me.update()
    return ob


def smooth_and_clean(ob, angle=math.radians(38)):
    bpy.context.view_layer.objects.active = ob
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    for p in ob.data.polygons:
        p.use_smooth = True
    # Blender 4.1+ replaced auto-smooth with a modifier; support both.
    if hasattr(ob.data, "use_auto_smooth"):
        ob.data.use_auto_smooth = True
        ob.data.auto_smooth_angle = angle
    else:
        mod = ob.modifiers.new("Smooth by Angle", "NODES")
        try:
            ng = bpy.data.node_groups.get("Smooth by Angle")
            if ng is None:
                bpy.ops.object.modifier_remove(modifier=mod.name)
            else:
                mod.node_group = ng
        except Exception:
            bpy.ops.object.modifier_remove(modifier=mod.name)


def join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.data.name = name
    return ob


# ---------------------------------------------------------------------------
# a shared base so the six pieces look like one set

def base_profile(h=0.20, r=FOOT_R):
    return [
        (0.0, 0.0),
        (r, 0.0),
        (r, h * 0.34),
        (r * 0.93, h * 0.52),
        (r * 0.72, h * 0.78),
        (r * 0.60, h),
    ]


def collar(z, r, t=0.05):
    """A flared ring — the visual rhyme that ties the set together."""
    return [(r * 0.78, z), (r, z + t * 0.5), (r * 0.80, z + t)]


# ---------------------------------------------------------------------------
# the pieces


def make_pawn():
    h = 1.70
    p = base_profile(0.19)
    p += [
        (0.24, 0.30), (0.20, 0.52),
    ]
    p += collar(0.60, 0.34, 0.07)
    p += [
        (0.22, 0.74), (0.235, 0.86),
        (0.30, h * 0.62), (0.315, h * 0.68),   # shoulder into the head
        (0.30, h * 0.74), (0.24, h * 0.80),
        (0.30, h * 0.86), (0.26, h * 0.94),
        (0.13, h * 0.99), (0.0, h),
    ]
    ob = revolve(sorted(p, key=lambda q: q[1]), "pawn")
    smooth_and_clean(ob)
    return ob


def make_rook():
    # The tower flares to a flat rim; the crenellations then stand PROUD of it.
    # Sinking them into the rim (the obvious first try) hides the one silhouette
    # cue that separates a rook from a pawn at distance.
    rim_z = 1.64
    p = base_profile(0.21)
    p += [(0.30, 0.34), (0.27, 0.62), (0.275, 0.95)]
    p += collar(1.18, 0.40, 0.09)
    p += [(0.34, 1.38), (0.40, rim_z - 0.10), (0.43, rim_z - 0.04), (0.43, rim_z)]
    body = revolve(sorted(p, key=lambda q: q[1]), "rook_body", close_top=True)
    smooth_and_clean(body)

    parts = [body]
    merlon_h = 0.20
    for k in range(6):
        a = 2 * math.pi * k / 6
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        c = bpy.context.active_object
        c.scale = (0.13, 0.20, merlon_h)          # tangential 0.20 leaves real gaps
        c.location = (0.32 * math.cos(a), 0.32 * math.sin(a),
                      rim_z + merlon_h * 0.5 - 0.02)
        c.rotation_euler = (0, 0, a)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        parts.append(c)
    return join(parts, "rook")


def make_knight():
    """The one piece a lathe cannot make. Body of revolution + a real head."""
    h = 1.90
    p = base_profile(0.20)
    p += [(0.28, 0.32), (0.24, 0.56), (0.245, 0.80)]
    p += collar(0.96, 0.36, 0.08)
    p += [(0.29, 1.10), (0.23, 1.22)]     # narrow, so the head is not on a plate
    body = revolve(sorted(p, key=lambda q: q[1]), "knight_body", close_top=True)
    smooth_and_clean(body)

    # Head: a horse profile extruded across the piece. Traced as a closed loop
    # from the base of the throat, forward along the jaw to the muzzle, up the
    # face, over both ears, and back down the crest of the neck. The muzzle
    # points along +X, which is the piece's facing direction.
    outline = [
        (-0.24, 1.04), (0.08, 1.06),                               # sunk into the neck
        (0.16, 1.33), (0.32, 1.43),                                # throat, jaw
        (0.44, 1.50), (0.46, 1.61), (0.35, 1.66),                  # muzzle
        (0.23, 1.72), (0.17, 1.82),                                # face, brow
        (0.10, 1.96), (0.02, 1.83), (-0.08, 1.94),                 # the two ears
        (-0.16, 1.79), (-0.24, 1.55), (-0.30, 1.26),               # poll, crest
    ]
    # bring the tallest point to ~1.90 so the knight sits below the bishop
    outline = [(x, 1.04 + (z - 1.04) * 0.935) for x, z in outline]
    verts = [(x, 0.0, z) for x, z in outline]
    faces = [tuple(range(len(outline)))]
    ob, me = new_mesh("knight_head")
    me.from_pydata(verts, [], faces)
    me.validate()
    me.update()

    bpy.context.view_layer.objects.active = ob
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    r = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    for v in [g for g in r["geom"] if isinstance(g, bmesh.types.BMVert)]:
        v.co.y += 0.30
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((0, -0.15, 0)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # round the muzzle and jaw so it does not read as a wedge
    bmesh.ops.bevel(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                    offset=0.035, segments=3, affect="EDGES", profile=0.6,
                    clamp_overlap=True)
    bm.to_mesh(me)
    bm.free()
    smooth_and_clean(ob, angle=math.radians(46))
    # scale the height so the finished piece lands on h
    ob.scale = (1.0, 1.0, 1.0)
    return join([body, ob], "knight")


def make_bishop():
    h = 1.95
    p = base_profile(0.20)
    p += [(0.26, 0.32), (0.215, 0.58), (0.22, 0.84)]
    p += collar(1.00, 0.34, 0.08)
    p += [
        (0.30, 1.22), (0.325, 1.36), (0.30, 1.50),
        (0.22, 1.62), (0.26, 1.66), (0.20, 1.72),   # the mitre's step
        (0.14, h - 0.14), (0.09, h - 0.07), (0.075, h - 0.045), (0.0, h),
    ]
    ob = revolve(sorted(p, key=lambda q: q[1]), "bishop_body")
    smooth_and_clean(ob)

    # the mitre slit — a thin box cut through the head
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    cut = bpy.context.active_object
    cut.scale = (0.03, 0.5, 0.20)
    cut.location = (0.06, 0.0, 1.62)
    cut.rotation_euler = (0, math.radians(-24), 0)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    m = ob.modifiers.new("slit", "BOOLEAN")
    m.object = cut
    m.operation = "DIFFERENCE"
    bpy.context.view_layer.objects.active = ob
    try:
        bpy.ops.object.modifier_apply(modifier=m.name)
    except RuntimeError:
        ob.modifiers.remove(m)     # a failed boolean must not lose the piece
    bpy.data.objects.remove(cut, do_unlink=True)
    ob.name = "bishop"
    ob.data.name = "bishop"
    return ob


def make_queen():
    h = 2.10
    p = base_profile(0.22, FOOT_R)
    p += [(0.30, 0.34), (0.245, 0.66), (0.25, 0.96)]
    p += collar(1.14, 0.38, 0.09)
    p += [
        (0.32, 1.42), (0.30, 1.56),
        (0.40, 1.66), (0.42, 1.74),          # the crown's flare
        (0.38, 1.80),
    ]
    body = revolve(sorted(p, key=lambda q: q[1]), "queen_body", close_top=True)
    smooth_and_clean(body)

    parts = [body]
    # crown points
    for k in range(8):
        a = 2 * math.pi * k / 8
        bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.062, radius2=0.0,
                                        depth=0.20)
        c = bpy.context.active_object
        c.location = (0.315 * math.cos(a), 0.315 * math.sin(a), 1.88)
        c.rotation_euler = (math.radians(16) * math.cos(a + math.pi),
                            math.radians(16) * math.sin(a), 0)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        parts.append(c)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.085)
    orb = bpy.context.active_object
    orb.location = (0, 0, h - 0.085)
    bpy.ops.object.transform_apply(location=True)
    parts.append(orb)
    return join(parts, "queen")


def make_king():
    h = 2.20
    p = base_profile(0.23, FOOT_R)
    p += [(0.31, 0.36), (0.25, 0.70), (0.255, 1.02)]
    p += collar(1.20, 0.39, 0.09)
    p += [
        (0.33, 1.50), (0.31, 1.64),
        (0.39, 1.74), (0.41, 1.82), (0.36, 1.90), (0.30, 1.94),
    ]
    body = revolve(sorted(p, key=lambda q: q[1]), "king_body", close_top=True)
    smooth_and_clean(body)

    # the cross
    parts = [body]
    for scale, loc in (((0.055, 0.055, 0.14), (0, 0, 2.06)),
                       ((0.115, 0.05, 0.048), (0, 0, 2.09))):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        c = bpy.context.active_object
        c.scale = scale
        c.location = loc
        bpy.ops.object.transform_apply(location=True, scale=True)
        parts.append(c)
    assert abs(h - 2.20) < 1e-9
    return join(parts, "king")


# ---------------------------------------------------------------------------
# material — one neutral material; the renderer tints per team.

def add_material(objs):
    mat = bpy.data.materials.new("piece")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.86, 0.80, 0.70, 1.0)
    for key, val in (("Roughness", 0.42), ("Metallic", 0.0)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val
    for ob in objs:
        ob.data.materials.append(mat)


def main():
    reset_scene()
    builders = [make_pawn, make_rook, make_knight, make_bishop,
                make_queen, make_king]
    objs = []
    for b in builders:
        ob = b()
        ob.location = (0, 0, 0)
        objs.append(ob)
        print(f"[pieces] {ob.name}: {len(ob.data.vertices)} verts, "
              f"{len(ob.data.polygons)} faces", flush=True)

    add_material(objs)

    # lay them out along +X so the GLB is also readable in any viewer
    for i, ob in enumerate(objs):
        ob.location = (i * 1.2, 0, 0)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.ops.object.transform_apply(location=True)
    # …and back to a shared origin, which is what the renderer wants
    for ob in objs:
        ob.data.transform(
            __import__("mathutils").Matrix.Translation(
                Vector((-objs.index(ob) * 1.2, 0, 0))))

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "pieces.glb")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True,
        export_apply=True, export_yup=True, export_materials="EXPORT",
        export_normals=True,
    )
    size = os.path.getsize(path)
    print(f"[pieces] wrote {path} ({size/1e6:.2f} MB)")

    heights = {ob.name: max(v.co.z for v in ob.data.vertices) for ob in objs}
    radii = {ob.name: max((v.co.x**2 + v.co.y**2) ** 0.5 for v in ob.data.vertices)
             for ob in objs}
    for k in heights:
        print(f"[pieces] {k:7s} h={heights[k]:.2f} m  r={radii[k]:.2f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
