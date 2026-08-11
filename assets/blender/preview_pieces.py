"""Render the exported pieces to a PNG so the silhouettes can be checked.

    /Applications/Blender.app/Contents/MacOS/Blender -b -P assets/blender/preview_pieces.py
"""
import math
import os

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GLB = os.path.join(ROOT, "web", "public", "models", "pieces.glb")
OUT = os.path.join(ROOT, "assets", "blender", "pieces_preview.png")
ORDER = ["pawn", "rook", "knight", "bishop", "queen", "king"]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)

objs = {o.name.split(".")[0]: o for o in bpy.context.scene.objects if o.type == "MESH"}
for i, name in enumerate(ORDER):
    ob = objs.get(name)
    if ob is None:
        print("missing", name)
        continue
    ob.location = ((i - 2.5) * 1.35, 0, 0)
    ob.rotation_euler = (0, 0, 0)

# ground
bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, 0))
ground = bpy.context.active_object
gm = bpy.data.materials.new("g")
gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.06, 0.05, 0.03, 1)
ground.data.materials.append(gm)

# a low broadcast-ish camera, which is the angle the silhouette must survive
bpy.ops.object.camera_add(location=(0.0, -17.0, 3.0), rotation=(math.radians(85), 0, 0))
cam = bpy.context.active_object
cam.data.lens = 50
bpy.context.scene.camera = cam

bpy.ops.object.light_add(type="AREA", location=(4, -6, 7))
key = bpy.context.active_object
key.data.energy = 2200
key.data.size = 8
bpy.ops.object.light_add(type="AREA", location=(-6, -3, 4))
fill = bpy.context.active_object
fill.data.energy = 500
fill.data.size = 10

sc = bpy.context.scene
engines = {i.identifier for i in
           bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
sc.render.engine = next(e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE",
                                    "CYCLES") if e in engines)
try:
    sc.eevee.taa_render_samples = 32
except Exception:
    pass
sc.render.resolution_x, sc.render.resolution_y = 1500, 460
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.025, 0.02, 1)
sc.render.filepath = OUT
bpy.ops.render.render(write_still=True)
print("wrote", OUT)
