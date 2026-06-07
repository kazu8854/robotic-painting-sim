"""Generate paint roller tool USD as a single rigid body compound shape.

The tool is ONE rigid body with two collision shapes (handle + roller).
This is compatible with Isaac Lab's RigidObject wrapper.
"""
import os, sys
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf, PhysxSchema

stage = omni.usd.get_context().get_stage()

# Root xform - this IS the rigid body
tool_path = "/PaintRollerTool"
tool_xform = UsdGeom.Xform.Define(stage, tool_path)
tool_prim = tool_xform.GetPrim()

# Apply RigidBody to root
UsdPhysics.RigidBodyAPI.Apply(tool_prim)
mass_api = UsdPhysics.MassAPI.Apply(tool_prim)
mass_api.GetMassAttr().Set(0.5)
# Center of mass shifted toward roller end (tool is top-heavy when painting)
mass_api.GetCenterOfMassAttr().Set(Gf.Vec3f(0, 0, 0.15))

# PhysX rigid body settings
physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(tool_prim)
physx_rb.GetLinearDampingAttr().Set(0.05)
physx_rb.GetAngularDampingAttr().Set(0.05)

# Contact report on root body
PhysxSchema.PhysxContactReportAPI.Apply(tool_prim)

# ============================================================
# Handle collision shape (cylinder r=1cm, h=70cm)
# ============================================================
handle_path = f"{tool_path}/Handle"
handle = UsdGeom.Cylinder.Define(stage, handle_path)
handle.GetRadiusAttr().Set(0.01)
handle.GetHeightAttr().Set(0.70)
handle.GetAxisAttr().Set("Z")
# Handle is centered at origin, so extends from z=-0.35 to z=+0.35

# Collision on handle
UsdPhysics.CollisionAPI.Apply(handle.GetPrim())

# Visual material (gray metal)
mat_path = f"{tool_path}/Materials/HandleMat"
mat = UsdShade.Material.Define(stage, mat_path)
shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.8)
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(handle.GetPrim()).Bind(mat)

# ============================================================
# Roller collision shape (cylinder r=4cm, h=20cm, at top of handle)
# ============================================================
roller_path = f"{tool_path}/Roller"
roller = UsdGeom.Cylinder.Define(stage, roller_path)
roller.GetRadiusAttr().Set(0.04)
roller.GetHeightAttr().Set(0.20)
roller.GetAxisAttr().Set("Y")  # roller axis is horizontal (Y)

# Position at top of handle + roller radius offset
roller_xformable = UsdGeom.Xformable(roller.GetPrim())
roller_xformable.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.39))  # top of handle (0.35) + 0.04

# Collision on roller
UsdPhysics.CollisionAPI.Apply(roller.GetPrim())

# Physics material (high friction for paint application)
phys_mat_path = f"{tool_path}/Materials/RollerPhysMat"
phys_mat = UsdShade.Material.Define(stage, phys_mat_path)
UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
phys_mat_api = UsdPhysics.MaterialAPI(phys_mat.GetPrim())
phys_mat_api.GetStaticFrictionAttr().Set(0.8)
phys_mat_api.GetDynamicFrictionAttr().Set(0.6)
phys_mat_api.GetRestitutionAttr().Set(0.05)
UsdShade.MaterialBindingAPI(roller.GetPrim()).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

# Visual material (blue, paint-soaked roller)
roller_mat_path = f"{tool_path}/Materials/RollerMat"
roller_mat = UsdShade.Material.Define(stage, roller_mat_path)
roller_shader = UsdShade.Shader.Define(stage, f"{roller_mat_path}/Shader")
roller_shader.CreateIdAttr("UsdPreviewSurface")
roller_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.3, 0.85))
roller_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
roller_mat.CreateSurfaceOutput().ConnectToSource(roller_shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(roller.GetPrim()).Bind(roller_mat)

# ============================================================
# GripPoint marker (where Franka holds - bottom of handle at z=-0.35)
# ============================================================
grip_path = f"{tool_path}/GripPoint"
grip = UsdGeom.Xform.Define(stage, grip_path)
UsdGeom.Xformable(grip.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.35))

# ============================================================
# Save
# ============================================================
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "paint_roller_tool.usd")
stage.GetRootLayer().Export(output_path)

print(f"Saved: {output_path}", flush=True)
print(f"  Single rigid body with compound collision:", flush=True)
print(f"    Handle: r=1cm, h=70cm (z=-0.35 to z=+0.35)", flush=True)
print(f"    Roller: r=4cm, h=20cm, at z=+0.39, axis=Y", flush=True)
print(f"  Total mass: 0.5kg, CoM at z=+0.15", flush=True)
print(f"  Contact report API on root body", flush=True)
print(f"  Grip point at z=-0.35 (bottom of handle)", flush=True)
print(f"  Roller friction: static=0.8, dynamic=0.6", flush=True)

app.close()
