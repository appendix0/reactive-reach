"""Build the MuJoCo model: Menagerie Panda + two mocap obstacle spheres + a target marker."""
import mujoco
import numpy as np

from .config import MAX_OBS, panda_xml

PARK = np.array([0.0, 0.0, -5.0])     # where absent obstacles wait


def build_model(physics_dt: float) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(panda_xml())
    spec.option.timestep = physics_dt
    for i in range(MAX_OBS):
        b = spec.worldbody.add_body(name=f"obstacle{i}", mocap=True, pos=PARK)
        b.add_geom(name=f"obstacle{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                   size=[0.05, 0, 0], rgba=[0.85, 0.25, 0.2, 1],
                   contype=1, conaffinity=1)
    t = spec.worldbody.add_body(name="target", mocap=True, pos=PARK)
    t.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0],
               rgba=[0.2, 0.8, 0.3, 0.6], contype=0, conaffinity=0)
    return spec.compile()


def set_sphere_radius(model: mujoco.MjModel, geom_id: int, r: float) -> None:
    model.geom_size[geom_id, 0] = r
    model.geom_rbound[geom_id] = r
    model.geom_aabb[geom_id, 3:] = r
