"""Controller-side kinematics: EE point, Jacobians, and a sphere collision model.

The controller keeps its own MjData and recomputes kinematics from the measured
joint positions, so its cost is part of every timed control tick.
"""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

NV = 7
LINKS = [f"link{i}" for i in range(8)]


def _collision_vertices(model: mujoco.MjModel, body_id: int) -> np.ndarray:
    """Vertices of a body's collision meshes, in the body frame."""
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id or not model.geom_contype[g]:
            continue
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        out.append(model.mesh_vert[a:a + n] @ rot.reshape(3, 3).T + model.geom_pos[g])
    return np.vstack(out) if out else np.zeros((0, 3))


def _hull_samples(verts: np.ndarray, spacing: float = 0.012) -> np.ndarray:
    """Points covering the convex hull surface. MuJoCo collides with a mesh's convex
    hull, so spheres must cover the hull faces, not only the mesh vertices."""
    hull = ConvexHull(verts)
    out = [verts[hull.vertices]]
    for tri in verts[hull.simplices]:
        a, b, c = tri
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing))
        if n < 2:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        out.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return np.vstack(out)


def _fit_spheres(verts: np.ndarray, k: int, iters: int = 25):
    """Deterministic k-means over hull surface samples; each sphere covers its cluster."""
    pts = _hull_samples(verts)
    centers = [pts[np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1))]]
    while len(centers) < k:                       # farthest-point initialisation
        dist = np.min([np.linalg.norm(pts - c, axis=1) for c in centers], axis=0)
        centers.append(pts[np.argmax(dist)])
    centers = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(pts[:, None] - centers[None], axis=2), axis=1)
        centers = np.array([pts[lab == j].mean(0) for j in range(k)])
    lab = np.argmin(np.linalg.norm(pts[:, None] - centers[None], axis=2), axis=1)
    radii = np.array([np.linalg.norm(pts[lab == j] - centers[j], axis=1).max() for j in range(k)])
    return centers, radii


class Kinematics:
    """Forward kinematics and Jacobians for the first NV joints of `model`."""

    def __init__(self, model: mujoco.MjModel, spheres_per_link, inflate: float = 0.0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("attachment_site").id
        bodies, local, radii = [], [], []
        for name, k in zip(LINKS, spheres_per_link):
            if k == 0:
                continue
            bid = model.body(name).id
            c, r = _fit_spheres(_collision_vertices(model, bid), k)
            bodies += [bid] * k
            local.append(c)
            radii.append(r + inflate)
        self.sphere_body = np.array(bodies, dtype=int)
        self.sphere_local = np.vstack(local)
        self.sphere_radius = np.concatenate(radii)
        self.n_spheres = len(self.sphere_body)
        self._jp = np.zeros((3, model.nv))

    def update(self, q: np.ndarray) -> None:
        self.data.qpos[:NV] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site].copy()

    def ee_jac(self) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self._jp, None, self.site)
        return self._jp[:, :NV].copy()

    def sphere_points(self) -> np.ndarray:
        d = self.data
        rot = d.xmat[self.sphere_body].reshape(-1, 3, 3)
        return d.xpos[self.sphere_body] + np.einsum("nij,nj->ni", rot, self.sphere_local)

    def point_jac(self, point: np.ndarray, body: int) -> np.ndarray:
        mujoco.mj_jac(self.model, self.data, self._jp, None, point, body)
        return self._jp[:, :NV].copy()
