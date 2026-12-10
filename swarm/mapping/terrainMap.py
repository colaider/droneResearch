import numpy as np

def quat_to_R(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


class TerrainMap:
    def __init__(self, cam_cfg, size=30.0, cell=0.05, center=(0.0, 0.0), sigma_d=0.2, min_hits=2):
        self.cam_cfg = cam_cfg
        self.cell = cell
        self.n = int(round(size / cell))
        self.origin = np.array(center, dtype=float) - size / 2
        self.sigma_d = sigma_d
        self.min_hits = min_hits

        self.sum_w = np.zeros((self.n, self.n))
        self.sum_wz = np.zeros((self.n, self.n))
        self.hits = np.zeros((self.n, self.n), dtype=np.int32)
        self.last_frame_idx = None

    def add(self, pts_uvz, drone_pos, drone_quat, frame_idx=None, weight_scale=None):
        if frame_idx is not None:
            if frame_idx == self.last_frame_idx:
                return
            self.last_frame_idx = frame_idx

        if len(pts_uvz) == 0:
            return
        depth = pts_uvz[:, 2]
        p_body = self.cam_cfg.backproject(pts_uvz[:, :2], depth)
        p_world = np.einsum('ij,nj->ni', quat_to_R(drone_quat), p_body) + np.asarray(drone_pos, dtype=float)

        ij = np.floor((p_world[:, :2] - self.origin) / self.cell).astype(int)
        inside = ((ij >= 0) & (ij < self.n)).all(axis=1)
        ij, z, depth = ij[inside], p_world[inside, 2], depth[inside]
        scale = 1.0 if weight_scale is None else np.asarray(weight_scale, dtype=float)[inside]

        fB = self.cam_cfg.focal_px * self.cam_cfg.baseline
        sigma_z = depth ** 2 / fB * self.sigma_d
        w = scale / np.maximum(sigma_z, 1e-6) ** 2

        np.add.at(self.sum_w, (ij[:, 0], ij[:, 1]), w)
        np.add.at(self.sum_wz, (ij[:, 0], ij[:, 1]), w * z)
        np.add.at(self.hits, (ij[:, 0], ij[:, 1]), 1)

    def height(self):
        h = np.full((self.n, self.n), np.nan)
        ok = self.hits >= self.min_hits
        h[ok] = self.sum_wz[ok] / self.sum_w[ok]
        return h

    def mesh(self):
        h = self.height()
        ok = ~np.isnan(h)
        if not ok.any():
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
        index = np.full(h.shape, -1, dtype=np.int32)
        ii, jj = np.nonzero(ok)
        index[ii, jj] = np.arange(len(ii))
        xy = self.origin + (np.column_stack([ii, jj]) + 0.5) * self.cell
        verts = np.column_stack([xy, h[ii, jj]])

        a, b = index[:-1, :-1], index[1:, :-1]
        c, d = index[:-1, 1:], index[1:, 1:]
        quad = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        a, b, c, d = a[quad], b[quad], c[quad], d[quad]
        faces = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
        return verts, faces


class PointMap:
    def __init__(self, cam_cfg, voxel_size=.05, max_voxels=50000):
        from collections import OrderedDict
        self.cam_cfg, self.voxel_size, self.max_voxels = cam_cfg, voxel_size, int(max_voxels)
        self._voxels = OrderedDict()
        self.last_frame_idx = -1

    def add(self, pts_uvz, drone_pos, drone_quat, *, colors, sigma_depth, frame_idx):
        if frame_idx <= self.last_frame_idx:
            return
        pts = np.asarray(pts_uvz, float).reshape(-1, 3)
        colors = np.asarray(colors, np.uint8).reshape(-1, 3)
        sigma = np.asarray(sigma_depth, float).reshape(-1)
        position, quat = np.asarray(drone_pos, float), np.asarray(drone_quat, float)
        self.last_frame_idx = frame_idx
        good = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0) & np.isfinite(sigma) & (sigma > 0)
        pts, colors, sigma = pts[good], colors[good], sigma[good]
        if not len(pts):
            return
        body = self.cam_cfg.backproject(pts[:, :2], pts[:, 2])
        world = body @ quat_to_R(quat).T + position
        good = np.isfinite(world).all(axis=1)
        world, colors, sigma = world[good], colors[good], sigma[good]
        keys, inverse = np.unique(np.floor(world / self.voxel_size).astype(np.int64), axis=0, return_inverse=True)
        weights = 1 / np.maximum(sigma, .01)**2
        for group, key in enumerate(keys):
            ids = np.flatnonzero(inverse == group)
            weight = weights[ids]
            point = np.average(world[ids], axis=0, weights=weight)
            color = colors[ids[np.argmax(weight)]]

            weight = float(weight.max())
            key = tuple(key)

            if key in self._voxels:
                old_point, old_weight, _ = self._voxels[key]
                point = (old_point*old_weight + point*weight)/(old_weight+weight)
                weight = min(old_weight+weight, 1e6)

            self._voxels[key] = (point, weight, color.copy())
            self._voxels.move_to_end(key)
        while len(self._voxels) > self.max_voxels:
            self._voxels.popitem(last=False)

    def points(self):
        return np.asarray([v[0] for v in self._voxels.values()], float).reshape(-1, 3)

    def colors(self):
        return np.asarray([v[2] for v in self._voxels.values()], float).reshape(-1, 3)[:, ::-1] / 255
