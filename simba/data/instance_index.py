"""Nearest-instance lookup over a ``<prefix>_coords.json`` file ({name: [lon, lat]})."""
import json

import numpy as np
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088


class InstanceIndex:
    def __init__(self, json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
        self.names = np.array(list(data.keys()))
        self.coords_deg = np.array(list(data.values()), dtype=float)[:, ::-1]  # [lat, lon]
        self.tree = BallTree(np.radians(self.coords_deg), metric="haversine")

    def nearest(self, q_lat: float, q_lon: float, top_k: int = 1):
        """Return ``[(name, lat, lon, dist_km), ...]`` for the ``top_k`` nearest instances, nearest first."""
        dists_rad, idxs = self.tree.query(np.radians([[q_lat, q_lon]]), k=top_k)
        return [
            (self.names[i], float(self.coords_deg[i, 0]), float(self.coords_deg[i, 1]), float(d * EARTH_RADIUS_KM))
            for i, d in zip(idxs[0], dists_rad[0])
        ]
