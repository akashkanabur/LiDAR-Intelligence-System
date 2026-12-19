import open3d as o3d
import numpy as np
from pathlib import Path


def load_point_cloud(file_path):

    extension = Path(file_path).suffix.lower()

    if extension == ".bin":

        # Read KITTI LiDAR data
        raw_data = np.fromfile(
            file_path,
            dtype=np.float32
        )

        if raw_data.size % 4 != 0:
            raise ValueError("Invalid KITTI binary file")

        data = raw_data.reshape(-1, 4)

        # Extract XYZ coordinates
        points = data[:, :3]

        # Extract intensity
        intensity = data[:, 3]

        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()

        pcd.points = o3d.utility.Vector3dVector(
            points
        )

        # Convert intensity to grayscale colors
        colors = np.repeat(
            np.clip(intensity, 0, 1)[:, None],
            3,
            axis=1
        )

        pcd.colors = o3d.utility.Vector3dVector(
            colors
        )

    else:

        pcd = o3d.io.read_point_cloud(
            str(file_path)
        )

    if pcd.is_empty():
        raise ValueError("Empty or invalid point cloud")

    return pcd