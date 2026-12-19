import open3d as o3d
from pathlib import Path

# Download outdoor point cloud
dataset = o3d.data.DemoCropPointCloud()

pcd = o3d.io.read_point_cloud(
    dataset.point_cloud_path
)

# Create data directory
Path("data").mkdir(exist_ok=True)

# Save point cloud
o3d.io.write_point_cloud(
    "data/test_scene.pcd",
    pcd
)

print("Dataset downloaded successfully")
print("Total points:", len(pcd.points))
print("Saved to: data/test_scene.pcd")

# Visualize
o3d.visualization.draw_geometries([pcd])