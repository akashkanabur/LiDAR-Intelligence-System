import open3d as o3d

from src.preprocessing import preprocess_point_cloud
from src.segmentation import segment_ground
from src.clustering import cluster_obstacles
from src.bounding_boxes import create_bounding_boxes


# Set random seed
o3d.utility.random.seed(42)

# Load dataset
dataset = o3d.data.PCDPointCloud()
pcd = o3d.io.read_point_cloud(dataset.path)

# Preprocessing
cleaned = preprocess_point_cloud(pcd)

# RANSAC segmentation
ground, obstacles = segment_ground(cleaned)

# DBSCAN clustering
clustered, labels = cluster_obstacles(obstacles)

# Generate bounding boxes
boxes, object_details = create_bounding_boxes(
    clustered,
    labels
)

print("\nTotal bounding boxes:", len(boxes))

# Save clustered point cloud
o3d.io.write_point_cloud(
    "outputs/clustered_obstacles.pcd",
    clustered
)

# Visualize point cloud and bounding boxes
o3d.visualization.draw_geometries(
    [ground, clustered] + boxes,
    window_name="LiDAR Intelligence System"
)