import open3d as o3d
import numpy as np
import json


def create_bounding_boxes(pcd, labels):

    bounding_boxes = []
    object_details = []

    cluster_ids = np.unique(labels[labels >= 0])

    for cluster_id in cluster_ids:

        # Extract indices belonging to this cluster
        indices = np.where(labels == cluster_id)[0]

        # Extract individual cluster
        cluster = pcd.select_by_index(indices)

        # Create Axis-Aligned Bounding Box
        bbox = cluster.get_axis_aligned_bounding_box()

        bbox.color = (1, 1, 0)

        # Calculate dimensions
        dimensions = bbox.get_extent()

        length, width, height = dimensions

        # Calculate bounding box centre
        center = bbox.get_center()

        # Distance from coordinate origin
        distance = np.linalg.norm(center)

        # Calculate bounding box volume
        volume = length * width * height

        # Store cluster information
        details = {
            "cluster_id": int(cluster_id),
            "points": int(len(indices)),
            "length": float(length),
            "width": float(width),
            "height": float(height),
            "center": center.tolist(),
            "distance": float(distance),
            "volume": float(volume)
        }

        object_details.append(details)
        bounding_boxes.append(bbox)

        print(f"\nCluster {cluster_id}")
        print(f"Points: {len(indices)}")
        print(f"Length: {length:.3f} m")
        print(f"Width: {width:.3f} m")
        print(f"Height: {height:.3f} m")
        print(f"Center: {center}")
        print(f"Distance: {distance:.3f} m")
        print(f"Box volume: {volume:.4f} m³")

    # Save measurements to JSON
    with open("outputs/object_details.json", "w") as file:
        json.dump(object_details, file, indent=4)

    return bounding_boxes, object_details