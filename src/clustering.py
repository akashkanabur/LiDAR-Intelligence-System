import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt


def cluster_obstacles(
    obstacles,
    eps=0.08,
    min_points=10
):

    # Handle empty point clouds
    if obstacles.is_empty():
        return obstacles, np.array([], dtype=int)

    # Apply DBSCAN clustering
    labels = np.array(
        obstacles.cluster_dbscan(
            eps=eps,
            min_points=min_points,
            print_progress=True
        )
    )

    # Calculate number of clusters
    cluster_ids = np.unique(labels[labels >= 0])
    num_clusters = len(cluster_ids)

    print("\nClustering Results:")
    print("Total clusters:", num_clusters)
    print("Noise points:", np.sum(labels == -1))

    # Assign different colors to clusters
    colors = plt.get_cmap("tab20")(
        labels / max(num_clusters - 1, 1)
    )

    # Assign black color to noise
    colors[labels < 0] = 0

    obstacles.colors = o3d.utility.Vector3dVector(
        colors[:, :3]
    )

    # Print individual cluster sizes
    for cluster_id in cluster_ids:

        count = np.sum(labels == cluster_id)

        print(f"Cluster {cluster_id}: {count} points")

    return obstacles, labels