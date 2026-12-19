import open3d as o3d


def preprocess_point_cloud(
    pcd,
    voxel_size=0.02,
    nb_neighbors=20,
    std_ratio=2.0
):

    print("Original points:", len(pcd.points))

    # Voxel downsampling
    downsampled = pcd.voxel_down_sample(
        voxel_size=voxel_size
    )

    print("After downsampling:", len(downsampled.points))

    # Statistical outlier removal
    cleaned, indices = downsampled.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )

    print("After noise removal:", len(cleaned.points))

    reduction = (
        1 - len(cleaned.points) / len(pcd.points)
    ) * 100

    print(f"Total reduction: {reduction:.2f}%")

    return cleaned