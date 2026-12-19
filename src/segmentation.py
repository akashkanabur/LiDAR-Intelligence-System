import open3d as o3d
import numpy as np


def segment_ground(
    pcd,
    distance_threshold=0.03,
    num_iterations=1000,
    max_angle=20,
    max_planes=5
):

    remaining = pcd
    original_indices = np.arange(len(pcd.points))

    best_indices = None
    best_model = None
    best_angle = None

    # Search for horizontal plane candidates
    for i in range(max_planes):

        if len(remaining.points) < 3:
            break

        plane_model, inliers = remaining.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=num_iterations
        )

        if len(inliers) == 0:
            break

        a, b, c, d = plane_model

        # Calculate normal vector
        normal = np.array([a, b, c])

        # Normalize the vector
        normal = normal / np.linalg.norm(normal)

        # Calculate angle with vertical axis
        angle = np.degrees(
            np.arccos(
                np.clip(abs(normal[2]), 0, 1)
            )
        )

        print(f"\nPlane candidate {i + 1}")
        print(f"Points: {len(inliers)}")
        print(f"Tilt angle: {angle:.2f} degrees")

        # Accept sufficiently horizontal planes
        if angle <= max_angle:

            if (
                best_indices is None
                or len(inliers) > len(best_indices)
            ):
                best_indices = original_indices[inliers]
                best_model = plane_model
                best_angle = angle

        # Remove candidate before searching again
        remaining = remaining.select_by_index(
            inliers,
            invert=True
        )

        original_indices = np.delete(
            original_indices,
            inliers
        )

    # Handle cases where no horizontal plane exists
    if best_indices is None:

        print("No suitable ground plane detected.")

        ground = o3d.geometry.PointCloud()

        obstacles = pcd.select_by_index(
            list(range(len(pcd.points)))
        )

        obstacles.paint_uniform_color([1, 0, 0])

        return ground, obstacles

    # Extract selected ground candidate
    ground = pcd.select_by_index(
        best_indices.tolist()
    )

    obstacles = pcd.select_by_index(
        best_indices.tolist(),
        invert=True
    )

    # Assign colors
    ground.paint_uniform_color([0, 1, 0])
    obstacles.paint_uniform_color([1, 0, 0])

    a, b, c, d = best_model

    print("\nSelected Ground Candidate:")
    print(
        f"{a:.4f}x + {b:.4f}y + "
        f"{c:.4f}z + {d:.4f} = 0"
    )

    print(f"Ground tilt: {best_angle:.2f} degrees")
    print("Ground points:", len(ground.points))
    print("Remaining points:", len(obstacles.points))

    return ground, obstacles