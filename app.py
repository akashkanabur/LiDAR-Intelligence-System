import streamlit as st
import open3d as o3d
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tempfile
import json
import os
from time import perf_counter

from src.data_loader import load_point_cloud
from src.preprocessing import preprocess_point_cloud
from src.segmentation import segment_ground
from src.clustering import cluster_obstacles
from src.bounding_boxes import create_bounding_boxes


# Page configuration
st.set_page_config(
    page_title="LiDAR Intelligence System",
    page_icon="📡",
    layout="wide"
)

st.title("LiDAR Intelligence System")
st.caption("3D Point Cloud Processing and Spatial Analysis")

os.makedirs("outputs", exist_ok=True)


# Sidebar configuration
st.sidebar.header("Dataset")

source = st.sidebar.radio(
    "Select data source",
    ["Sample Dataset", "Upload Point Cloud"]
)

uploaded_file = None

if source == "Upload Point Cloud":
    uploaded_file = st.sidebar.file_uploader(
        "Upload point cloud",
        type=["pcd", "ply", "xyz", "bin"]
    )


st.sidebar.header("Preprocessing")

voxel_size = st.sidebar.slider(
    "Voxel size",
    0.005, 0.100, 0.020, 0.005
)

nb_neighbors = st.sidebar.slider(
    "Number of neighbours",
    5, 50, 20
)

std_ratio = st.sidebar.slider(
    "Standard deviation ratio",
    0.5, 5.0, 2.0, 0.5
)


st.sidebar.header("RANSAC Segmentation")

distance_threshold = st.sidebar.slider(
    "Distance threshold",
    0.005, 0.100, 0.030, 0.005
)

iterations = st.sidebar.slider(
    "RANSAC iterations",
    100, 3000, 1000, 100
)


max_angle = st.sidebar.slider(
    "Maximum ground tilt (degrees)",
    5, 45, 20
)

max_planes = st.sidebar.slider(
    "Maximum plane candidates",
    1, 10, 5
)

st.sidebar.caption("Ground detection assumes Z is vertical.")

st.sidebar.header("DBSCAN Clustering")

eps = st.sidebar.slider(
    "Epsilon",
    0.01, 0.30, 0.08, 0.01
)

min_points = st.sidebar.slider(
    "Minimum points",
    3, 50, 10
)


st.sidebar.header("Cluster Filtering")
filter_enabled = st.sidebar.checkbox("Enable cluster filtering", value=True)
min_cluster_points = st.sidebar.number_input("Minimum cluster points", min_value=1, value=30, step=1)
min_box_volume = st.sidebar.number_input("Minimum box volume", min_value=0.0, value=0.0001, step=0.0001, format="%.6f")
max_distance = st.sidebar.number_input("Maximum distance from origin", min_value=0.0, value=100.0, step=1.0)


def filter_clusters(pcd, labels):
    filtered = labels.copy()
    rejected = 0
    points = np.asarray(pcd.points)
    for cluster_id in np.unique(labels[labels >= 0]):
        mask = labels == cluster_id
        cluster = points[mask]
        low, high = cluster.min(axis=0), cluster.max(axis=0)
        volume = np.prod(high - low)
        distance = np.linalg.norm((low + high) / 2)
        if len(cluster) < min_cluster_points or volume < min_box_volume or distance > max_distance:
            filtered[mask] = -2
            rejected += 1
    colors = np.asarray(pcd.colors).copy()
    if len(colors) == len(points):
        colors[filtered == -2] = [0.5, 0.5, 0.5]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return filtered, rejected


# Create Plotly point cloud trace
def point_cloud_trace(pcd, name):

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    if len(colors) == len(points):
        rgb = [
            f"rgb({r},{g},{b})"
            for r, g, b in (colors * 255).astype(int)
        ]
    else:
        rgb = "#38bdf8"

    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        marker=dict(size=2, color=rgb),
        name=name
    )


# Convert Open3D bounding boxes into Plotly lines
def bounding_box_trace(box, cluster_id):

    line_set = (
        o3d.geometry.LineSet
        .create_from_axis_aligned_bounding_box(box)
    )

    corners = np.asarray(line_set.points)
    edges = np.asarray(line_set.lines)

    x, y, z = [], [], []

    for start, end in edges:

        x.extend([
            corners[start, 0],
            corners[end, 0],
            None
        ])

        y.extend([
            corners[start, 1],
            corners[end, 1],
            None
        ])

        z.extend([
            corners[start, 2],
            corners[end, 2],
            None
        ])

    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        line=dict(color="yellow", width=4),
        name=f"Cluster {cluster_id}"
    )


# Run processing pipeline
if st.sidebar.button(
    "Run LiDAR Analysis",
    type="primary",
    use_container_width=True
):

    st.session_state.pop("analysis", None)

    with st.spinner("Processing point cloud..."):

        o3d.utility.random.seed(42)

        timings = {}
        pipeline_start = perf_counter()
        stage_start = perf_counter()

        # Load dataset
        if source == "Sample Dataset":

            dataset = o3d.data.PCDPointCloud()

            pcd = o3d.io.read_point_cloud(
                dataset.path
            )

        else:

            if uploaded_file is None:
                st.warning("Please upload a point cloud.")
                st.stop()

            suffix = os.path.splitext(
                uploaded_file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(uploaded_file.getvalue())
                temp_path = temp.name

            try:
                pcd = load_point_cloud(temp_path)
            finally:
                os.remove(temp_path)

        if pcd.is_empty():
            st.error("Point cloud is empty or invalid.")
            st.stop()

        pcd = pcd.remove_non_finite_points()

        if len(pcd.points) < 3:
            st.error("Not enough valid points.")
            st.stop()

        original_count = len(pcd.points)

        timings["Data ingestion"] = (perf_counter() - stage_start) * 1000
        stage_start = perf_counter()

        # Preprocessing
        cleaned = preprocess_point_cloud(
            pcd,
            voxel_size=voxel_size,
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )

        if len(cleaned.points) < 3:
            st.error("Too few points after preprocessing.")
            st.stop()

        timings["Preprocessing"] = (perf_counter() - stage_start) * 1000
        stage_start = perf_counter()

        # Plane segmentation
        ground, obstacles = segment_ground(
            cleaned,
            distance_threshold=distance_threshold,
            num_iterations=iterations,
            max_angle=max_angle,
            max_planes=max_planes
        )

        timings["RANSAC segmentation"] = (perf_counter() - stage_start) * 1000
        timings["DBSCAN clustering"] = 0.0
        timings["Bounding boxes"] = 0.0
        timings["Cluster filtering"] = 0.0
        rejected = 0

        # Clustering and bounding boxes
        if obstacles.is_empty():

            clustered = obstacles
            labels = np.array([], dtype=int)
            boxes = []
            details = []

        else:

            stage_start = perf_counter()
            clustered, labels = cluster_obstacles(
                obstacles,
                eps=eps,
                min_points=min_points
            )

            timings["DBSCAN clustering"] = (perf_counter() - stage_start) * 1000
            stage_start = perf_counter()
            if filter_enabled:
                labels, rejected = filter_clusters(clustered, labels)
            timings["Cluster filtering"] = (perf_counter() - stage_start) * 1000
            stage_start = perf_counter()
            boxes, details = create_bounding_boxes(
                clustered,
                labels
            )

            timings["Bounding boxes"] = (perf_counter() - stage_start) * 1000

        total_ms = (perf_counter() - pipeline_start) * 1000
        cleaned_count = len(cleaned.points)

        reduction = (
            1 - cleaned_count / original_count
        ) * 100

        # Store results across Streamlit reruns
        st.session_state["analysis"] = {
            "pcd": pcd,
            "cleaned": cleaned,
            "ground": ground,
            "clustered": clustered,
            "boxes": boxes,
            "details": details,
            "labels": labels,
            "rejected": rejected,
            "original_count": original_count,
            "cleaned_count": cleaned_count,
            "timings": timings,
            "total_ms": total_ms,
            "reduction": reduction
        }


# Display results
if "analysis" in st.session_state:

    result = st.session_state["analysis"]

    st.success("Analysis completed successfully")

    if result["ground"].is_empty():
        st.warning("No suitable ground plane detected. All remaining points were passed to clustering.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original Points",
        f'{result["original_count"]:,}'
    )

    col2.metric(
        "Processed Points",
        f'{result["cleaned_count"]:,}'
    )

    col3.metric(
        "Retained Clusters",
        len(result["boxes"])
    )

    col4.metric(
        "Data Reduction",
        f'{result["reduction"]:.2f}%'
    )

    st.subheader("Performance Benchmarking")
    if "timings" in result:
        timing_df = pd.DataFrame({
            "Stage": list(result["timings"].keys()),
            "Time (ms)": list(result["timings"].values())
        })
        a, b, c = st.columns(3)
        a.metric("Total pipeline time", f'{result["total_ms"]:.2f} ms')
        slowest = max(result["timings"], key=result["timings"].get)
        b.metric("Slowest stage", slowest)
        c.metric("Input points / second", f'{result["original_count"] / max(result["total_ms"] / 1000, 1e-9):,.0f}')
        st.bar_chart(timing_df.set_index("Stage")["Time (ms)"])
        st.dataframe(timing_df.round(3), use_container_width=True)
        st.download_button("Download benchmark CSV", timing_df.to_csv(index=False), file_name="lidar_benchmark.csv", mime="text/csv")
        st.caption("Single-run wall-clock timings. Loading includes file I/O and possible sample download; bounding boxes include report writing. Skipped stages show zero. Browser rendering is excluded.")
    else:
        st.info("Run analysis again to collect benchmark timings.")

    st.subheader("Interactive 3D Visualization")

    view = st.selectbox(
        "Visualization mode",
        [
            "Final Analysis",
            "Original Point Cloud",
            "Preprocessed Point Cloud"
        ]
    )

    fig = go.Figure()

    if view == "Original Point Cloud":

        fig.add_trace(
            point_cloud_trace(
                result["pcd"],
                "Original"
            )
        )

    elif view == "Preprocessed Point Cloud":

        fig.add_trace(
            point_cloud_trace(
                result["cleaned"],
                "Preprocessed"
            )
        )

    else:

        fig.add_trace(
            point_cloud_trace(
                result["ground"],
                "Ground Candidate"
            )
        )

        if not result["clustered"].is_empty():

            fig.add_trace(
                point_cloud_trace(
                    result["clustered"],
                    "Clusters"
                )
            )

        for i, box in enumerate(result["boxes"]):

            fig.add_trace(
                bounding_box_trace(
                    box,
                    result["details"][i]["cluster_id"]
                )
            )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data"
        ),
        margin=dict(l=0, r=0, t=0, b=0)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Segmentation Statistics")

    a, b, c = st.columns(3)

    a.metric(
        "Ground Candidate Points",
        len(result["ground"].points)
    )

    b.metric(
        "Non-plane Points",
        len(result["clustered"].points)
    )

    c.metric(
        "Noise Points",
        int(np.sum(result["labels"] == -1))
    )

    st.caption("Rejected cluster points are gray; DBSCAN noise remains black.")
    a, b = st.columns(2)
    a.metric("Rejected clusters", result.get("rejected", 0))
    b.metric("Rejected points", int(np.sum(result["labels"] == -2)))

    st.subheader("Cluster Measurements")

    df = pd.DataFrame(result["details"])

    if not df.empty:

        st.dataframe(
            df,
            use_container_width=True
        )

        st.subheader("Cluster Point Distribution")

        st.bar_chart(
            df.set_index("cluster_id")["points"]
        )

        st.subheader("Distance from Coordinate Origin")

        st.bar_chart(
            df.set_index("cluster_id")["distance"]
        )

        st.subheader("Download Analysis")

        a, b = st.columns(2)

        a.download_button(
            "Download CSV Report",
            df.to_csv(index=False),
            file_name="lidar_analysis.csv",
            mime="text/csv"
        )

        b.download_button(
            "Download JSON Report",
            json.dumps(
                result["details"],
                indent=4
            ),
            file_name="lidar_analysis.json",
            mime="application/json"
        )

    else:
        st.info("No retained clusters. Try adjusting DBSCAN or disabling cluster filtering.")

else:

    st.info(
        "Select a dataset and click Run LiDAR Analysis "
        "in the sidebar to begin."
    )
