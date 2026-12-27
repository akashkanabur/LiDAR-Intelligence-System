<img width="1910" height="882" alt="Screenshot 2026-12-27 191731" src="https://github.com/user-attachments/assets/6e7e7f05-7e64-4418-bf3b-b90eb412b7bc" />
<img width="1912" height="877" alt="Screenshot 2026-12-27 191706" src="https://github.com/user-attachments/assets/14310e12-ba8a-488b-9033-41cd73770759" />
<img width="1912" height="867" alt="Screenshot 2026-12-27 191631" src="https://github.com/user-attachments/assets/80355c76-89cd-4b8e-9246-b050ec2191af" />
<img width="1917" height="885" alt="Screenshot 2026-12-27 191542" src="https://github.com/user-attachments/assets/28243a32-d6d2-41c5-8314-f561ea10e9de" />
# LiDAR Intelligence System

An interactive 3D point cloud processing and spatial analysis platform built using Python, Open3D and Streamlit.

## Overview

The system processes raw LiDAR point clouds to identify ground candidates, detect spatial clusters, generate 3D bounding boxes and extract geometric measurements using classical computer vision and spatial processing algorithms.

## Features

- Support for PCD, PLY, XYZ and KITTI BIN formats
- Voxel-based downsampling
- Statistical outlier removal
- Orientation-aware RANSAC ground segmentation
- DBSCAN-based spatial clustering
- Configurable cluster filtering
- Axis-aligned 3D bounding boxes
- Spatial measurements and distance estimation
- Interactive 3D visualization
- Algorithm performance benchmarking
- CSV and JSON report generation

## Technology Stack

- Python
- Open3D
- NumPy
- Pandas
- Matplotlib
- Plotly
- Streamlit

## Processing Pipeline

Raw Point Cloud → Data Ingestion → Voxel Downsampling → Noise Removal → Ground Segmentation → DBSCAN Clustering → Cluster Filtering → Bounding Box Generation → Interactive Dashboard

## Installation

Clone the repository and navigate to the project directory.

Create a Python virtual environment:

`python -m venv venv`

Activate the virtual environment on Windows:

`venv\Scripts\activate`

Install dependencies:

`pip install -r requirements.txt`

## Running the Application

`python -m streamlit run app.py`

Open http://localhost:8501 in your browser.

Select the built-in sample dataset or upload a supported point cloud file. Configure the processing parameters and run the analysis.

## Applications

- Autonomous vehicle perception research
- Industrial robotics
- Smart factory spatial monitoring
- Environmental mapping
- Obstacle detection prototypes
- 3D spatial analysis

## Limitations

The system uses classical geometric algorithms rather than trained semantic object detection models. Detected clusters are not classified into object categories.

Ground segmentation assumes a Z-up coordinate system. Processing accuracy depends on point density, sensor characteristics and algorithm parameters.

## Future Enhancements

- Real-time LiDAR sensor integration
- Semantic point cloud segmentation
- Object tracking across consecutive frames
- ROS2 integration
- GPU-accelerated processing
- NVIDIA Jetson deployment
- Camera and LiDAR sensor fusion

## Author

Akash Kanabur
