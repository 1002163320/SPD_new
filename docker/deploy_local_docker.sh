#!/bin/bash

# Resolve paths relative to this script so bind mounts are always absolute
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# DATADIR=<path_to_your_data_directory>
DATADIR="${REPO_ROOT}/data/nuscenes"
# WORKDIR=<path_to_your_code_directory>
WORKDIR="${REPO_ROOT}"
# CKPTDIR=<path_to_your_checkpoint_directory>
CKPTDIR="${REPO_ROOT}/ckpts"

# Real nuScenes raw data (samples/sweeps/v1.0-* are symlinks into here)
NUSCENES_RAW="${NUSCENES_RAW:-/data/datasets/nuscenes}"
# maps symlink target used under data/nuscenes/maps
NUSCENES_MAPS="${NUSCENES_MAPS:-/data/projects/mmdetection3d/data/nuscenes/maps}"

PROJECT_NAME="spacedrive"
# proxy inside container (docker bridge -> host clash); leave empty if unused
: "${INSIDE_DOCKER_PROXY:=http://172.17.0.1:7890}"

docker run \
    --user "$USER" \
    --gpus all \
    --shm-size=64g \
    --mount type=bind,source="${WORKDIR}",target=/workspace \
    --mount type=bind,source="${DATADIR}",target=/workspace/data/nuscenes \
    --mount type=bind,source="${CKPTDIR}",target=/workspace/ckpts \
    --mount type=bind,source="${NUSCENES_RAW}",target=/data/datasets/nuscenes \
    --mount type=bind,source="${NUSCENES_MAPS}",target=/data/projects/mmdetection3d/data/nuscenes/maps \
    -e PROJECT_NAME=$PROJECT_NAME \
    -e HTTP_PROXY="${INSIDE_DOCKER_PROXY}" \
    -e HTTPS_PROXY="${INSIDE_DOCKER_PROXY}" \
    -e http_proxy="${INSIDE_DOCKER_PROXY}" \
    -e https_proxy="${INSIDE_DOCKER_PROXY}" \
    -e all_proxy="${INSIDE_DOCKER_PROXY}" \
    -it \
    -p 6699:22 \
    --name=spacedrive_local \
    spacedrive:v1.0
