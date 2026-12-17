# VIVID 2 Gz: Gazebo Harmonic and vivid2, rendering on the CPU (Mesa's llvmpipe). Builds for amd64 and arm64
# (Apple Silicon). From the repository's root:
#
#   docker build -t vivid2-gz -f docker/gz/Dockerfile .
#   docker run --rm -it -v "$PWD":/work vivid2-gz vivid2 gz check
#   docker run --rm -it -v "$PWD":/work vivid2-gz python my_agent.py
#
# Every command runs in the Gazebo environment (micromamba run). See docs/course/gazebo.md.
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl bzip2 git \
        libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV MAMBA_ROOT_PREFIX=/opt/micromamba
RUN case "$(uname -m)" in x86_64) p=linux-64 ;; aarch64) p=linux-aarch64 ;; *) exit 1 ;; esac \
    && curl -fsSL "https://micro.mamba.pm/api/micromamba/$p/latest" | tar -xj -C /usr/local bin/micromamba \
    && micromamba create -y -q -n vivid2gz -c conda-forge python=3.12 pip numpy \
        gz-sim8 gz-sim8-python gz-transport13-python gz-msgs10-python gz-math7-python \
    && micromamba clean -a -y

COPY pyproject.toml README.md /opt/vivid2/
COPY src /opt/vivid2/src
RUN micromamba run -n vivid2gz python -m pip install --no-cache-dir "/opt/vivid2[yolo]"

# no GPU in the container: Mesa renders on the CPU
ENV VIVID2_GZ_RENDERER=cpu
WORKDIR /work
ENTRYPOINT ["micromamba", "run", "-n", "vivid2gz"]
CMD ["vivid2", "gz", "check"]
