# syntax=docker/dockerfile:1
FROM ubuntu:22.04@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9 AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl libgomp1 libnuma1 libstdc++6 openssh-server python3 \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*key*
ENV PATH=/opt/rapaport/venv/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.source="https://github.com/TryDotAtwo/MultiGPUBFS" \
    org.opencontainers.image.revision="69f3efd7fe53aaa478d3aa43f1c2b5562274319d" \
    org.opencontainers.image.description="Pinned single-host Rapaport M2(17,5) SM103 BFS runtime"

FROM runtime AS dependencies
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/rapaport/venv \
    && /opt/rapaport/venv/bin/python3 -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-compile \
         --index-url https://pypi.org/simple --only-binary=:all: \
         'https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp310-cp310-linux_x86_64.whl#sha256=35a9e78b7e4096968b54c1a198687b981569c50ae93e661aa430f9fd208da102' \
         'cayleypy==0.2.0'

FROM dependencies AS package-runtime
COPY inputs /build-inputs
RUN /opt/rapaport/venv/bin/python3 -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-compile --index-url https://pypi.org/simple --only-binary=:all: \
        /build-inputs/multigpubfs-0.2.0.dev45-py3-none-linux_x86_64.whl \
    && /opt/rapaport/venv/bin/python3 -m pip check \
    && /opt/rapaport/venv/bin/python3 -m pip freeze > /opt/rapaport/requirements-installed.txt \
    && package_dir=$(/opt/rapaport/venv/bin/python3 -c 'import importlib.util; print(importlib.util.find_spec("multigpubfs").submodule_search_locations[0])') \
    && /opt/rapaport/venv/bin/python3 -B /build-inputs/run_b300.py --overlay-package "$package_dir" > /opt/rapaport/terminal-overlay.json

FROM runtime AS ready
COPY --from=package-runtime /opt/rapaport /opt/rapaport
COPY inputs/run_b300.py inputs/run_auto_v100.py inputs/rapaport-m2-layers.csv inputs/clean-install.json inputs/wheel.sha256 /opt/rapaport/
COPY --chmod=0755 start-bfs verify-image /opt/rapaport/
WORKDIR /workspace
CMD ["sleep", "infinity"]
