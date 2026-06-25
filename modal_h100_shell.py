"""Launch a reconnectable Modal container for KV-cache experiments.

Run detached:
    modal run --detach modal_h100_shell.py::shell_host

Attach after it is running:
    modal container list
    modal shell <container-id>
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import modal


APP_NAME = "kv-cache-h100-shell"
VOLUME_NAME = "kv-cache-activations"
PROJECT_DIR = Path(__file__).parent
REMOTE_PROJECT_DIR = "/workspace"

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(
    VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

# This can instead be modal.Image.from_dockerfile("Dockerfile") or any
# linux/amd64 registry image. The CUDA development image supplies nvcc, while
# uv_sync installs the exact third-party versions pinned by this repository.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install(
        "build-essential",
        "curl",
        "git",
        "htop",
        "nano",
        "ninja-build",
        "procps",
        "rsync",
        "tmux",
        "vim",
    )
    .uv_sync(PROJECT_DIR, frozen=True)
    .env(
        {
            "PROJECT_ROOT": REMOTE_PROJECT_DIR,
            "PYTHONPATH": f"{REMOTE_PROJECT_DIR}/src",
            "HF_HOME": "/data/cache/huggingface",
            "TORCH_HOME": "/data/cache/torch",
            "CUDA_HOME": "/usr/local/cuda",
        }
    )
    .workdir(REMOTE_PROJECT_DIR)
    .add_local_dir(PROJECT_DIR, remote_path=REMOTE_PROJECT_DIR)
)


@app.function(
    image=image,
    gpu="H100:8",
    # Modal's maximum local ephemeral SSD allocation is 3 TiB. The mounted
    # Volume at /data is the durable, distributed store for the full corpus.
    ephemeral_disk=3_145_728,
    volumes={"/data": data_volume},
    timeout=24 * 60 * 60,
    max_containers=1,
)
def shell_host() -> None:
    """Keep the GPU container alive so debug shells can attach to it."""
    subprocess.run(["nvidia-smi"], check=True)
    print(
        "H100 shell host is ready. Attach with `modal container list`, then "
        "`modal shell <container-id>`.",
        flush=True,
    )

    while True:
        time.sleep(60)
