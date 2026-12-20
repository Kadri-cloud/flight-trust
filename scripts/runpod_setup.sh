#!/usr/bin/env bash
# Set up a Linux Runpod pod (PyTorch template) for flight-trust runs. See docs/runpod.md.
#
#   bash scripts/runpod_setup.sh                     install uv, clone the repo into /workspace if it
#                                                    is not there, build .venv, check the GPU and the data
#   bash scripts/runpod_setup.sh --check-data FILE   only check FILE against the laptop's data/flights.pt
#
# Same versions as the laptop: Python 3.11.15 and torch 2.14.1+cu130 (requirements.txt). The cu130
# build needs an NVIDIA driver that supports CUDA 13.0 or newer (driver 580 or later); the script
# stops if the pod's driver is older. It runs again safely: what is already done is kept.
set -euo pipefail

REPO_URL=https://github.com/Kadri-cloud/flight-trust.git
DATA_SHA256=553b1adb265d014125ed6586b5557331b7dea581bb8c145ce7320b7d887696c3   # the laptop's data/flights.pt

check_data() {
    if [ ! -f "$1" ]; then
        echo "STOP: $1 is missing. Copy data/flights.pt from the laptop (docs/runpod.md, step 3), then run this again."
        return 1
    fi
    if ! echo "$DATA_SHA256  $1" | sha256sum --check --status; then
        echo "STOP: $1 does not match the laptop's data/flights.pt (sha256 ${DATA_SHA256:0:16}...)."
        echo "      Copy it again from the laptop. Do not regenerate it."
        return 1
    fi
    echo "data OK: $1 matches the laptop's file (sha256 ${DATA_SHA256:0:16})"
}

if [ "${1:-}" = "--check-data" ]; then
    check_data "${2:-data/flights.pt}"
    exit
fi

cuda=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\).*/\1/p' | head -1 || true)
if [ -z "$cuda" ]; then
    echo "STOP: nvidia-smi finds no GPU. Deploy a GPU pod."; exit 1
fi
if [ "$cuda" -lt 13 ]; then
    echo "STOP: this pod's driver supports CUDA $cuda only; torch 2.14.1+cu130 needs CUDA 13.0 or newer."
    echo "      Deploy a pod with the CUDA version filter set to 13.0 or newer (docs/runpod.md, step 1)."; exit 1
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

WORK=/workspace; [ -d "$WORK" ] || WORK=$HOME
export UV_PYTHON_INSTALL_DIR="$WORK/.uv-python"    # on the volume disk, so .venv still works after a stop and start
[ -d "$WORK/flight-trust/.git" ] || git clone "$REPO_URL" "$WORK/flight-trust"
cd "$WORK/flight-trust"

[ -x .venv/bin/python ] || uv venv --clear --python 3.11.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt --torch-backend cu130
.venv/bin/python -c "
import platform, torch
assert platform.python_version() == '3.11.15', platform.python_version()
assert torch.__version__ == '2.14.1+cu130', torch.__version__
assert torch.cuda.is_available(), 'torch sees no GPU'
print(f'python {platform.python_version()}, torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}')"

mkdir -p data
check_data data/flights.pt
echo
echo "Ready. Next, the timing check (about 15 to 25 minutes):"
echo "  cd $WORK/flight-trust && .venv/bin/python -m models.timing"
