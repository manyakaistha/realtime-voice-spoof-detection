#!/bin/bash
# Run once on a fresh box. Requires Python 3.10+ and an NVIDIA GPU + driver.
set -e
cd "$(dirname "$0")"

if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv .venv --python 3.10

# CUDA build of torch -- cu126 works on any driver reporting CUDA 12.6+
# (check with `nvidia-smi`; drivers are backward compatible with older CUDA
# runtimes, so this is fine even if nvidia-smi reports a newer CUDA version).
uv pip install --python .venv/bin/python torch==2.7.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126

uv pip install --python .venv/bin/python -r requirements.txt

echo
echo "Setup complete. Run ./start.sh to launch the service."
