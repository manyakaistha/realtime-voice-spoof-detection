#!/bin/bash
cd "$(dirname "$0")"

export USE_TF=0
export USE_FLAX=0
export VOXGUARD_CHECKPOINT_PATH="$(pwd)/best_detector_fixed_v5.pth"
export VOXGUARD_BACKBONE_CHECKPOINT_PATH="$(pwd)/best_telephony_detector.pth"

# Bind to 0.0.0.0 so it's reachable once the port is actually exposed
# (see README -- binding alone is not enough on most rented GPU boxes).
.venv/bin/python -m uvicorn detector_service.main:app --host 0.0.0.0 --port 8001
