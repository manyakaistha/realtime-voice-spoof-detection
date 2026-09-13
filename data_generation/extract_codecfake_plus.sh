#!/usr/bin/env bash
#
# Extracts CodecFake+ (CoRS + CoSG) so build_v3_dataset.py can index its audio.
#
# CoRS ships as four ~25 GB .part files that concatenate into one tar.xz. Peak
# disk usage is roughly:
#     100 GB  merged Codecfake_plus_CoRS.tar.xz
#   + 100 GB  extracted audio
#   = ~200 GB   (the .part files themselves are another 94 GB, already on disk)
#
# The merged tar.xz is deleted after a successful extract; pass --keep-archive to
# retain it. The original .part files are NEVER deleted by this script.
#
# Safe to re-run: every step is skipped if its output already exists.

set -euo pipefail

DATASET_DIR="audio_deepfake_datasets/CodecFakePlus"
CORS_ARCHIVE="${DATASET_DIR}/Codecfake_plus_CoRS.tar.xz"
COSG_ARCHIVE="${DATASET_DIR}/CodecFake_plus_CoSG.tar.xz"
REQUIRED_GB=200
KEEP_ARCHIVE=0

for arg in "$@"; do
    case "$arg" in
        --keep-archive) KEEP_ARCHIVE=1 ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------
if [[ ! -d "$DATASET_DIR" ]]; then
    echo "ERROR: $DATASET_DIR not found. Run this from the repo root." >&2
    exit 1
fi

log "Checking free disk space (need ~${REQUIRED_GB} GB) ..."
AVAIL_GB=$(df -g "$DATASET_DIR" | awk 'NR==2 {print $4}')
log "  available: ${AVAIL_GB} GB"
if (( AVAIL_GB < REQUIRED_GB )); then
    echo "ERROR: only ${AVAIL_GB} GB free, need ~${REQUIRED_GB} GB." >&2
    echo "       Free space or pass --keep-archive=0 workflow manually." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# CoSG (small: ~244 MB archive)
# ---------------------------------------------------------------------------
if [[ -f "$COSG_ARCHIVE" ]]; then
    log "Extracting CoSG ..."
    tar -xf "$COSG_ARCHIVE" -C "$DATASET_DIR"
    log "  CoSG done."
else
    log "CoSG archive not found at $COSG_ARCHIVE -- skipping."
fi

# ---------------------------------------------------------------------------
# CoRS (large: 4 parts -> ~100 GB tar.xz)
# ---------------------------------------------------------------------------
if [[ -f "$CORS_ARCHIVE" ]]; then
    log "Merged CoRS archive already present -- skipping merge."
else
    log "Merging Codecfake_plus_CoRS.part{0,1,2,3} (~100 GB, this takes a while) ..."
    # Fail loudly if any part is missing rather than producing a truncated archive.
    for i in 0 1 2 3; do
        part="${DATASET_DIR}/Codecfake_plus_CoRS.part${i}"
        [[ -f "$part" ]] || { echo "ERROR: missing $part" >&2; exit 1; }
    done
    cat "${DATASET_DIR}"/Codecfake_plus_CoRS.part{0,1,2,3} > "$CORS_ARCHIVE"
    log "  merge done."
fi

log "Verifying the merged archive is a valid xz stream ..."
if ! xz -t "$CORS_ARCHIVE" 2>/dev/null; then
    echo "ERROR: $CORS_ARCHIVE failed xz integrity check." >&2
    echo "       The merge or the download is corrupt. Delete it and re-run." >&2
    exit 1
fi
log "  integrity OK."

log "Extracting CoRS (~100 GB, this takes a while) ..."
tar -xf "$CORS_ARCHIVE" -C "$DATASET_DIR"
log "  CoRS done."

if (( KEEP_ARCHIVE == 0 )); then
    log "Removing merged archive to reclaim ~100 GB (originals kept) ..."
    rm -f "$CORS_ARCHIVE"
fi

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
log "Counting extracted audio ..."
N_AUDIO=$(find "$DATASET_DIR" \( -name '*.wav' -o -name '*.flac' \) | wc -l | tr -d ' ')
log "  audio files found: ${N_AUDIO}"
log "  expected roughly: CoRS 1,422,560 + CoSG 1,797"
log ""
log "Directory layout now under ${DATASET_DIR}:"
find "$DATASET_DIR" -maxdepth 2 -type d | head -20

log "Done. Next: python build_v3_dataset.py"
