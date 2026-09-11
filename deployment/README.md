# VoxGuard Detector Service — standalone deploy package

Self-contained copy of the `fixed_v5` deepfake-voice detector: WavLM (LoRA
fine-tuned) + mel-spectrogram branch + raw-waveform SincConv branch, fused
through bidirectional cross-attention into a two-stage heterogeneous
graph-attention backend. Trained on ASVspoof5 + Chatterbox-generated clones.
No authentication — deliberately left open.

## What's in here

- `detector_service/` — the FastAPI app (`main.py`, `model.py`)
- `best_detector_fixed_v5.pth` — the trained checkpoint (LoRA + custom heads only, ~10MB)
- `best_telephony_detector.pth` — frozen WavLM-base-plus backbone the checkpoint is merged onto (~382MB)
- `requirements.txt`, `setup.sh`, `start.sh`

## Setup (fresh Linux box, NVIDIA GPU)

```bash
./setup.sh   # creates .venv, installs CUDA torch + deps
./start.sh   # runs on 0.0.0.0:8001 in the foreground
```

Check `nvidia-smi` works before running setup. CPU-only also works (just
slower — expect >1s per 4s window instead of ~12ms) — for that, skip the
`--index-url` line in `setup.sh` and let pip pull the default CPU wheels
instead.

## Making it actually reachable — the part that bit us last time

Binding to `0.0.0.0:8001` only makes the service listen on all interfaces
*inside* the box. On rented GPU containers (vast.ai, RunPod, etc.) that is
**not** the same as being reachable from the internet — the provider's host
only forwards a specific, pre-configured set of ports into the container
(usually just SSH). We confirmed this the hard way: `0.0.0.0` bind + port
open in the container, external curl still timed out.

To actually expose port 8001:
- Check your rental platform's dashboard for a "expose port" / "port
  mapping" setting on the instance, and add one for 8001 (or whatever port
  you choose here and in `start.ps1` below).
- Some platforms give you a different external port that maps to your
  internal one — use whatever external port they hand you when pointing
  the main app at this service.
- If the platform doesn't support arbitrary port exposure at all, run
  something like Tailscale on the box instead — it makes an outbound
  connection to a coordinator, so it works even when inbound ports are
  blocked entirely.

## Wiring the main VoIP app to this

On the machine running `app.main:app` (the main VoIP service), set:

```
VOXGUARD_DETECTOR_URL=http://<box-ip>:<exposed-port>
```

before starting it (e.g. `$env:VOXGUARD_DETECTOR_URL = "http://<box-ip>:<port>"`
in PowerShell, or export it before running `start.ps1` in the main VoIP
project). No other changes needed — `app/detector_bridge.py` already reads
this env var and defaults to `http://127.0.0.1:8001` if unset.

## Keeping it running after you disconnect

`start.sh` runs in the foreground. For a real deployment, either:
- run it inside `tmux`/`screen` and detach, or
- `nohup ./start.sh > detector.log 2>&1 &` then `disown`

## Sanity-check after starting

```bash
curl http://127.0.0.1:8001/health   # from on the box itself
```

Should show `"loaded": false` until the first `/infer/pcm` call (the model
lazy-loads), and `"device": "CUDA"` if a GPU was found.
