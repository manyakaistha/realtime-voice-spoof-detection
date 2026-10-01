# FastAPI Microservice & Inference Protocol Specification

## 1. Service Architecture & Deployment Role

The detector service is packaged as an independent, standalone FastAPI microservice located in `deployment/detector_service/`. It exposes REST endpoints for health telemetry, checkpoint reloading, and streaming raw PCM audio inference.

```
[Telephony Trunk / WebRTC Client]
               |
               | HTTP POST /infer/pcm
               | Headers: X-Sample-Rate: 48000
               | Body: Raw LE float32 PCM bytes
               v
 +-------------------------------------------------------------+
 | FastAPI Microservice (deployment/detector_service/main.py)  |
 |                                                             |
 | 1. Parse & Clip: np.frombuffer("<f4"), clamp [-1.0, 1.0]    |
 | 2. RMS Silence Gate: Reject if RMS < 0.002                  |
 | 3. Resample & Window: 16 kHz, latest 4.0s (64,000 samples)  |
 | 4. Predict: Dependency-free LoRA TelephonyDetector (lock)   |
 | 5. Threshold & Classify: safe / verify / high_risk          |
 +-------------------------------------------------------------+
               |
               v
   JSON Response (state, spoof_prob, logits, latency_ms, rms)
```

---

## 2. API Contract Specification

### 1. Telemetry Health Probe (`GET /health`)
- **Purpose**: Kubernetes liveness/readiness probe and checkpoint state auditor.
- **Response Payload Schema**:
  ```json
  {
    "status": "ok",
    "checkpoint": true,
    "checkpoint_name": "best_detector_fixed_v5.pth",
    "checkpoint_bytes": 40265318,
    "backbone_checkpoint": true,
    "loaded": true,
    "device": "CUDA:0",
    "window_seconds": 4.0,
    "label_mapping": {
      "0": "bonafide_real",
      "1": "spoofed_fake"
    },
    "spoof_class_index": 1,
    "label_mapping_provisional": false,
    "uses_external_backbone": true,
    "metadata": {
      "epoch": 8,
      "ce_optimal_threshold": 0.4215,
      "selection_metric": "pooled dev EER"
    }
  }
  ```

### 2. Checkpoint Pre-Loading (`POST /load`)
- **Purpose**: Explicitly loads model weights into memory/VRAM ahead of traffic to eliminate cold-start inference latency.
- **Response**: `{"loaded": true, "seconds": 2.14, "metadata": {...}}`

### 3. Streaming PCM Inference (`POST /infer/pcm`)
- **Headers**:
  - `Content-Type`: `application/octet-stream`
  - `X-Sample-Rate`: Integer between `8000` and `96000` (Default: `48000`).
- **Request Body**: Raw little-endian 32-bit floating point PCM audio buffer (`<f4`).
- **Success Response (200 OK)**:
  ```json
  {
    "state": "high_risk",
    "spoof_probability": 0.9421,
    "confidence": 0.9421,
    "probabilities": [0.0579, 0.9421],
    "logits": [-1.42, 2.78],
    "embedding_norm": 12.841,
    "latency_ms": 23.4,
    "rms": 0.0842,
    "label_mapping_provisional": false
  }
  ```
- **Silence Gated Response (200 OK)**:
  ```json
  {
    "state": "insufficient",
    "spoof_probability": null,
    "confidence": 0.0,
    "rms": 0.00084,
    "label_mapping_provisional": false
  }
  ```

---

## 3. Waveform Preparation Contract (`prepare_waveform`)

Live telephony streams operate under real-time audio constraints that differ from static training manifests:

1. **Buffer Ingestion**:
   ```python
   samples = np.frombuffer(raw_pcm, dtype="<f4").copy()
   samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
   samples = np.clip(samples, -1.0, 1.0)
   ```
2. **Silence Gating (RMS Check)**:
   $$\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^N s_i^2}$$
   If $\text{RMS} < 0.002$ (or non-finite), inference halts immediately, returning `state = "insufficient"`. This prevents noise amplification during conversational pauses.
3. **Resampling**: If `source_rate != 16000`, audio is dynamically resampled via `torchaudio.functional.resample`.
4. **Streaming Window Alignment**:
   ```python
   target = int(SAMPLE_RATE * WINDOW_SECONDS)  # 64,000 samples
   if waveform.shape[1] < target:
       waveform = torch.nn.functional.pad(waveform, (0, target - waveform.shape[1]))
   waveform = waveform[:, -target:]  # Most recent window
   ```
   > [!NOTE]
   > In live serving, the model slices the **tail (most recent 4 seconds)** rather than a random crop.

---

## 4. Operational Risk States & Decision Thresholds

In live fraud prevention pipelines, binary classification thresholds create edge instability. The service converts continuous softmax probabilities into three operational risk bands:

| Probability Range | Output State | Recommended Downstream Telephony Action |
|---|---|---|
| $P(\text{spoof}) < 0.35$ | **`safe`** | Allow call audio to pass unobstructed. |
| $0.35 \le P(\text{spoof}) < 0.70$ | **`verify`** | Flag for secondary voice biometric challenge or step-up authentication. |
| $P(\text{spoof}) \ge 0.70$ | **`high_risk`** | Trigger immediate fraud alert, route to agent review, or terminate transaction. |

---

## 5. Concurrency & Thread-Safety Invariants

- **Worker Execution**: `runtime.load` and `runtime.predict` are executed in separate thread pools via `asyncio.to_thread()` to prevent blocking the FastAPI asynchronous event loop.
- **Double-Checked Locking**: Checkpoint loading is protected by `self._lock = threading.Lock()`.
- **Inference Synchronization**: Forward passes are guarded by `self._inference_lock = threading.Lock()` to prevent GPU memory race conditions or CUDA context contention across concurrent HTTP requests.
