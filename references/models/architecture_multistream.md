# Multi-Stream Feature Fusion & AASIST Graph Architecture

## 1. System Architecture Topology

The V6 detector processes raw 16 kHz audio through a three-stage hierarchical architecture:
1. **Multi-Stream Front-End**: Extracts spectral, phonemic/semantic, and temporal raw-waveform features.
2. **Bidirectional Cross-Attention Fusion**: Cross-conditions transformer representations with spectral features.
3. **AASIST Heterogeneous Graph Attention Network**: Captures spectral-temporal graph dependencies, pooling into a dense 160-dimensional representation.

```
                      Input: x [B, 64000]
                                |
        +-----------------------+-----------------------+
        |                       |                       |
        v                       v                       v
 [LogMelFrontEnd]       [WavLMFrontEnd]        [RawWaveformEncoder]
  [B, 200, 64]            [B, 200, 128]            [B, 200, 64]
        |                       |                       |
        +-----------+-----------+                       |
                    |                                   |
                    v                                   |
    [Bidirectional Cross-Attention]                     |
                    |                                   |
        +-----------+-----------+                       |
        |                       |                       |
        v                       v                       |
   mel_enriched          wavlm_enriched                 |
   [B, 200, 64]          [B, 200, 128]                  |
        |                       |                       |
        |                       +-----------+-----------+
        |                                   |
        |                                   v
        |                        temporal_input = concat(W, M, R)
        |                                 [B, 200, 256]
        |                                   |
        +-----------------+                 |
                          |                 |
                          v                 v
                 +-----------------------------------+
                 |       AASIST Graph Backend        |
                 |  - Spectral Nodes: mel_enriched   |
                 |  - Temporal Nodes: temporal_input |
                 |  - Learnable Master Node          |
                 |  - 2x Heterogeneous Graph Layers  |
                 |  - 2x Top-K Graph Poolings        |
                 +-----------------------------------+
                                  |
                                  v
                       fused_embedding: [B, 160]
                                  |
                 +----------------+----------------+
                 |                                 |
                 v                                 v
        [Binary Classifier]             [GRL Domain-Adversarial]
        2-way Logits [B, 2]             8-way Logits [B, 8]
```

---

## 2. Bidirectional Cross-Attention Fusion (`BidirectionalCrossAttentionFusion`)

Self-supervised speech representations (WavLM) capture high-level linguistic structure, while log-Mel representations carry raw acoustic energy and formant shifts. Rather than simple concatenation, the model applies a bidirectional cross-attention mechanism:

### 1. WavLM Queries Mel (W2M Stream)
WavLM embeddings query the spectral representations to discover acoustic cues supporting phonemic transitions:
$$\mathbf{Q}_w = \text{LayerNorm}(\mathbf{H}_{\text{wavlm}}), \quad \mathbf{K}_m = \mathbf{W}_{k1} \text{LayerNorm}(\mathbf{H}_{\text{mel}}), \quad \mathbf{V}_m = \mathbf{W}_{v1} \text{LayerNorm}(\mathbf{H}_{\text{mel}})$$
$$\mathbf{H}_{\text{wavlm}}^{\text{enriched}} = \mathbf{H}_{\text{wavlm}} + \text{MultiHeadAttention}(\mathbf{Q}_w, \mathbf{K}_m, \mathbf{V}_m, \, \text{heads}=8)$$
- Output shape: `[B, 200, 128]`

### 2. Mel Queries WavLM (M2W Stream)
Mel representations query WavLM embeddings to filter background noise and contextualize harmonic energy:
$$\mathbf{Q}_m = \text{LayerNorm}(\mathbf{H}_{\text{mel}}), \quad \mathbf{K}_w = \mathbf{W}_{k2} \text{LayerNorm}(\mathbf{H}_{\text{wavlm}}), \quad \mathbf{V}_w = \mathbf{W}_{v2} \text{LayerNorm}(\mathbf{H}_{\text{wavlm}})$$
$$\mathbf{H}_{\text{mel}}^{\text{enriched}} = \mathbf{H}_{\text{mel}} + \text{MultiHeadAttention}(\mathbf{Q}_m, \mathbf{K}_w, \mathbf{V}_w, \, \text{heads}=4)$$
- Output shape: `[B, 200, 64]`

### Temporal Feature Concatenation
Temporal features are formed by concatenating both enriched representations with the SincNet raw waveform representation:
$$\mathbf{X}_{\text{temporal}} = \left[\mathbf{H}_{\text{wavlm}}^{\text{enriched}} \;\|\; \mathbf{H}_{\text{mel}}^{\text{enriched}} \;\|\; \mathbf{H}_{\text{raw}}\right] \in \mathbb{R}^{B \times 200 \times 256}$$
$$\mathbf{X}_{\text{spectral}} = \mathbf{H}_{\text{mel}}^{\text{enriched}} \in \mathbb{R}^{B \times 200 \times 64}$$

---

## 3. AASIST Heterogeneous Graph Attention Backend (`AASISTBackend`)

Adapted from AASIST (Jung et al., 2021), this module models the non-local interactions between temporal frames and spectral sub-bands as a heterogeneous graph.

### Node Projection & Master Node Initialization
- **Temporal Projection**: $\text{Linear}(256 \to 128) \to \text{LayerNorm} \to \text{GELU}$
- **Spectral Projection**: $\text{Linear}(64 \to 128) \to \text{LayerNorm} \to \text{GELU}$
- **Master Node**: A global learnable parameter vector $\mathbf{m} \in \mathbb{R}^{1 \times 1 \times 128}$ initialized via Xavier normal distribution. The master node allows information to flow globally across disjoint nodes.

### Heterogeneous Graph Attention Layer (`HeterogeneousGraphAttentionLayer`)
For temporal nodes $\mathbf{T} \in \mathbb{R}^{B \times N_t \times D}$ and spectral nodes $\mathbf{S} \in \mathbb{R}^{B \times N_s \times D}$:
1. Nodes are linearly projected into a joint space: $\mathbf{X} = [\mathbf{W}_t \mathbf{T} \;\|\; \mathbf{W}_s \mathbf{S}]$.
2. Four directional attention sub-matrices are computed using LeakyReLU ($0.2$):
   $$\mathbf{A}_{TT} = \text{LeakyReLU}(\mathbf{e}_{tl} \mathbf{T} + (\mathbf{e}_{tr} \mathbf{T})^T), \quad \mathbf{A}_{SS} = \text{LeakyReLU}(\mathbf{e}_{sl} \mathbf{S} + (\mathbf{e}_{sr} \mathbf{S})^T)$$
   $$\mathbf{A}_{TS} = \text{LeakyReLU}(\mathbf{e}_{cl} \mathbf{T} + (\mathbf{e}_{cr} \mathbf{S})^T), \quad \mathbf{A}_{ST} = \text{LeakyReLU}(\mathbf{e}_{cl} \mathbf{S} + (\mathbf{e}_{cr} \mathbf{T})^T)$$
3. The full attention matrix is normalized via Softmax:
   $$\mathbf{A}_{\text{full}} = \text{Softmax}\left(\begin{bmatrix} \mathbf{A}_{TT} & \mathbf{A}_{TS} \\ \mathbf{A}_{ST} & \mathbf{A}_{SS} \end{bmatrix}, \, \text{dim}=-1\right)$$
4. Master attention acts as a dynamic summary aggregator:
   $$\alpha_m = \text{Softmax}(\tanh(\mathbf{W}_m (\mathbf{X} \odot \mathbf{m})) \mathbf{u}_m), \quad \mathbf{m}_{\text{out}} = \mathbf{W}_{mo} (\alpha_m^T \mathbf{X}) + \mathbf{W}_{m} \mathbf{m}$$

### Top-K Graph Pooling (`GraphPool`)
To prune uninformative graph nodes while retaining structural artifacts:
- **Pool 1**: Retains top $k = 0.70$ ($70\%$) of nodes based on learned sigmoid projection scores.
- **Pool 2**: Retains top $k = 0.50$ ($50\%$) of nodes.

### Readout & Final Dense Embedding
The graph readout pools temporal and spectral nodes across both maximum and mean operations, concatenating with the master node:
$$\mathbf{h}_{\text{readout}} = \left[\max_t(\mathbf{T}) \;\|\; \text{mean}_t(\mathbf{T}) \;\|\; \max_s(\mathbf{S}) \;\|\; \text{mean}_s(\mathbf{S}) \;\|\; \mathbf{m}\right] \in \mathbb{R}^{B \times (128 \times 5 = 640)}$$
$$\mathbf{Embedding} = \text{Linear}(640 \to 256) \to \text{GELU} \to \text{Dropout}(0.3) \to \text{Linear}(256 \to 160) \to \text{LayerNorm} \to \text{GELU}$$
- Output shape: `[B, 160]`

---

## 4. Binary Classification Head

The primary spoof detector maps the 160-dimensional graph embedding to two-class bona fide vs. spoof logits:
$$\text{Logits} = \text{Linear}(160 \to 64) \to \text{LayerNorm}(64) \to \text{ReLU} \to \text{Dropout}(0.3) \to \text{Linear}(64 \to 2)$$
- Output shape: `[B, 2]`
- Class 0: `bonafide_real`
- Class 1: `spoofed_fake`
- Spoof Probability: $P(\text{spoof}) = \text{Softmax}(\text{Logits})_1$
