# Architecture: Physical Budgets, Two-Phase Precision & Universal Organ Bus

## 1. Physical Hardware Ceilings (Replacing Fixed Parameter Counts)

A parameter-count ceiling (such as "a 4B model") breaks across `FP32`, `Q4`, `1.58-bit`, and weightless algorithms. Hardware enforces physical invariants, not parameter counts. All runtime and update modes obey three hard physical caps:

| State | Active VRAM / RAM Cap | Latency / Compute Cap | Precision Profile |
| :--- | :--- | :--- | :--- |
| **Awake (Live Operation)** | `<= 4 GB` active VRAM | Real-time world step (`< 30 ms` reflex; high-speed local planner when woken) | Frozen `Q4` or `1.58-bit` core & mature organs + `BF16/FP8` bounded live state + weightless code |
| **Sleep / Idle (Skill Consolidation)** | `<= 14 GB` total VRAM | Bounded daily watt-hour / idle-GPU budget | Frozen `Q4 / 1.58-bit` host + **one** small plastic organ (`50M–200M` params) with `FP32` master weights & optimizer states |

## 2. Three-Tier Continual Updates Without Catastrophic Forgetting

Instead of relying on unbounded `O(T^2)` KV caches or full-model datacenter retraining, updates separate strictly by timescale:

1. **Tier 1 — Seconds (Live Working State):** A bounded sliding KV window paired with a compact `JEPA` latent world-state vector (`< 1 GB`).
2. **Tier 2 — Hours to Days (Episodic Facts):** A weightless indexed store on disk recording solver-verified events and world facts. Gradient steps are **never** spent memorizing raw facts; trainable weights are reserved strictly for skills and dynamics that retrieval cannot compute.
3. **Tier 3 — Sleep / Idle (New Skills & Organ Replacement):**
   - Keep the host core and existing organs 100% frozen in `Q4 / 1.58-bit`.
   - Replay verified daytime prediction errors and failures into **one isolated plastic organ slot** (`50M–200M` parameters in `FP32`, or a weightless algorithm search candidate).
   - Run the external 3-gate falsification suite (including `f16`-vs-quantized KL/top-k parity and zero-drop safety-floor checks).
   - Quantize passing neural organs to `Q4 / 1.58-bit` and mount them onto the Organ Bus.

## 3. Universal Organ Bus Design

Empirical localization and stitching studies establish three hard structural constraints on modular slots:

1. **Coupled `(Attention + FFN)` and Arbitrary Operator Slots (Not FFN-Only):**
   - Feed-forward layers alone hold less than half of typical domain gains (`~0.41` gap recovery when all FFN neurons are copied), because multi-token composition lives in attention.
   - Organ slots on the bus wrap whole block interfaces `(stream_in, state_t, coords) -> (stream_out, state_{t+1})`, admitting coupled low-rank `(Attention + FFN)` deltas, `JEPA` latent predictors, `Jev` single-pass calibrated decision heads, and weightless algorithms.
2. **Epoch-Leased Residency + Segment Gating:**
   - Inactive organs reside in host RAM or disk. Coarse epoch selection (`1,024` positions) leases active organs into VRAM without per-token PCIe thrashing.
   - Fine segment gating (`256` positions or 99th-percentile activation norm / calibrated `Jev` confidence) applies an organ's residual write **only** where its domain fires, leaving base capabilities untouched (`0` host overwrite).
3. **Cross-Model Alignment & Canonical Weight Coordinates:**
   - Standard ridge-regression stream maps shrink low-variance key directions and saturate on multi-token keys.
   - Foreign donors align into the bus canonical coordinate frame via **centered Orthogonal Procrustes rotation + single global scale** (`W = s * U @ V^T`, zero gradient training) augmented by **multi-token causal read taps** (`[h_t, h_{t-1}, e_t]`).
   - Once donor weights are folded into this shared coordinate frame (`W_in @ R^T`, `R @ W_out`), neuron permutation/rotation ambiguity drops out, enabling compact weight-token surgical tools (`Theta`-style row/block operators) to inspect and edit organs directly.

## 4. External 3-Gate Falsification Funnel

Every proposed organ, transplant, quantization step, or algorithmic replacement must clear three read-only gates located outside the proposer's write boundary:

- **Gate 0 (`< 5 s`, CPU Deterministic Math Invariants):** Non-zero gradient reachability, full numerical matrix rank, tensor stride/layout parity, causal mask & temporal action-index alignment (`a_t` vs `a_{t-1}`), and finite `FP8/FP16/Q4` scale checks.
- **Gate 1 (`< 2 min`, GPU Synthetic Causal Toy Task):** Known-ground-truth micro-world proving the candidate mechanism genuinely learns or transfers the target causal relation rather than exploiting format or batch shortcuts.
- **Gate 2 (`15–45 min`, GPU Pareto & Safety Floor):** Paired bootstrap evaluation (`10,000` resamples) against matched-byte random/activity controls (`> 3` paired SE) AND strict non-regression (`drop < 2` SE / bits-per-byte inside noise band) on the frozen general-capability floor.
