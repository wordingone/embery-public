# First 60-Minute GPU Verification Schedule

Before scaling organ-bus infrastructure, one 60-minute single-GPU run tests the three core physical walls of zero-training and modular skill assembly.

## Wall-Clock Budget (Single 24 GB Consumer GPU)

| Window | GPU Minutes | Experiment | Script | Core Question |
| :--- | :--- | :--- | :--- | :--- |
| **0–12 min** | `12 min` | **Exp 1:** Procrustes Rotation + 3-Tap Causal Read vs. Ridge | `scripts/exp1_procrustes_multitap.py` | Does orthogonal Procrustes + 3-token context break the multi-token key read ceiling across model widths (`0.8B <-> 2B`)? |
| **12–36 min** | `24 min` | **Exp 2:** Gated Low-Rank `(Attention + FFN)` Delta vs. `FFN-Only` | `scripts/exp2_gated_svd_delta.py` | Can a `< 6%`-byte gated `(Attention + FFN)` delta recover `>= 0.80` of a distributed math donor's gap **without** losing general English? |
| **36–54 min** | `18 min` | **Exp 3:** Cross-Family Weight-Folded Graft | `scripts/exp3_cross_family_graft.py` | Can the winning closed-form bridge from Exp 1 carry a 6-layer block across two distinct model families? |
| **54–60 min** | `6 min` | Checksum verification, paired bootstrap (`10,000` draws), teardown | CPU post-check | Statistical & artifact verification buffer |

*(All Gate 0 CPU math checks and SVD factorizations complete on CPU beforehand at `0` GPU minutes.)*

---

## Experiment 1 (12 GPU min): Cross-Width Read Alignment (`0.8B <-> 2B`)

- **Problem:** One-token ridge-regression maps (`y = x W + b`) shrink rare key directions and lose ~40% of value readout on interior and final tokens of multi-token keys.
- **Protocol:** Use 256 frozen calibration documents and 389 held-out documents (`0` overlap enforced by hash check) plus held-out multi-token key prompts. Zero gradient steps in all arms:
  1. **`Ridge-1tok` (Control):** Standard ridge normal-equation solve (`lambda = 1e-3 * mean(diag(X^T X))`).
  2. **`Procrustes-1tok`:** Centered thin SVD orthogonal rotation plus one scalar scale (`W = s * U @ V^T`).
  3. **`Procrustes-3tap`:** Closed-form orthogonalized map over `[h_t, h_{t-1}, e_t]` supplying multi-token transition context.
- **Pass Bar:** Centered held-out key-token cosine `>= 0.941` and lower stitched bits-per-byte than `Ridge-1tok` across depths `6, 12, 18`.

## Experiment 2 (24 GPU min): Distributed Math Organ Without Host Overwrite

- **Problem:** Copying 12 lower-to-middle layers from a math-tuned `2B` donor into its `2B` base recovers `take = 0.815` on grade-school math (`z = +3.46` over random-12), but replaces `36.8%` of parameters and degrades general English reading (`0.818 -> 0.746`, `z = -4.64`).
- **Protocol:** Compute `Delta_W = W_D - W_R` across layers `0..11` (excluding token embeddings), compress via truncated SVD to `< 6%` total model bytes, and gate activation per 256-token segment using a zero-training calibration centroid key (64 non-benchmark domain vs. general windows).
- **Five Arms (scored on 175 math items + 630 general English items):**
  1. **Base Recipient `R`.**
  2. **SVD `(Attention + FFN)` Delta — Always On** (compression fidelity check).
  3. **SVD `FFN-Only` Delta — Always On, Matched Byte Budget** (tests necessity of coupled attention deltas).
  4. **Gated SVD `(Attention + FFN)` Delta** (256-token prototype switch).
  5. **Random-Subspace Control** (matched byte budget and norm).
- **Pass Bar:** Arm 4 achieves `take >= 0.80` on math, beats Arm 3 (`FFN-only`) and Arm 5 (`random`) by `> 3` paired SE, and keeps general English within `2` paired SE of `R`.

## Experiment 3 (18 GPU min): Cross-Family Weight-Folded Block Graft

- **Problem:** A true Universal Recipient must absorb capabilities from donors that do not share its base checkpoint.
- **Protocol:** Select one non-host-family `1.5B–4B` open-weight donor exceeding `R` by `> 4` SE on a target benchmark. Fit the winning closed-form map from Exp 1 on the 256 calibration documents, fold linear boundary rotations into the carried 6-layer block, and enable the 99th-percentile activation write gate.
- **Three Arms:**
  1. **Base Recipient `R`.**
  2. **Cross-Family Folded Graft + 99th-Percentile Write Gate.**
  3. **Random Orthogonal Rotation Control** (matched norm and gate firing rate).
- **Decision Rule:**
  - If Arm 2 beats Arm 3 by `> 3` SE while keeping 389-doc bits-per-byte rise `< 0.0218`: zero-training cross-family assembly is confirmed.
  - If Exp 2 passes while Exp 3 falls below `take = 0.50`: zero-training grafts serve same-family modular assembly, while cross-family organs add a 10-minute frozen-host bridge distillation step.
