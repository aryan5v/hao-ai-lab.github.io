+++
title = "PAN2-Swift: A 4-Step, 11.66 GB NVFP4 World Model at 3.5x Real Time"
description = "How we shrank PAN 2 from 67.4 GB and 100 forwards to an 11.66 GB, 4-step NVFP4 world model that beats 29.2B FastPAN2 on Physics-IQ at 2x the speed and half the VRAM."
date = 2026-12-07T00:00:00-08:00
authors = ["Aryan Kumar", "Will Lin", "Hao Zhang"]
author = "Aryan Kumar, Will Lin, Hao Zhang"
ShowReadingTime = true
ShowToc = true
TocOpen = false
draft = true
contentClass = "post-content-justified pan2-article"
# Kept private / unlisted while in review: remove draft=true and [build] when ready to publish.
[build]
    list = "never"
url = "/blogs/pan2-swift/"
[cover]
    image = "img/cover.jpg"
    alt = "TODO: hero frame from 4-step NVFP4 PAN2-Swift"
    relative = true
    hiddenInSingle = true
[socialIcons]
    [[socialIcons.icon]]
      name = "twitter"
      url = "https://twitter.com/haoailab"
    [[socialIcons.icon]]
      name = "github"
      url = "https://github.com/hao-ai-lab/FastVideo"
+++

{{< socialBadges github="hao-ai-lab/FastVideo" slack="https://join.slack.com/t/fastvideo/shared_invite/zt-3f4lao1uq-u~Ipx6Lt4J27AlD2y~IdLQ" >}}

<!-- TODO before publishing:
  1. Add PAN2-Swift-4-Step-BF16 PLE results once cluster run completes (NVFP4 QAD PLE is populated below).
  2. Drop in hero video + synchronized side-by-side comparison MP4s (Base PAN 2 100-fwd vs FastPAN2 29.2B 8-step vs PAN2-Swift 4-step NVFP4).
  3. Add 1x/2x DGX Spark and RTX 5090 end-to-end timings + local video gallery.
  4. Flip Hugging Face repos public and finalize FastVideo CLI commands.
-->

[PAN 2](https://arxiv.org/html/2611.38268v1) ("Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning", PAN Team at IFM, MBZUAI, and CMU) pairs a language model that predicts the next conceptual state as time-grounded JSON with a 29.2B-parameter diffusion transformer rendering the perceptual state through a 48-channel causal Wan2.2 VAE.

That design gives PAN 2 strong physical intuition across collisions, fluids, optics, and multi-object interactions, across four conditioning modes: text-to-video (`t2v`), first-frame image-to-video (`first_frame`), video continuation (`continue_shot`), and first-and-last-frame interpolation (`first_last_frame`). Running it is expensive: the base sampler evaluates the 67.4 GB BF16 transformer 100 times per clip (50 Euler steps with CFG 2.5).

In [FastPAN2](/blogs/fastpan2/), we cut 100 forwards down to 8 sparse forwards while keeping all 29.2B parameters at 67.4 GB. With **PAN2-Swift**, we rebuilt the full compression, distillation, quantization, and serving stack around a **single 4-step unified world model**: static pruning and exact lossless weight folding (`29.2B -> 20.06B`), `VSA2` sparse attention at 50% sparsity, unified 4-mode teacher adaptation and 4-step AnyFlow 2.0 Dynamic Trajectory Rectification, and balanced T2V+I2V 4-bit NVFP4 Quantization-Aware Distillation (QAD).

On **Physics-IQ Verified** (198 physical rollout videos, single-encode), 11.66 GB 4-step **PAN2-Swift NVFP4** scores **42.57**, beating unpruned 29.2B 8-step `IFM/FastPAN2` (**41.87**) by **+0.70 points** while running **2.06x faster** at 5 s, **1.88x faster** at 10 s, and using **43 GB less VRAM per GPU**:

<div class="pan2-hero-stats">
  <div class="ph-card"><span class="ph-num">39-67x</span><span class="ph-lbl">faster than 50-step Base PAN 2 on the same 4x GB200</span></div>
  <div class="ph-card"><span class="ph-num">42.57</span><span class="ph-lbl">Physics-IQ Verified (+0.70 over 29.2B 8-step FastPAN2)</span></div>
  <div class="ph-card"><span class="ph-num">5.8x</span><span class="ph-lbl">smaller transformer (67.4 GB down to 11.66 GB)</span></div>
  <div class="ph-card"><span class="ph-num">3.5x RT</span><span class="ph-lbl">5 s in 1.43 s, 10 s in 2.86 s, 15 s in 4.78 s (-43 GB/GPU)</span></div>
</div>

<!-- TODO: Replace with hero 10s / 15s 4-step NVFP4 demo clip -->
<div class="video-embed" style="width: 100%; margin: 1.4rem 0; padding: 2rem 1.5rem; border: 1px dashed var(--border, #d0cfca); border-radius: 8px; text-align: center; opacity: 0.85;">
  <p style="margin: 0 0 0.35rem; font-weight: 650;">[TODO: Hero Video: 4-Step NVFP4 PAN2-Swift, 10 s at 704x1248, rendered in 2.86 s on 4x GB200]</p>
  <p style="margin: 0; font-size: 0.88em;">Drop <code>media/hero-pan2-swift.mp4</code> and <code>media/hero-pan2-swift.jpg</code> here.</p>
</div>

We are releasing three artifacts built together as one stack:

- **PAN2-Swift-4-Step-NVFP4** (`11.66 GB` DiT) — our flagship 4-step unified world model for Blackwell GPUs (GB200, B200/B300, DGX Spark, RTX 5090).
- **PAN2-Swift-4-Step-BF16** (`41.40 GB` DiT) — the same pruned 20.06B 4-step model in BF16 for Hopper, Ada, and Blackwell GPUs.
- **PAN2-Unified-LoRA-SFT** (`1.1 GB`, rank-64 adapter for Base 29.2B PAN 2) — our 4-mode shot-continuation SFT adapter that lifts 50-step Base PAN 2 above raw dense PAN 2 on Physics-IQ (**44.25** vs **43.76** Verified; **43.42** vs **42.66** Original) and served as the adapted teacher behind PAN2-Swift.

{{< table title="Table 1. PAN2-Swift 4-step models versus 50-step Base PAN 2 and 8-step FastPAN2 (704x1248, 24 fps). All timings and VRAM are warm end-to-end medians measured on the exact same 4x GB200 node (text encoding, DiT, 4-GPU parallel Wan2.2 VAE, and host transfer)." >}}
| Model | Fwd | DiT Size | VRAM / GPU | 5 s (121f) | 10 s (241f) | 15 s (361f) | Speedup vs Base (10s / 15s) | Physics-IQ Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 67.4 GB | 88.5-90.6 GB | 56.25 s | 161.83 s | 320.79 s | 1.0x / 1.0x | 43.76 |
| **PAN2 + Unified LoRA SFT (29.2B, 50s)** | 100 | +1.1 GB LoRA | 88.5-90.6 GB | *same as Base* | *same as Base* | *same as Base* | 1.0x / 1.0x | **44.25** |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 67.4 GB | 89.9-92.0 GB | 2.95 s (1.7x RT) | 5.39 s (1.9x RT) | 8.20 s (1.8x RT) | 30.0x / 39.1x | 41.87 |
| **PAN2-Swift-4-Step-BF16** | **4** | 41.4 GB | 74.2-76.8 GB | **1.55 s** (3.2x RT) | **3.37 s** (3.0x RT) | **5.58 s** (2.7x RT) | 48.0x / 57.5x | **42.30** |
| **PAN2-Swift-4-Step-NVFP4** | **4** | **11.66 GB** | **46.5-49.1 GB** | **1.43 s** (3.5x RT) | **2.86 s** (3.5x RT) | **4.78 s** (3.1x RT) | **56.5x / 67.2x** | **42.57** |
{{</ table >}}

Step through the interactive diagram below to see how all 44 blocks shrink from 67.4 GB down to 11.66 GB.

{{< pan2-compression-stepper >}}

---

## 1. Static pruning and exact lossless folding

Before training anything, we measured which parts of PAN 2's 67.4 GB checkpoint actually change the generated video.

{{< image src="img/fig_squares_pan2.svg" alt="Area-scaled tiled squares showing PAN 2 shrinking from 67.4 GB (44 blocks) to 41.4 GB folded BF16 (41 blocks, 1.6x smaller) and 11.66 GB packed NVFP4 (5.8x smaller)." width="100%" title="Figure 1. Transformer disk size drawn strictly to scale by area. Base BF16 (67.4 GB) shrinks to folded BF16 (41.4 GB, 1.6x) and packed NVFP4 (11.66 GB, 5.8x)." >}}

### Choosing the static cuts with a 44-block omission probe

Instead of dropping layers at fixed intervals, we ran a clean 50-step Base PAN 2 rollout and skipped one transformer block at a time across early (step 0), middle (step 24), and late (step 47) noise levels. For each block from 0 to 43, we recorded the relative L2 shift in predicted velocity.

{{< image src="img/fig_block_sensitivity.svg" alt="Bar chart of single-block omission relative L2 sensitivity across all 44 PAN 2 blocks. Blocks 10 (0.064), 11 (0.072), and 8 (0.073) sit at the minimum; anchor blocks 0-2 and 40-43 spike to 0.19-0.46." width="100%" title="Figure 2. Single-block omission sensitivity across all 44 PAN 2 blocks. The three lowest-impact blocks are 10, 11, and 8." >}}

Three findings came straight out of that chart:

- **Input and output anchors are critical.** Skipping block 2 (0.459) or block 43 (0.460) perturbs the velocity 7.2x more than skipping a mid-early block. We never touch blocks 0 to 2 or 40 to 43.
- **The lowest-sensitivity valley sits at blocks 8 to 11.** The four lowest blocks in the whole network are 10 (0.0638), 11 (0.0720), 8 (0.0734), and 9 (0.0747). Rather than cutting four consecutive blocks, we removed blocks 8, 10, and 11 and kept block 9 as a bridge between 7 and 12. That removes 1.91B parameters and leaves 41 blocks.
- **Late text branches barely move.** Every joint-attention block carries a full text attention path and a 134.2M-parameter text FFN. Past layer 32, video tokens still attend to text keys and values, but updating the text hidden state no longer changes the video. Freezing the text stream from original block 32 through 43 (layer 29 after reindexing) fuses text K and V into one projection and deletes text Q, text output projections, text FFNs, and text residuals across all 12 tail blocks. That removes another 2.01B parameters.

### Why we stopped at 20.06B

We tested 10 structural cuts zero-shot on 12 native-resolution (704x1248, 121f) physics prompts before starting distillation.

{{< image src="img/fig_pruning_frontier.svg" alt="Scatter plot of 10 zero-shot architectural cuts plotting parameters removed against VBench aesthetic delta. static3_freeze32 sits at 3.93B removed (-0.01 aesthetic); every larger cut drops below -1.5." width="100%" title="Figure 3. Zero-shot pruning sweep across 10 candidate cuts. Quality stays flat up to static3_freeze32 (3.93B removed), then drops sharply." >}}

Every cut past `static3_freeze32` fell off a cliff. Moving the text freeze just two layers earlier (`static3_freeze30`) dropped VBench aesthetics by 1.97 points. Narrowing text FFNs or combining width and depth cuts dropped aesthetics by 1.55 to 3.51 points. `static3_freeze32` removed 3.93B parameters at -0.01 aesthetic and +0.99 imaging zero-shot.

We also tested two other ideas and left them out of the default path. Low-rank PCA factorization (rank 1,792) on video FFN outputs hurt imaging by 1.64 points and ran slower in FP4 because of skinny GEMMs. Late-step dynamic block skipping (`lateskip5`) helped BF16 latency, but compounded 4-bit error on NVFP4 (-3.22 imaging), so we keep all 41 blocks active on every step.

### Deleting 5.27B more parameters with zero error

Once the inference schedule is fixed to 4 steps, three large modules compute static tensors:

- **Exact AdaLN table folding (-4.18B).** Each block spends 100.7M parameters mapping a single scalar timestep into six modulation vectors. On our fixed 4-step schedule, we precompute those exact modulation vectors into an 8.1 MB GPU lookup table. Approximation error is 0.0.
- **Prompt refiner hoisting (-1.09B off the DiT).** PAN 2's 4-layer `context_refiner` reads only the text prompt, yet runs inside every denoising call. Running it once per clip keeps refiner latency at 5 ms total.
- **Qwen3.5 layer trim (-428M).** PAN 2 reads text hidden states with `skip_layers = 2`, so the final two layers and final norm of the 9B Qwen3.5 encoder are unused (15.87 GB down to 15.02 GB).

Reloading the folded BF16 checkpoint cold from disk matches the unfolded model with 0.0 max absolute difference across all 81.8M decoded RGB pixel values. The active transformer is down to **20.06B parameters (41.40 GB BF16)**.

---

## 2. Sparse video attention with VSA2 at 50% sparsity

Full 3D attention over a 15-second 704x1248 clip scales quadratically with frame count and dominates runtime. We train and serve the pruned backbone with Video Sparse Attention 2 (VSA2), the block-sparse kernel we built for FastH3 and FastPAN2.

VSA2 groups the 3D video latent volume into 128-token spatiotemporal tiles, summarizes each tile with a learned compression gate (`attn.to_gate_compress`), and routes each query tile only to the highest-scoring key tiles plus compressed text keys. A `first/last/last` temporal tile policy anchors attention across clip boundaries so conditioned frames and long rollouts keep consistent lighting and object identity.

FastPAN2 shipped at `VSA2 sp = 0.90` (keeping 10% of attention tiles) to save time across 8 denoising steps. Because **PAN2-Swift** runs in only **4 steps**, we can afford a much richer attention budget while still running ~2x faster than FastPAN2: we train and serve **PAN2-Swift** at **`VSA2 sp = 0.50`** (keeping 5x more attention tiles per step). Keeping half the spatiotemporal attention blocks active sharpens physical contacts, preserves conditioned prefix frames in I2V and video continuation, and still executes all 4 DiT calls for a 5-second clip in **1.06 seconds** on 4x GB200.

---

## 3. Unified 4-mode distillation to 4 steps

PAN 2 is not just a text-to-video generator: world simulation requires seamlessly handling `t2v`, `first_frame` I2V, `continue_shot` (4- or 8-frame causal prefix continuation, the mode tested by Physics-IQ), and `first_last_frame` interpolation from a single set of weights.

{{< pan2-pipeline-animator >}}

Our training pipeline brings all four modes down to 4 steps in four clean stages:

1. **Unified 4-mode Teacher LoRA SFT (+0.49 Verified / +0.76 Orig over raw PAN 2).** Before distilling, we trained a lightweight **1.1 GB rank-64 LoRA** for 500 steps on the 29.2B dense PAN 2 backbone across 50,000 real-world clips spanning all four conditioning masks (`t2v`, `first_frame`, `continue_shot`, `first_last_frame`). Explicitly training on causal multi-frame shot continuation sharpened temporal handoffs, object persistence, and rollout accuracy — pushing our adapted 50-step teacher **past raw dense PAN 2** on Physics-IQ (**44.25** vs **43.76** Verified; **43.42** vs **42.66** Original; Spatio-Temporal IoU **0.2989** vs **0.2816**; MSE **0.00389** vs **0.00440**). This adapted teacher played a critical role in distilling **PAN2-Swift**, allowing the 4-step student to inherit the same strong shot continuity and physical motion consistency rather than losing prefix lock during distillation. We are releasing this **1.1 GB LoRA adapter** alongside PAN2-Swift for anyone who wants a drop-in physics and continuation upgrade on full 50-step Base PAN 2.
2. **PDD warm-start on `static3_freeze32`.** We initialize our pruned 20.06B backbone with pure Parallel Decoding Distillation (PDD) trajectory matching so the remaining 41 blocks heal cleanly around the 3-block cut and `VSA2` tile routing stabilizes before adversarial distribution matching enters.
3. **4-step AnyFlow 2.0 Dynamic Trajectory Rectification (DTR).** Standard piecewise-constant 4-step distillation struggles where PAN 2's `shift = 9.0` noise schedule curves sharply between noise and clean video. We instead expand the warm-started PDD head into **128 continuous curvature bases** inside `proj_out` (using an FSDP2-safe `fuse_pdd_multi` kernel that blends the active basis slice before projection, running 25x faster and saving 1.3 GB VRAM per step) and derive exact shifted-sigma triangular integration weights for PAN 2's `shift = 9.0` schedule. We train across all four world-model conditioning modes with AnyFlow 2.0's antithetic mirror, a full-rank Parameterized Fake Score critic, and a staggered CPU carry buffer.
4. **Zero-overhead 128-to-4 export folding.** On our fixed 4-step schedule (`final_step_size_scale = 0.6`), the four basis mixtures are fixed linear combinations. Folding them at export shrinks `proj_out` 32x, from 201 MB (`[24576, 4096]`) down to 6 MB (`[768, 4096]`), giving a standalone 4-step 41.40 GB BF16 checkpoint that scores **42.30 Physics-IQ Verified** and **75.01 VBench mean7**.

---

## 4. Shrinking to 11.66 GB with 50/50 T2V + I2V NVFP4 QAD

Across all 41 folded blocks, 333 linear layers hold 99.8% of the transformer weights. Quantizing those 333 linears to NVFP4 (4-bit E2M1 weights and activations, FP8 scale per 16 values, and calibrated static tensor scales) drops the transformer from **41.40 GB to 11.66 GB** (`5.8x` smaller than Base PAN 2), leaving just 17.9 MB of BF16 norms, embeddings, and lookup tables.

Because PAN2-Swift serves both T2V and image/video-conditioned world simulation, calibrating and distilling FP4 strictly on T2V prompts leaves I2V activation ranges under-covered. We therefore built a **balanced 50% T2V + 50% clean non-benchmark I2V** calibration set (64 prompts) and trajectory cache (128 train + 8 validation trajectories, strictly disjoint from all evaluation benchmarks).

We then ran **150 steps (~45 minutes on 4x GB200)** of streaming per-block reconstruction QAD: each NVFP4 block matches its frozen BF16 teacher block locally on exact teacher inputs at `VSA2 sp = 0.50`, then frees its activations immediately. Streaming local reconstruction cut validation block reconstruction error by **33.6%** (`0.0268 -> 0.0178`), cut relative velocity error nearly in half (`1.141% -> 0.652%`), and reduced free-rollout endpoint drift by **17.7%** (`0.3046 -> 0.2508` at step 75, exported as our shipped checkpoint). Backpropagating straight-through gradients end-to-end across all 41 blocks increased rollout drift, so local block reconstruction is both faster and cleaner.

<div class="pan2-note">
  <strong>Strict cold-reload NVFP4 QAD results:</strong> Loaded directly from the 11.66 GB packed safetensors checkpoint, <strong>PAN2-Swift-4-Step-NVFP4</strong> actually <strong>beats its own 41.4 GB BF16 teacher on Physics-IQ</strong> (<strong>42.57</strong> vs <strong>42.30</strong> Verified; <strong>41.31</strong> vs <strong>40.84</strong> Original), cuts MSE from <code>0.00474</code> to <code>0.00464</code>, matches BF16 on 7-dim VBench (<strong>74.90</strong> vs <strong>75.01</strong>, restoring subject consistency from 88.06 PTQ to 88.88), and cuts VRAM by <strong>27.6 GB per GPU</strong> on 4x GB200 (and 29.7 GiB on single GPU).
</div>

---

## 5. Physics and visual quality benchmarks

### Physics-IQ (198 videos, single-encode, seed 42)

We evaluate physical world-simulation accuracy on the full 198-video [Physics-IQ](https://physics-iq.github.io/) benchmark (66 real-world scenarios across collisions, fluids, optics, magnetism, and thermodynamics, 3 camera views each, conditioned on real prefix frames via `continue_shot`), reporting both **Physics-IQ Verified** (`final_score_view`) and **Physics-IQ Original** (`final_score_orig`) under the exact same single-encode evaluation protocol:

{{< table title="Table 2. Full 198-video Physics-IQ evaluation (seed 42, single-encode). PAN2-Swift-4-Step-NVFP4 beats unpruned 29.2B 8-step FastPAN2 on Verified score in half the steps and 5.8x less DiT storage, and closes within 1.19 points of 100-forward dense Base PAN 2." >}}
| Model | Fwd | DiT Size | Physics-IQ Verified | Physics-IQ Orig | Spatio-Temp IoU | Spatial IoU | Weighted Spatial | MSE (lower better) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAN2 + Unified LoRA SFT (29.2B, 50s)** | 100 | +1.1 GB LoRA | **44.25** | **43.42** | **0.2989** | **0.5990** | **0.4162** | **0.00389** |
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 67.4 GB | 43.76 | 42.66 | 0.2816 | 0.5981 | 0.4133 | 0.00440 |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 67.4 GB | 41.87 | 42.13 | 0.2641 | 0.6020 | 0.4124 | 0.00493 |
| **PAN2-Swift-4-Step-BF16** *(20.06B, sp=0.50)* | **4** | 41.4 GB | **42.30** | 40.84 | **0.2767** | 0.5745 | 0.3883 | 0.00474 |
| **PAN2-Swift-4-Step-NVFP4** *(11.66 GB, QAD)* | **4** | **11.66 GB** | **42.57** | **41.31** | **0.2714** | **0.5848** | **0.3970** | **0.00464** |
{{</ table >}}

Two details stand out in Table 2:
1. **Half the steps, higher physics score.** Compared against unpruned 29.2B 8-step `IFM/FastPAN2`, 4-step **PAN2-Swift NVFP4** improves Physics-IQ Verified by **+0.70 points** (`42.57` vs `41.87`), improves spatiotemporal IoU (`0.2714` vs `0.2641`), and cuts pixel MSE (`0.00464` vs `0.00493`) while running 2x faster in 11.66 GB.
2. **NVFP4 QAD lifts BF16 on physics.** Balanced 50/50 T2V+I2V block-reconstruction QAD adds **+0.27 Verified** and **+0.47 Original** over our own 41.4 GB BF16 checkpoint, lifting Spatial IoU (`+0.0103`), Weighted Spatial IoU (`+0.0087`), and MSE (`0.00474 -> 0.00464`).

### Visual fidelity on native-resolution VBench (704x1248, 121f)

On our 12-clip native-resolution VBench suite (704x1248, 5 s), strict cold-reloaded **PAN2-Swift NVFP4 QAD** matches its 41.4 GB BF16 teacher within **0.11 points** across 7 dimensions while recovering the subject consistency drop from raw PTQ (`88.06 -> 88.88`) and cutting single-GPU peak memory by **29.7 GiB** (`85.73 -> 56.03 GiB`):

{{< table title="Table 3. 7-dimension VBench on native12 (704x1248, 121f, 4-step PAN2-Swift, VSA2 sp=0.50). Single-GPU warm timing and peak VRAM measured on 1x GB200." >}}
| Precision | DiT Size | 1x GB200 VRAM | mean7 | Subject | Background | Flicker | Motion | Aesthetic | Imaging | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAN2-Swift-4-Step-BF16** | 41.4 GB | 85.73 GiB | **75.01** | 88.89 | 94.68 | 98.25 | 99.38 | 51.63 | 66.05 | 26.19 |
| *NVFP4 Raw PTQ (64-prompt calib)* | 11.66 GB | 56.03 GiB | 74.86 | 88.06 | 94.41 | 98.32 | 99.32 | 52.39 | 65.55 | 26.00 |
| **PAN2-Swift-4-Step-NVFP4 (QAD)** | **11.66 GB** | **56.03 GiB** | **74.90** | **88.88** | **94.54** | **98.31** | **99.34** | **51.82** | **65.21** | **26.21** |
{{</ table >}}

### World Models' Last Exam in Physics (PLE) *(BF16 pending)*

We also evaluate on the 160-clip **World Models' Last Exam in Physics** (`phys-last-exam`, 40 tasks x 4 seeds, judged by `Qwen3.6-27B`). On the completed runs (`PAN2-Swift-4-Step-BF16` is queued next):

{{< table title="Table 4a. World Models' Last Exam in Physics (PLE, 160 clips, Qwen3.6-27B judge). Consistency pass rate and physics score across evaluated clips." >}}
| Model | Fwd | Evaluated / 160 | Total Mean | Consistency Mean (Pass) | Physics (Attempted) |
|---|---:|---:|---:|---:|---:|
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 146 / 160 | 0.5098 | 0.9325 (87.0%) | 0.5003 |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 149 / 160 | 0.4893 | 0.9376 (89.9%) | 0.4561 |
| **PAN2-Swift-4-Step-NVFP4** *(11.66 GB, QAD)* | **4** | 139 / 160 | **0.4144** | 0.9022 (83.5%) | 0.3935 |
| **PAN2-Swift-4-Step-BF16** *(41.4 GB)* | **4** | *running* | *TODO* | *TODO* | *TODO* |
{{</ table >}}

---

## 6. Reaching 3.5x real time on four GB200 GPUs

Once 4 DiT calls take just **1.06 seconds** for a 5-second 704x1248 clip, everything outside the matmuls becomes a major share of wall-clock latency.

{{< image src="img/fig_latency_4gpu.svg" alt="Grouped bar chart of 4x GB200 warm end-to-end latency across 5s, 10s, and 15s clips comparing Official FastPAN2 (8s, sp=0.90) with PAN2-Swift 4-Step BF16 and NVFP4 (sp=0.50). PAN2-Swift NVFP4 runs in 1.43 s (5s, 3.5x RT), 2.86 s (10s, 3.5x RT), and 4.78 s (15s, 3.1x RT)." width="100%" title="Figure 4. Warm end-to-end latency on the same 4x GB200 node (704x1248, 24 fps). PAN2-Swift NVFP4 runs 2.06x faster than 8-step FastPAN2 at 5 s and 1.88x faster at 10 s while using 43 GB less VRAM per GPU." >}}

{{< image src="img/fig_breakdown_4step.svg" alt="Stacked stage breakdown of PAN2-Swift 4-Step NVFP4 on 4x GB200: 5s is 1.43 s (DiT 1.06 s, VAE 0.19 s, text 0.15 s, prep+D2H 0.04 s); 10s is 2.86 s (DiT 2.25 s, VAE 0.39 s, text 0.15 s, prep+D2H 0.08 s); 15s is 4.78 s (DiT 3.93 s, VAE 0.59 s, text 0.15 s, prep+D2H 0.12 s)." width="100%" title="Figure 5. Stage breakdown for PAN2-Swift 4-Step NVFP4 on four GB200 GPUs. The hoisted refiner takes 5 ms and pinned NVLink-C2C D2H takes 4 to 11 ms." >}}

Five runtime changes (packaged outside FastVideo with zero source edits) bring **PAN2-Swift NVFP4** to **1.43 s (5 s)**, **2.86 s (10 s)**, and **4.78 s (15 s)** at 54 dB lossless parity:

- **Fused NVLink5 Ulysses All-to-All.** Replacing NCCL `AllToAll4D` launches with direct NVLink5 P2P copies eliminates communication launch overhead across all 41 transformer blocks.
- **Per-shape Blackwell FP4 kernel dispatch.** Benchmarking FlashInfer 0.7.1 on GB200 showed `backend="auto"` leaving 13% to 45% on the table. Routing `ff.fc_in` to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass` recovers all of it.
- **Shared QKV and gate input.** `attn.to_qkv` and `attn.to_gate_compress` read the exact same normalized tensor, so we fuse them in BF16 and quantize once in NVFP4.
- **Rank-0 BF16 parallel VAE and pinned C2C transfer.** Keeping decoded BF16 frames on rank 0, converting to `uint8` on GPU, and copying into a persistent pinned buffer over Grace-Blackwell's 900 GB/s NVLink-C2C cuts host copy time from 704 ms down to **4 ms (5 s) / 7 ms (10 s) / 11 ms (15 s)**.
- **Compiled text encoder only.** Running `torch.compile(dynamic=True)` on Qwen3.5 cuts text encoding from 375 ms down to **151-155 ms**. Compiling the DiT around VSA2 adds graph breaks and +95 ms, so the DiT stays in eager mode.

One pitfall worth flagging for anyone benchmarking FastVideo: `ForwardBatch` defaults `VSA_sparsity` to `0.0` (dense attention). Always pass the trained sparsity (`0.50` for **PAN2-Swift**) explicitly into `ForwardBatch` so VSA2 block-sparse routing actually activates.

---

## 7. Side-by-side video gallery (TODO)

<!-- TODO: Drop in synchronized side-by-side MP4 comparisons + posters for 4-5 prompts:
     Base PAN 2 (100 fwd) | FastPAN2 (29.2B, 8 fwd) | PAN2-Swift 4-Step BF16 | PAN2-Swift 4-Step NVFP4
-->
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 1rem; margin: 1.2rem 0;">
  <div style="padding: 1.8rem 1rem; border: 1px dashed var(--border, #d0cfca); border-radius: 8px; text-align: center; opacity: 0.82;">
    <strong>[TODO: Comparison 1 - Physics-IQ Rollouts]</strong><br>
    <span style="font-size: 0.85em;">Base PAN 2 (100 fwd) vs FastPAN2 (29.2B, 8 fwd) vs PAN2-Swift (4-step NVFP4)</span>
  </div>
  <div style="padding: 1.8rem 1rem; border: 1px dashed var(--border, #d0cfca); border-radius: 8px; text-align: center; opacity: 0.82;">
    <strong>[TODO: Comparison 2 - Unified 4 Modes]</strong><br>
    <span style="font-size: 0.85em;">T2V, First-Frame I2V, Video Continuation, and First+Last Frame from one 11.66 GB checkpoint</span>
  </div>
  <div style="padding: 1.8rem 1rem; border: 1px dashed var(--border, #d0cfca); border-radius: 8px; text-align: center; opacity: 0.82;">
    <strong>[TODO: 15-Second World Simulation Reel]</strong><br>
    <span style="font-size: 0.85em;">361 frames at 704x1248 generated in 4.78 s on 4x GB200</span>
  </div>
</div>

---

## 8. Running locally on DGX Spark and RTX 5090 (TODO)

At 11.66 GB, the packed NVFP4 transformer fits comfortably on desktop Blackwell hardware, following the same deployment path as [FastH3 on RTX and DGX Spark](/blogs/fasth3-rtx/):

- **NVIDIA DGX Spark (128 GB unified memory).** All weights (11.66 GB NVFP4 DiT, 15.0 GB trimmed Qwen3.5 encoder, hoisted refiner, and Wan2.2 VAE) stay resident in memory with zero offloading.
- **NVIDIA RTX 5090 (32 GB VRAM).** All 41 NVFP4 blocks stay on GPU with ~20 GB left for activations and KV cache, while Qwen3.5 loads only for prompt encoding.

<!-- TODO: Populate 1x DGX Spark, 2x DGX Spark, and RTX 5090 timings + local demo clips -->
{{< table title="Table 4. Local Blackwell hardware benchmarks (TODO: 5 s and 10 s clips at 704x1248, 24 fps)." >}}
| Machine | Memory | Weight Layout | 4-Step NVFP4 (5 s) | 4-Step NVFP4 (10 s) |
|---|---|---|---:|---:|
| **1x NVIDIA DGX Spark** | 128 GB unified | Fully resident (~29.8 GB) | *TODO* | *TODO* |
| **2x NVIDIA DGX Spark** | 256 GB unified | SP = 2, fully resident | *TODO* | *TODO* |
| **NVIDIA RTX 5090** | 32 GB VRAM | 11.66 GB DiT resident; text offloaded | *TODO* | *TODO* |
{{</ table >}}

---

## Try it

```bash
# PAN2-Swift 4-Step NVFP4 on 4x GB200 (1.43 s at 5 s, 2.86 s at 10 s, 4.78 s at 15 s)
# TODO: finalize public FastVideo CLI flags before publishing
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 bench_pan2_4gpu_realtime.py \
  --model FastVideo/FastVideo-PAN2-Swift-4-Step-NVFP4 --packed-nvfp4 \
  --durations 5,10,15 --ulysses-a2a auto --nvfp4-backend smart \
  --share-qkv-gate --fast-vae-rank0 --compile-text
```

| Model | Precision | Size | Hugging Face |
|---|---|---:|---|
| **PAN2-Swift-4-Step-NVFP4** | NVFP4 QAD (Blackwell FP4) | 11.66 GB DiT | `FastVideo/FastVideo-PAN2-Swift-4-Step-NVFP4` *(private pre-release)* |
| **PAN2-Swift-4-Step-BF16** | Folded BF16 | 41.40 GB DiT | `FastVideo/FastVideo-PAN2-Swift-4-Step-BF16` *(private pre-release)* |
| **PAN2-Unified-LoRA-SFT** | Rank-64 BF16 LoRA (for Base PAN 2) | 1.1 GB adapter | *TODO: FastVideo HF upload* |

## Limitations

- **Blackwell required for NVFP4.** The 11.66 GB packed checkpoint uses native FP4 Tensor Cores (GB200, B200/B300, RTX 5090, DGX Spark). Hopper and older GPUs should use the 41.4 GB folded BF16 checkpoint.
- **Fixed 4-step schedule on folded exports.** Pre-folding the 4-step AdaLN lookup table and the 128-to-4 AnyFlow 2.0 output head locks exported checkpoints to 4 steps for zero-overhead serving.
- **Remaining benchmarks in progress.** World Models' Last Exam in Physics (`phys-last-exam`) for BF16, side-by-side comparison videos, and local DGX Spark / RTX 5090 numbers are in progress and will be finalized before public launch.

## Acknowledgements

This work builds on [**PAN 2**](https://arxiv.org/html/2611.38268v1) ("PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning", PAN Team at IFM, MBZUAI, and Carnegie Mellon University; Chen, Deng, Feng, Gu, Gwilliam, Liu, Xu, Liu, Xing et al.). We thank the PAN 2 authors for open-sourcing the model, its Generative Latent Prediction framework, and its evaluation suite.

We also build on [FastPAN2](/blogs/fastpan2/), NVIDIA FastGen's Parallel Decoding Distillation, AnyFlow 2.0 Dynamic Trajectory Rectification, and FlashInfer's Blackwell FP4 kernels. We thank the [vLLM project](https://vllm.ai/), [NVIDIA](https://www.nvidia.com/en-us/), and [MBZUAI](https://mbzuai.ac.ae/) for their support of FastVideo.

## FastVideo team

**Contributor:** [Aryan Kumar](https://github.com/aryan5v)
<a href="https://github.com/aryan5v" aria-label="Aryan Kumar GitHub"><i class="fab fa-github"></i></a>
<a href="https://www.linkedin.com/in/aryan-kumar01" aria-label="Aryan Kumar LinkedIn"><i class="fab fa-linkedin"></i></a>
<a href="https://x.com/aryan_xv" aria-label="Aryan Kumar X"><i class="fab fa-x-twitter"></i></a>  
**Tech lead:** [Will Lin](https://github.com/SolitaryThinker)
<a href="https://github.com/SolitaryThinker" aria-label="Will Lin GitHub"><i class="fab fa-github"></i></a>
<a href="https://www.linkedin.com/in/will-lin-294920100" aria-label="Will Lin LinkedIn"><i class="fab fa-linkedin"></i></a>
<a href="https://x.com/wlsaidhi" aria-label="Will Lin X"><i class="fab fa-x-twitter"></i></a>  
**Advisor:** [Hao Zhang](https://github.com/zhisbug)
<a href="https://github.com/zhisbug" aria-label="Hao Zhang GitHub"><i class="fab fa-github"></i></a>
<a href="https://www.linkedin.com/in/haozhangml" aria-label="Hao Zhang LinkedIn"><i class="fab fa-linkedin"></i></a>
<a href="https://x.com/haozhangml" aria-label="Hao Zhang X"><i class="fab fa-x-twitter"></i></a>

<style>
.pan2-article .pan2-hero-stats { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:10px; margin:1.35rem 0 1.55rem; }
@media (max-width:680px){ .pan2-article .pan2-hero-stats{ grid-template-columns:repeat(2, minmax(0,1fr)); } }
.pan2-article .ph-card { background:transparent; border:1px solid var(--border, #e5e5e2); border-radius:8px; padding:12px 13px; }
body.dark .pan2-article .ph-card, .dark .pan2-article .ph-card { border-color:#2b2d33; }
@media (prefers-color-scheme:dark){ body:not(.light) .pan2-article .ph-card{ border-color:#2b2d33; } }
.pan2-article .ph-num { display:block; font-size:1.45rem; font-weight:750; line-height:1.15; letter-spacing:-0.025em; color:var(--primary, #161615); }
body.dark .pan2-article .ph-num, .dark .pan2-article .ph-num { color:#ededeb; }
.pan2-article .ph-lbl { display:block; font-size:0.78rem; line-height:1.38; margin-top:5px; color:var(--secondary, #666661); }
.pan2-article .pan2-note { margin:1.1rem 0; padding:11px 14px; border:1px solid var(--border, #e5e5e2); border-radius:8px; font-size:0.9rem; line-height:1.5; }
body.dark .pan2-article .pan2-note, .dark .pan2-article .pan2-note { border-color:#2b2d33; }
.pan2-article .video-embed { border:1px dashed var(--border, #d0cfca) !important; border-radius:8px !important; }
.post-single .entry-cover { max-width: 760px; margin: 0 auto 1.6rem; }
.post-single .entry-cover img { border-radius: 10px; display: block; margin: 0 auto; }
</style>
