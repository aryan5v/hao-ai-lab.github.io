+++
title = "PAN2-Flash: A Fast, End-to-End World-Model Stack"
description = "Shrinking the entire PAN 2 world-model stack from 106.3 GB and ~191 s down to 33.6 GB and ~3.3 s on 1x GB200 (1.43 s on 4x GB200) via a 4-step 11.66 GB NVFP4 DiT, FastVAE-1 with live previews, a 261M Inkling encoder bridge, and Wren-1."
date = 2026-12-18T00:00:00-08:00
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
url = "/blogs/pan2-flash/"
[cover]
    image = "img/cover.png"
    alt = "Hero frame from 4-step NVFP4 PAN2-Flash"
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
  1. Add 1x/2x DGX Spark and RTX 5090 end-to-end timings + local video gallery.
  2. Flip Hugging Face repos public and finalize upstream FastVideo CLI commands.
-->

[PAN 2](https://arxiv.org/html/2611.38268v1) ("Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning", PAN Team at IFM, MBZUAI, and CMU) pairs a conceptual world planner that predicts the next state as time-grounded JSON with a 29.2B-parameter diffusion transformer rendering the perceptual state through a 48-channel causal Wan2.2 VAE.

That architecture gives PAN 2 strong physical intuition across collisions, fluids, optics, and multi-object interactions across four conditioning modes: text-to-video (`t2v`), first-frame image-to-video (`first_frame`), video continuation (`continue_shot`), and first-and-last-frame interpolation (`first_last_frame`). Running the full stack is expensive: Standard PAN 2 requires **106.27 GB** of unique weights (director + 15.87 GB Qwen3.5 text encoder + 67.37 GB DiT + 2.82 GB Wan2.2 VAE), evaluates the 29.2B transformer 100 times per clip (50 Euler steps at CFG 2.5), and takes **~191 seconds** for a single 5-second clip on 1x GB200 (**56.25 s** on 4x GB200).

In [FastPAN2](/blogs/fastpan2/), we reduced 100 forwards to 8 sparse forwards while keeping all 29.2B parameters and the surrounding encoder/decoder stack unchanged. With **PAN2-Flash**, we rebuilt **all four stages of the world-model stack**:

1. **PAN2-Flash 4-Step DiT (`11.66 GB` NVFP4 / `41.40 GB` BF16):** static pruning and exact lossless weight folding (`29.2B -> 20.06B`), `VSA2` sparse attention at 50% sparsity, unified 4-mode teacher adaptation + 4-step AnyFlow 2.0 Dynamic Trajectory Rectification (DTR), and balanced 50/50 T2V+I2V NVFP4 Quantization-Aware Distillation (QAD).
2. **FastVAE-1 (`0.2.0a2` + Live Previews):** a 43.1M-parameter (`86 MB` BF16) decoder-only drop-in on Wan2.2's exact 48-channel latents that decodes **14.4x faster** (`54 ms` vs `779 ms`), cuts peak VRAM by **17 GB**, and streams zero-leak live moving previews in **1.2 s** while denoising runs.
3. **Encoder Bridge (`inkling-pan2-bridge-r2`):** a 261.3M-parameter (`0.52 GB`) span-aligned bridge that reads frozen hidden states directly from the resident Inkling planner (LoRA off, KV cleared), dropping the entire **15.87 GB Qwen3.5** text encoder with zero diffusion retraining.
4. **Wren-1 (`R13`):** a physics-trained conceptual world planner on `Inkling-2-Mini-Base` (rank-16 LoRA across its 12 recurrent shared layers x 3 visits) reaching **77.8%** on our 288-question forced-choice physics probe (**+7.6 pts** over released Mini chat, **2x** whole groups), **0 retries** across all 198 Physics-IQ plans, and **0.398** RBench task mean on Flash.

<div class="pan2-hero-stats">
  <div class="ph-card"><span class="ph-num">39-67x</span><span class="ph-lbl">faster DiT on 4x GB200 (1.43 s 5 s / 2.86 s 10 s / 4.78 s 15 s)</span></div>
  <div class="ph-card"><span class="ph-num">42.57</span><span class="ph-lbl">Physics-IQ Verified (+0.70 over 29.2B 8-step FastPAN2)</span></div>
  <div class="ph-card"><span class="ph-num">−68.4%</span><span class="ph-lbl">full-stack unique weights (106.3 GB down to 33.6 GB)</span></div>
  <div class="ph-card"><span class="ph-num">~3.3 s</span><span class="ph-lbl">end-to-end 5 s on 1x GB200 (vs ~191 s, 1.2 s Live preview)</span></div>
</div>

<div class="video-embed" style="width: 100%; margin: 1.4rem 0;">
  <video src="media/hero-pan2-flash.mp4" poster="img/cover.png" controls autoplay muted loop playsinline preload="metadata" style="width: 100%; border-radius: 10px; display: block;"></video>
  <p style="margin: 0.45rem 0 0; font-size: 0.85em; opacity: 0.8; text-align: center;">PAN2-Flash 4-Step NVFP4 (11.66 GB DiT, 704x1248 @ 24 fps): 5 s in 1.43 s, 10 s in 2.86 s, 15 s in 4.78 s on 4x GB200.</p>
</div>

We are releasing the PAN2-Flash stack as modular artifacts that can be used individually or together:

- **PAN2-Flash-4-Step-NVFP4** (`11.66 GB` DiT) — flagship 4-step unified world model for Blackwell GPUs (GB200, B200/B300, DGX Spark, RTX 5090).
- **PAN2-Flash-4-Step-BF16** (`41.40 GB` DiT) — the same pruned 20.06B 4-step model in BF16 for Hopper, Ada, and Blackwell GPUs.
- **PAN2-Unified-LoRA-SFT** (`1.1 GB`, rank-64 adapter for Base 29.2B PAN 2) — our 4-mode shot-continuation SFT adapter that lifts 50-step Base PAN 2 above raw dense PAN 2 on Physics-IQ (**44.25** vs **43.76** Verified; **43.42** vs **42.66** Original) and served as the adapted teacher behind PAN2-Flash.
- **FastVAE-1 (`0.2.0a2` + Live)**, **Encoder Bridge (`inkling-pan2-bridge-r2`)**, and **Wren-1 (`R13`)** — companion preview components that shrink the full end-to-end pipeline from `106.27 GB` / `~191 s` down to `33.56 GB` / `~3.3 s` on a single GB200.

{{< table title="Table 1. PAN2-Flash 4-step models versus 50-step Base PAN 2 and 8-step FastPAN2 (704x1248, 24 fps). All timings and VRAM are warm end-to-end medians measured on the exact same 4x GB200 node (text encoding, DiT, 4-GPU parallel Wan2.2 VAE, and host transfer)." >}}
| Model | Fwd | DiT Size | VRAM / GPU | 5 s (121f) | 10 s (241f) | 15 s (361f) | Speedup vs Base (10s / 15s) | Physics-IQ Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 67.4 GB | 88.5-90.6 GB | 56.25 s | 161.83 s | 320.79 s | 1.0x / 1.0x | 43.76 |
| **PAN2 + Unified LoRA SFT (29.2B, 50s)** | 100 | +1.1 GB LoRA | 88.5-90.6 GB | *same as Base* | *same as Base* | *same as Base* | 1.0x / 1.0x | **44.25** |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 67.4 GB | 89.9-92.0 GB | 2.95 s (1.7x RT) | 5.39 s (1.9x RT) | 8.20 s (1.8x RT) | 30.0x / 39.1x | 41.87 |
| **PAN2-Flash-4-Step-BF16** | **4** | 41.4 GB | 74.2-76.8 GB | **1.55 s** (3.2x RT) | **3.37 s** (3.0x RT) | **5.58 s** (2.7x RT) | 48.0x / 57.5x | **42.30** |
| **PAN2-Flash-4-Step-NVFP4** | **4** | **11.66 GB** | **46.5-49.1 GB** | **1.43 s** (3.5x RT) | **2.86 s** (3.5x RT) | **4.78 s** (3.1x RT) | **56.5x / 67.2x** | **42.57** |
{{</ table >}}

Step through the interactive diagram below to see how all 44 DiT blocks shrink from 67.4 GB down to 11.66 GB.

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
- **The lowest-sensitivity valley sits at blocks 8 to 11.** The four lowest blocks in the whole network are 10 (0.0638), 11 (0.0720), 8 (0.0734), and 9 (0.0747). Rather than cutting four consecutive blocks (which crossed the quality knee at `-1.34` aesthetic / `-1.33` imaging), we removed blocks 8, 10, and 11 and kept block 9 as a bridge between 7 and 12. That removes 1.91B parameters and leaves 41 blocks.
- **Late text branches barely move.** Every joint-attention block carries a full text attention path and a 134.2M-parameter text FFN. Past layer 32, video tokens still attend to text keys and values, but updating the text hidden state no longer changes the video. Freezing the text stream from original block 32 through 43 (layer 29 after reindexing) fuses text K and V into one projection and deletes text Q, text output projections, text FFNs, and text residuals across all 12 tail blocks. That removes another 2.01B parameters.

### Why we stopped at 20.06B

We tested 10 structural cuts zero-shot on 12 native-resolution (704x1248, 121f) physics prompts before starting distillation.

{{< image src="img/fig_pruning_frontier.svg" alt="Scatter plot of 10 zero-shot architectural cuts plotting parameters removed against VBench aesthetic delta. static3_freeze32 sits at 3.93B removed (-0.01 aesthetic); every larger cut drops below -1.5." width="100%" title="Figure 3. Zero-shot pruning sweep across 10 candidate cuts. Quality stays flat up to static3_freeze32 (3.93B removed), then drops sharply." >}}

Every cut past `static3_freeze32` fell off a cliff. Moving the text freeze just two layers earlier (`static3_freeze30`) dropped VBench aesthetics by 1.97 points. Narrowing text FFNs or combining width and depth cuts dropped aesthetics by 1.55 to 3.51 points. `static3_freeze32` removed 3.93B parameters at -0.01 aesthetic and +0.99 imaging zero-shot.

We also tested two other ideas and left them out of the default path. Low-rank PCA factorization (rank 1,792) on video FFN outputs hurt imaging by 1.64 points and ran slower in FP4 because of skinny GEMMs. Late-step dynamic block skipping (`lateskip5`, available as an opt-in inference flag for BF16) helped BF16 latency, but compounded 4-bit error on NVFP4 (-3.22 imaging), so we keep all 41 blocks active on every step by default.

### Deleting 5.27B more parameters with zero error

Once the inference schedule is fixed to 4 steps, three large modules compute static tensors:

- **Exact AdaLN table folding (-4.18B).** Each block spends 100.7M parameters mapping a single scalar timestep into six modulation vectors. On our fixed 4-step schedule, we precompute those exact modulation vectors (at batch size 1 to match cuBLAS kernel selection bit-for-bit) into an 8.1 MB GPU lookup table. Approximation error is 0.0.
- **Prompt refiner hoisting (-1.09B off the DiT).** PAN 2's 4-layer `context_refiner` reads only the text prompt, yet runs inside every denoising call. Running it once per clip keeps refiner latency at 5 ms total.
- **Qwen3.5 layer trim (-428M).** When serving with Qwen3.5, PAN 2 reads text hidden states with `skip_layers = 2`, so the final two layers and final norm of the 9B encoder are unused (15.87 GB down to 15.02 GB).

Reloading the folded BF16 checkpoint cold from disk matches the unfolded model with 0.0 max absolute difference across all 81.8M decoded RGB pixel values. The active transformer is down to **20.06B parameters (41.40 GB BF16)**.

---

## 2. Sparse video attention with VSA2 at 50% sparsity

Full 3D attention over a 15-second 704x1248 clip scales quadratically with frame count and dominates runtime. We train and serve the pruned backbone with Video Sparse Attention 2 (VSA2), the block-sparse kernel we built for FastH3 and FastPAN2.

VSA2 groups the 3D video latent volume into 128-token spatiotemporal tiles, summarizes each tile with a learned compression gate (`attn.to_gate_compress`), and routes each query tile only to the highest-scoring key tiles plus compressed text keys. A `first/last/last` temporal tile policy anchors attention across clip boundaries so conditioned frames and long rollouts keep consistent lighting and object identity.

FastPAN2 shipped at `VSA2 sp = 0.90` (keeping 10% of attention tiles) to save time across 8 denoising steps. Because **PAN2-Flash** runs in only **4 steps**, we can afford a much richer attention budget while still running ~2x faster than FastPAN2: we train and serve **PAN2-Flash** at **`VSA2 sp = 0.50`** (keeping 5x more attention tiles per step). Keeping half the spatiotemporal attention blocks active sharpens physical contacts, preserves conditioned prefix frames in I2V and video continuation, and still executes all 4 DiT calls for a 5-second clip in **1.06 seconds** on 4x GB200.

---

## 3. Unified 4-mode distillation to 4 steps

PAN 2 is not just a text-to-video generator: world simulation requires seamlessly handling `t2v`, `first_frame` I2V, `continue_shot` (4- or 8-frame causal prefix continuation, the mode tested by Physics-IQ), and `first_last_frame` interpolation from a single set of weights.

{{< pan2-pipeline-animator >}}

Our training pipeline brings all four modes down to 4 steps in four stages (~721 total GPU-hours across 1-2 nodes):

1. **Data cleaning + Unified 4-mode Teacher LoRA SFT (+0.49 Verified / +0.76 Orig over raw PAN 2).** Raw Base PAN 2 struggled to hold multi-frame prefixes in `continue_shot`, drifting within 0.25 s. We first cleaned a 51k -> 23k real-world clip pool and filtered **582 hard cuts** using frozen **DINOv3** semantic cosine drops, then trained a **1.1 GB rank-64 LoRA** for 500 steps across all four conditioning masks (`40% continue_shot`, `30% first_frame`, `25% t2v`, `5% first_last_frame`) with 2x boundary loss. Prefix PSNR jumped from **19.2 -> 33.6 dB** (4-latent) and **15.4 -> 31.2 dB** (8-latent), pushing our adapted 50-step teacher past raw dense PAN 2 on Physics-IQ (**44.25** vs **43.76** Verified; **43.42** vs **42.66** Original; Spatio-Temporal IoU **0.2989** vs **0.2816**; MSE **0.00389** vs **0.00440**).
2. **PDD warm-start on `static3_freeze32`.** We initialize our pruned 20.06B backbone with pure Parallel Decoding Distillation (PDD, 32 heads) so the remaining 41 blocks heal cleanly around the 3-block cut and `VSA2` tile routing stabilizes before adversarial distribution matching enters.
3. **4-step AnyFlow 2.0 Dynamic Trajectory Rectification (DTR).** Standard piecewise-constant 4-step distillation struggles where PAN 2's `shift = 9.0` noise schedule curves sharply between noise and clean video. We expand the warm-started PDD head into **128 continuous curvature bases** inside `proj_out` (using an FSDP2-safe `fuse_pdd_multi` kernel that blends the active basis slice before projection, running 25x faster and saving 1.3 GB VRAM per step) and derive exact shifted-sigma triangular integration weights for `shift = 9.0`. We train across all four conditioning modes with masked teacher CFG (`1.0` on conditioned prefix frames), 2x boundary loss, stratified real anchors (`1/7`), AnyFlow 2.0's antithetic mirror, a full-rank FP32 Parameterized Fake Score critic, and a staggered CPU carry buffer.
4. **Zero-overhead 128-to-4 export folding.** On our fixed 4-step schedule (`final_step_size_scale = 0.6`), the four basis mixtures are fixed linear combinations. Folding them at export shrinks `proj_out` 32x, from 201 MB (`[24576, 4096]`) down to 6 MB (`[768, 4096]`), giving a standalone 4-step 41.40 GB BF16 checkpoint that scores **42.30 Physics-IQ Verified** and **75.01 VBench mean7**.

---

## 4. Shrinking to 11.66 GB with 50/50 T2V + I2V NVFP4 QAD

Across all 41 folded blocks, 333 linear layers hold 99.8% of the transformer weights. Quantizing those 333 linears to NVFP4 (4-bit E2M1 weights and activations, FP8 scale per 16 values, and calibrated static tensor scales — PAN 2's peak activation is only `121` vs `>2,688` in H3) drops the transformer from **41.40 GB to 11.66 GB** (`5.8x` smaller than Base PAN 2), leaving just 17.9 MB of BF16 norms, embeddings, and lookup tables.

Because PAN2-Flash serves both T2V and image/video-conditioned world simulation, calibrating and distilling FP4 strictly on T2V prompts leaves I2V activation ranges under-covered. We built a **balanced 50% T2V + 50% clean non-benchmark I2V** calibration set (64 prompts) and trajectory cache (128 train + 8 validation trajectories, strictly disjoint from all evaluation benchmarks).

We then ran **150 steps (~45 minutes on 4x GB200)** of streaming per-block reconstruction QAD: each NVFP4 block matches its frozen BF16 teacher block locally on exact teacher inputs at `VSA2 sp = 0.50`, then frees its activations immediately. Streaming local reconstruction cut validation block reconstruction error by **33.6%** (`0.0268 -> 0.0178`), cut relative velocity error nearly in half (`1.141% -> 0.652%`), and reduced free-rollout endpoint drift by **17.7%** (`0.3046 -> 0.2508`). Backpropagating straight-through gradients end-to-end across all 41 blocks increased rollout drift, so local block reconstruction is both faster and cleaner.

<div class="pan2-note">
  <strong>Strict cold-reload NVFP4 QAD results:</strong> Loaded directly from the 11.66 GB packed safetensors checkpoint, <strong>PAN2-Flash-4-Step-NVFP4</strong> matches its 41.4 GB BF16 teacher on Physics-IQ (<strong>42.57</strong> vs <strong>42.30</strong> Verified; <strong>41.31</strong> vs <strong>40.84</strong> Original; MSE <code>0.00464</code> vs <code>0.00474</code>), matches BF16 on 7-dim VBench (<strong>74.90</strong> vs <strong>75.01</strong>, restoring subject consistency from 88.06 PTQ to 88.88), and cuts VRAM by <strong>27.6 GB per GPU</strong> on 4x GB200 (and 29.7 GiB on single GPU).
</div>

---

## 5. FastVAE-1 (`0.2.0a2`): 14.4x faster decode and 1.2 s live previews

Once 4 DiT calls finish in ~1–3 seconds, Wan2.2's 555M-parameter 3D causal VAE becomes a large memory and latency tax (**779 ms** decode and **~17 GB** peak activation memory on 1x GB200 for a 5-second `121x704x1248` clip).

**FastVAE-1** is a deterministic **decoder-only** drop-in trained directly on Wan2.2's exact 48-channel latent space, while keeping Wan2.2's encoder untouched for I2V and shot continuation:

- **Compact, memory-bandwidth-first design (`43.1M` params, `86 MB` BF16 — 92% smaller than Wan):** 7 causal residual blocks run at low latent resolution (`31x44x78`, 512 channels), expand to `61x88x156`, apply a selective `2x2` tile refinement loop on the hardest 25% of spatial tiles (`858 / 3,432`), and finish with a `4x4` RGB pixel shuffle plus color skip. In a matched 4k-step ablation, a 43.1M low-res trunk ran in **58 ms** while a 14.3M high-res trunk took **740 ms** — showing high-res activation traffic dominates decode latency.
- **14.4x faster decode & −17 GB VRAM:** On 1x GB200 (`121x704x1248`), FastVAE-1 decodes in **53.6–53.9 ms** versus **745–779 ms** for stock Wan2.2 while freeing ~17 GB of peak activation VRAM.
- **Zero-leak Live previews while denoising (`0.2.0a2`):** Because FastVAE-1 decodes so cheaply, we stream clean latent estimates (`312x176 @ 24 fps`) mid-denoising on a **single shared CUDA stream per GPU** (fixing an earlier per-session stream allocator leak of `7.0 GB/session`, keeping persistent Live overhead to ~7.4 GB once per process + ~1.5 GB peak/request). Across controlled 74-video paired runs and 148-clip soak tests, Live mode triggered **0 allocator flushes**, **0 stalls**, and **0/74 observed final-video diffs** versus Live-off, adding just **+3.9% overhead** (`3.12 s -> 3.25 s` p50 NVFP4 on 1x GB200) while showing the first motion-aligned preview at **1.2 s**.

{{< table title="Table 2. FastVAE-1 quality progression on 48 full-resolution (704x1248) real sources (median). Trained on 44,554 audited real clips plus 200 PAN2-Flash trajectories with temporal residual diff loss and E35 crop-boundary masking." >}}
| Decoder | Parameters (BF16) | 1x GB200 Decode | PSNR (higher better) | LPIPS (lower better) | Temporal Err (lower better) |
|---|---:|---:|---:|---:|---:|
| *Stock Wan2.2 VAE* | 555M (2.82 GB*) | 779 ms | 37.71 dB | 0.0161 | 0.0174 |
| FastVAE Core v2 | 43.1M (86 MB) | 54 ms | 33.40 dB | 0.0961 | 0.0186 |
| FastVAE E31 Quality | 43.1M (86 MB) | 54 ms | 33.51 dB | 0.0659 | 0.0185 |
| **FastVAE-1 E35 Long** | **43.1M (86 MB)** | **54 ms (14.4x)** | **36.08 dB** | **0.0438 (−54%)** | **0.0182** |
{{</ table >}}

*Honest trade-off:* Stock Wan2.2 remains the default final decoder when maximum static-texture sharpness matters (`37.71` vs `36.08 dB` on E35 Long; Core v2 sits `-0.97 dB` median on real clips and up to `-2.8 dB` on fine text/static textures; quantizing the VAE to NVFP4 lost `4.8 dB`, so 86 MB BF16 is the release path), while FastVAE-1 ships as our opt-in fast decoder and Live preview engine.

---

## 6. Encoder Bridge: dropping the 15.9 GB Qwen text encoder

In Standard PAN 2, the conceptual world planner (`Inkling-2-Mini`, `20.2 GB`) writes a detailed scene plan, and then a *second* large language model (`Qwen3.5 9B`, `15.87 GB`) re-encodes that exact same text for the DiT.

Our **Encoder Bridge (`inkling-pan2-bridge-r2`)** eliminates that redundant second LLM with **zero diffusion retraining**:

1. **Plan with one resident LLM:** Inkling / Wren runs with its planning LoRA **ON** to generate the scene plan *W*.
2. **Encode from the same frozen backbone:** Switch the LoRA **OFF**, clear the KV cache, and read four frozen hidden layers (`[-31, -19, -7, -1]`) from the resident Inkling backbone.
3. **Character-interval span alignment + 261M bridge:** Inkling and Qwen use different BPE tokenizers (for example, `" rolls"` is 1 token in Qwen vs `" roll"` + `"s"` in Inkling, so naive token-index matching misaligns every subsequent token). We align Inkling token spans onto Qwen's character intervals and pass them through an **8-layer causal RoPE bridge (`261.3M` params, `0.52 GB`)** directly into PAN2-Flash's frozen prompt refiner.

Trained on **6,126 minimal-edit caption pairs** with raw, frozen-refiner, and edit-delta losses (lifting prompt retrieval from `15.6% -> 89.1%` over naive token matching and reaching **0.976** median token cosine), the bridge drops **15.4 GB** of text-encoder weights (**−5.4 GB** active VRAM) and **passed all four preregistered BF16 confirmation gates** across 150 held-out prompt families:

{{< table title="Table 3. Preregistered 150-family Encoder Bridge confirmation gate on PAN2-Flash BF16 (contrast measures own-caption vs minimal-edit semantic alignment; wrong-caption control verifies zero collapse)." >}}
| Metric | Inkling + 261M Bridge | Stock Qwen3.5 9B | Delta |
|---|---:|---:|---:|
| **Contrast (150 families)** | **0.1286** | 0.1276 | **+0.0010** *(PASS)* |
| Own-caption alignment | 0.5488 | 0.5556 | −0.0068 *(PASS)* |
| Held-out audit (101 families) | **0.2778** | 0.2740 | **+0.0038** *(PASS)* |
| Wrong-caption control | −0.0026 | — | clean floor *(PASS)* |
{{</ table >}}

Using unmodified `Released Mini` directly through the frozen bridge on Physics-IQ matched `Mini Base` (`36.30` vs `36.28`, `+0.02`, 95% CI `[-0.65, +0.64]`).

*Honest status:* On a 40-pair NVFP4 QAD sensitivity retest, the bridge trailed stock Qwen (`0.1808` vs `0.2378`), and the current PyTorch fallback runs slower than Qwen (`568–667 ms` total — `458–544 ms` Inkling encoder + `112–123 ms` bridge/refiner — vs `322–385 ms` Qwen) until `causal_conv1d` and a unified single-process planning + encoding loader land. Stock Qwen3.5 therefore remains the default text encoder while the bridge ships in preview.

---

## 7. Wren-1: training a physics-aware conceptual world planner

For simulative reasoning, a fast perceptual renderer is only as strong as the conceptual planner directing it. **Wren-1 (`R13`)** trains a lightweight **rank-16 LoRA** on `Inkling-2-Mini-Base`'s 24 stored layers (12 recurrent shared layers evaluated across 3 visits) to strengthen physical reasoning and enforce zero-retry PAN 2 JSON scene plans.

We built Wren-1 in four stages:
1. **Physics-verified counterfactual triples:** Generated contrastive physical triples verified by explicit physics rules and simulation checks across six core mechanisms (`gap`, `contact`, `incline`, `occlusion`, `overhang`, `domino`).
2. **15-stage SFT + replay:** Structured schema compliance and causal rollout descriptions alongside replay to preserve broad scene diversity.
3. **Selective Nibbling:** Targeted refinement on hard visual-spatial reasoning (Visual Block Counting across `1,523` geometries).
4. **Order-invariant binary reward:** Post-training with `R = 0.65·mean(p, q) + 0.35·min(p, q) − 0.10·(p − q)²` across swapped option orders so the planner cannot exploit choice-position bias.

{{< table title="Table 4. Forced-Choice Physics Probe (288 questions = 48 held-out groups x 3 variants x 2 option orders). Wren-1 R13 improves +7.6 pts over Released Mini chat and doubles whole-group accuracy." >}}
| Planner | Correct / 288 | Accuracy | Both Orders Consistent | Whole Groups Solved |
|---|---:|---:|---:|---:|
| Untouched Inkling-2-Mini-Base | 160 / 288 | 55.6% | 70 / 144 | 2 / 48 |
| Released Inkling-2-Mini (chat) | 202 / 288 | 70.1% | 67 / 144 | 12 / 48 |
| Earlier Flash Director (D) | 196 / 288 | 68.1% | 79 / 144 | 11 / 48 |
| Wren-1 R13 SFT Parent | 211 / 288 | 73.3% | 96 / 144 | 20 / 48 |
| **Wren-1 R13 (Final)** | **224 / 288** | **77.8% (+7.6)** | **104 / 144** | **24 / 48 (2.0x)** |
{{</ table >}}

- **Zero-retry schema reliability:** **198 / 198** valid Physics-IQ JSON plans with **0 retries** (versus 8 retries for Released Mini) and **8 / 8** valid full-stack demos.
- **Leads RBench on Flash:** On 650 RBench robotics tasks rendered through the Flash stack, Wren-1 R13 reaches **0.398** task mean (**+0.016** over Released Mini on Flash), lifting long-horizon planning from **0.095 -> 0.162**.
- **What we learned (and what's next):** While Wren-1 R13 leads RBench and physical text QA, Released Mini still edges it on end-to-end Physics-IQ video rollouts (`36.28` vs `34.57` under the seed-123 planner-swap protocol) because text-only reward improved schema and multi-step logic without directly grounding fine visual geometry (such as doors and visual block counts). Early 90-clip video-grounded RL pilots (AdmiRL / RL360) stayed below promotion gates, making calibrated visual-contact verifiers our top priority for Wren-2.

---

## 8. Putting all four pieces together: full-stack footprint and demos

Combining **Wren-1 / Mini + Encoder Bridge + 4-Step NVFP4 PAN2-Flash + FastVAE-1** collapses the entire PAN 2 stack on a single GB200 from **~191 s / 98.7 GB VRAM / 106.27 GB unique weights** down to **~3.3 s / 40.7 GB VRAM / 33.56 GB unique weights** (`−68.4%` weights, `−58%` VRAM, **~58x faster**):

{{< image src="img/fig_full_stack_weights.svg" alt="Stacked bar comparison of unique model weights and 1x GB200 latency: Standard PAN 2 uses 106.27 GB and ~191 s (98.7 GB VRAM); the full PAN2-Flash stack uses 33.56 GB (-68.4%) and ~3.3 s (40.7 GB VRAM)." width="100%" title="Figure 4. Full-stack unique weights and 1x GB200 runtime. Dropping Qwen3.5 via the 0.52 GB bridge, folding and quantizing the DiT to 11.66 GB NVFP4, and swapping Wan's decoder for 86 MB FastVAE-1 cuts total weights by 68.4% (32.97 GB T2V / 33.56 GB compact I2V)." >}}

### Side-by-side full-stack demos (1x GB200, same prompt & seed)

Each comparison below runs **Arm A (Standard PAN 2: 50 steps CFG 2.5 + Qwen3.5 + Wan2.2, ~191 s, 98.7 GB VRAM)** side by side against **Arm B (Full PAN2-Flash Stack: Wren-1 LoRA + Bridge + 4-Step NVFP4 Flash + FastVAE-1, ~3.25 s total, 40.7 GB VRAM)** at `121x704x1248 @ 24 fps`, seed `2027`:

<div style="display: grid; grid-template-columns: 1fr; gap: 1.4rem; margin: 1.3rem 0;">
  <div>
    <video src="media/sbs_robotics.mp4" poster="media/sbs_robotics_poster.png" controls autoplay muted loop playsinline preload="metadata" style="width: 100%; border-radius: 8px; display: block;"></video>
    <p style="margin: 0.4rem 0 0; font-size: 0.86em; opacity: 0.85;"><strong>Demo 1 — Tabletop robot manipulation (190.9 s vs 3.22 s + 53 ms):</strong> <em>"A small tabletop robot gripper picks up a blue cube, puts it in the white tray on the right and opens its fingers. The orange cube on the left stays where it is."</em></p>
  </div>
  <div>
    <video src="media/sbs_contact.mp4" poster="media/sbs_contact_poster.png" controls autoplay muted loop playsinline preload="metadata" style="width: 100%; border-radius: 8px; display: block;"></video>
    <p style="margin: 0.4rem 0 0; font-size: 0.86em; opacity: 0.85;"><strong>Demo 2 — Billiard-ball momentum transfer (190.0 s vs 3.19 s + 53 ms):</strong> <em>"A white billiard ball rolls into a stationary blue ball on green felt. The blue ball moves away after contact. A third yellow ball stays still. Locked overhead camera."</em></p>
  </div>
  <div>
    <video src="media/sbs_style.mp4" poster="media/sbs_style_poster.png" controls autoplay muted loop playsinline preload="metadata" style="width: 100%; border-radius: 8px; display: block;"></video>
    <p style="margin: 0.4rem 0 0; font-size: 0.86em; opacity: 0.85;"><strong>Demo 3 — Stop-motion paper forest fox (190.8 s vs 3.22 s + 53 ms):</strong> <em>"In a handmade stop-motion paper forest, a little origami fox leaps across a brook and lands on the opposite bank. Keep the folds and paper texture visible."</em></p>
  </div>
</div>

### Matched end-to-end planner & renderer swaps (1x GB200, preliminary)

To isolate planner vs. renderer effects across the full stack (198 Physics-IQ + 650 RBench, seed 123, 1x GB200), we evaluated identical saved plans on both the FastPAN2 path (`Qwen + 8-step FastPAN2 + Wan`) and the full Flash path (`Bridge + 4-step NVFP4 Flash + FastVAE Core`):

{{< table title="Table 5. Full-stack planner-swap evaluation (1x GB200, seed 123, 198 Physics-IQ + 650 RBench). Note: this end-to-end planner protocol uses live/saved director JSON plans and is distinct from Table 6's prepared-caption seed-42 DiT benchmark." >}}
| Director Plan -> Renderer Stack | 1x GB200 Median | PIQ Verified | RBench Tasks / Emb | Notes |
|---|---:|---:|---:|---|
| *Released Mini -> FastPAN2 (Qwen + 8s + Wan)* | 8.29 s | **37.29** | **0.413** / **0.572** | 8 PIQ retries |
| **Released Mini -> Flash Stack** *(Bridge + 4s + FastVAE)* | **~3.3 s** | **36.28** (−1.02) | 0.382 / 0.554 | 95% CI [−3.18, +1.25]; 2.5x faster |
| *Earlier Dir (D) -> Flash Stack* | 3.32 s | 34.84 (−2.46) | 0.338 / 0.545 | baseline director |
| **Wren-1 R13 -> Flash Stack** | **~3.3 s** | 34.57 | **0.398** / 0.546 | **0 PIQ retries**; long-horizon 0.095 -> 0.162 |
{{</ table >}}

---

## 9. Core DiT benchmarks and 3.5x real-time serving on 4x GB200

### Physics-IQ (198 videos, single-encode, seed 42)

We evaluate physical world-simulation accuracy of the DiT checkpoints on the full 198-video [Physics-IQ](https://physics-iq.github.io/) benchmark (66 real-world scenarios x 3 camera views, conditioned via `continue_shot`), reporting both **Physics-IQ Verified** (`final_score_view`) and **Physics-IQ Original** (`final_score_orig`) under the identical single-encode prepared-caption protocol:

{{< table title="Table 6. Full 198-video Physics-IQ evaluation (seed 42, single-encode). PAN2-Flash-4-Step-NVFP4 beats unpruned 29.2B 8-step FastPAN2 on Verified score in half the steps and 5.8x less DiT storage, closing within 1.19 points of 100-forward dense Base PAN 2." >}}
| Model | Fwd | DiT Size | Physics-IQ Verified | Physics-IQ Orig | Spatio-Temp IoU | Spatial IoU | Weighted Spatial | MSE (lower better) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAN2 + Unified LoRA SFT (29.2B, 50s)** | 100 | +1.1 GB LoRA | **44.25** | **43.42** | **0.2989** | **0.5990** | **0.4162** | **0.00389** |
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 67.4 GB | 43.76 | 42.66 | 0.2816 | 0.5981 | 0.4133 | 0.00440 |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 67.4 GB | 41.87 | 42.13 | 0.2641 | 0.6020 | 0.4124 | 0.00493 |
| **PAN2-Flash-4-Step-BF16** *(20.06B, sp=0.50)* | **4** | 41.4 GB | **42.30** | 40.84 | **0.2767** | 0.5745 | 0.3883 | 0.00474 |
| **PAN2-Flash-4-Step-NVFP4** *(11.66 GB, QAD)* | **4** | **11.66 GB** | **42.57** | **41.31** | **0.2714** | **0.5848** | **0.3970** | **0.00464** |
{{</ table >}}

Compared against unpruned 29.2B 8-step `IFM/FastPAN2`, 4-step **PAN2-Flash NVFP4** improves Physics-IQ Verified by **+0.70 points** (`42.57` vs `41.87`), improves spatiotemporal IoU (`0.2714` vs `0.2641`), and cuts pixel MSE (`0.00464` vs `0.00493`) while running 2x faster in 11.66 GB. (FastPAN2 stays slightly ahead on Physics-IQ Original `42.13 vs 41.31`, VBench `75.30 vs 74.90`, and DiT-only RBench `0.399 vs 0.372`.)

### Visual fidelity (native12 VBench) and Physics Last Exam (PLE)

On our 12-clip native-resolution VBench suite (`704x1248`, 121f), strict cold-reloaded **PAN2-Flash NVFP4 QAD** matches its 41.4 GB BF16 teacher within **0.11 points** across 7 dimensions while cutting single-GPU peak memory by **29.7 GiB** (`85.73 -> 56.03 GiB`):

{{< table title="Table 7. 7-dimension VBench on native12 (704x1248, 121f, 4-step PAN2-Flash, VSA2 sp=0.50). Single-GPU peak VRAM measured on 1x GB200." >}}
| Precision | DiT Size | 1x GB200 VRAM | mean7 | Subject | Background | Flicker | Motion | Aesthetic | Imaging | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAN2-Flash-4-Step-BF16** | 41.4 GB | 85.73 GiB | **75.01** | 88.89 | 94.68 | 98.25 | 99.38 | 51.63 | 66.05 | 26.19 |
| *NVFP4 Raw PTQ (64-prompt calib)* | 11.66 GB | 56.03 GiB | 74.86 | 88.06 | 94.41 | 98.32 | 99.32 | 52.39 | 65.55 | 26.00 |
| **PAN2-Flash-4-Step-NVFP4 (QAD)** | **11.66 GB** | **56.03 GiB** | **74.90** | **88.88** | **94.54** | **98.31** | **99.34** | **51.82** | **65.21** | **26.21** |
{{</ table >}}

On the 160-clip **World Models' Last Exam in Physics** (`phys-last-exam`, 40 tasks x 4 seeds, `Qwen3.6-27B` judge), **PAN2-Flash-4-Step-NVFP4** matches BF16 within **0.0014** (`0.4144` vs `0.4158` total mean), confirming zero quantization drop on PLE:

{{< table title="Table 8. World Models' Last Exam in Physics (PLE, 160 clips, Qwen3.6-27B judge)." >}}
| Model | Fwd | Evaluated / 160 | Total Mean | Consistency Mean (Pass) | Physics (Attempted) |
|---|---:|---:|---:|---:|---:|
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 146 / 160 | 0.5098 | 0.9325 (87.0%) | 0.5003 |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 149 / 160 | 0.4893 | 0.9376 (89.9%) | 0.4561 |
| **PAN2-Flash-4-Step-BF16** *(41.4 GB)* | **4** | 151 / 160 | **0.4158** | 0.8867 (78.8%) | 0.4222 |
| **PAN2-Flash-4-Step-NVFP4** *(11.66 GB, QAD)* | **4** | 139 / 160 | **0.4144** | 0.9022 (83.5%) | 0.3935 |
{{</ table >}}

### Reaching 3.5x real time on 4x GB200

Once 4 DiT calls take just **1.06 seconds** for a 5-second `704x1248` clip, everything outside the matmuls becomes a major share of wall-clock latency.

{{< image src="img/fig_latency_4gpu.svg" alt="Grouped bar chart of 4x GB200 warm end-to-end latency across 5s, 10s, and 15s clips comparing FastPAN2 (8s, sp=0.90) with PAN2-Flash 4-Step BF16 and NVFP4 (sp=0.50). PAN2-Flash NVFP4 runs in 1.43 s (5s, 3.5x RT), 2.86 s (10s, 3.5x RT), and 4.78 s (15s, 3.1x RT)." width="100%" title="Figure 5. Warm end-to-end latency on the same 4x GB200 node (704x1248, 24 fps). PAN2-Flash NVFP4 runs 2.06x faster than 8-step FastPAN2 at 5 s and 1.88x faster at 10 s while using 43 GB less VRAM per GPU." >}}

{{< image src="img/fig_breakdown_4step.svg" alt="Stacked stage breakdown of PAN2-Flash 4-Step NVFP4 on 4x GB200: 5s is 1.43 s (DiT 1.06 s, VAE 0.19 s, text 0.15 s, prep+D2H 0.04 s); 10s is 2.86 s (DiT 2.25 s, VAE 0.39 s, text 0.15 s, prep+D2H 0.08 s); 15s is 4.78 s (DiT 3.93 s, VAE 0.59 s, text 0.15 s, prep+D2H 0.12 s)." width="100%" title="Figure 6. Stage breakdown for PAN2-Flash 4-Step NVFP4 on four GB200 GPUs. The hoisted refiner takes 5 ms and pinned NVLink-C2C D2H takes 4 to 11 ms." >}}

Five runtime changes (packaged cleanly without modifying FastVideo core) bring **PAN2-Flash NVFP4** to **1.43 s (5 s)**, **2.86 s (10 s)**, and **4.78 s (15 s)** at 54 dB lossless parity:

- **Fused NVLink5 Ulysses All-to-All:** Replacing NCCL `AllToAll4D` launches with direct NVLink5 P2P copies eliminates communication launch overhead across all 41 transformer blocks.
- **Per-shape Blackwell FP4 kernel dispatch:** Benchmarking FlashInfer 0.7.1 on GB200 showed `backend="auto"` leaving 13% to 45% on the table. Routing `ff.fc_in` to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass` recovers all of it.
- **Shared QKV and gate input:** `attn.to_qkv` and `attn.to_gate_compress` read the exact same normalized tensor, so we fuse them in BF16 and quantize once in NVFP4.
- **Rank-0 BF16 parallel VAE and pinned C2C transfer:** Keeping decoded BF16 frames on rank 0, converting to `uint8` on GPU, and copying into a persistent pinned buffer over Grace-Blackwell's 900 GB/s NVLink-C2C cuts host copy time from 704 ms down to **4 ms (5 s) / 7 ms (10 s) / 11 ms (15 s)**.
- **Compiled text encoder only:** Running `torch.compile(dynamic=True)` on Qwen3.5 cuts text encoding from 375 ms down to **151-155 ms**. Compiling the DiT around VSA2 adds graph breaks and +95 ms, so the DiT stays in eager mode.

One pitfall worth flagging for anyone benchmarking FastVideo: `ForwardBatch` defaults `VSA_sparsity` to `0.0` (dense attention). Always pass the trained sparsity (`0.50` for **PAN2-Flash**) explicitly into `ForwardBatch` so VSA2 block-sparse routing actually activates.

---

## 10. Running locally on DGX Spark and RTX 5090 (TODO)

At 11.66 GB, the packed NVFP4 transformer fits comfortably on desktop Blackwell hardware, following the same deployment path as [FastH3 on RTX and DGX Spark](/blogs/fasth3-rtx/):

- **NVIDIA DGX Spark (128 GB unified memory):** The entire PAN2-Flash stack (~33.6 GB with Wren-1 + Bridge + NVFP4 DiT + FastVAE-1, or ~29.8 GB DiT + Qwen + Wan without the director) stays resident in memory with zero offloading.
- **NVIDIA RTX 5090 (32 GB VRAM):** All 41 NVFP4 blocks stay resident on GPU with ~20 GB left for activations and KV cache, while text encoding loads on demand.

<!-- TODO: Populate 1x DGX Spark, 2x DGX Spark, and RTX 5090 timings + local demo clips -->
{{< table title="Table 9. Local Blackwell hardware benchmarks (TODO: 5 s and 10 s clips at 704x1248, 24 fps)." >}}
| Machine | Memory | Weight Layout | 4-Step NVFP4 (5 s) | 4-Step NVFP4 (10 s) |
|---|---|---|---:|---:|
| **1x NVIDIA DGX Spark** | 128 GB unified | Fully resident (~33.6 GB full stack) | *TODO* | *TODO* |
| **2x NVIDIA DGX Spark** | 256 GB unified | SP = 2, fully resident | *TODO* | *TODO* |
| **NVIDIA RTX 5090** | 32 GB VRAM | 11.66 GB DiT resident; text offloaded | *TODO* | *TODO* |
{{</ table >}}

---

## Try it

```bash
# PAN2-Flash 4-Step NVFP4 on 4x GB200 (1.43 s at 5 s, 2.86 s at 10 s, 4.78 s at 15 s)
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --realtime --compile-text --num-gpus 4 --num-frames 121 \
  --prompt "A white billiard ball rolls into a stationary blue ball on green felt." \
  --out output.mp4
```

| Artifact | Role & Precision | Size | Release |
|---|---|---:|---|
| **PAN2-Flash-4-Step-NVFP4** | 4-step DiT (NVFP4 QAD, Blackwell FP4) | 11.66 GB DiT | `FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4` *(private pre-release)* |
| **PAN2-Flash-4-Step-BF16** | 4-step DiT (Folded BF16) | 41.40 GB DiT | `FastVideo/FastVideo-PAN2-Flash-4-Step-BF16` *(private pre-release)* |
| **PAN2-Unified-LoRA-SFT** | Rank-64 4-mode SFT adapter (Base PAN 2) | 1.1 GB adapter | *Upcoming FastVideo HF upload* |
| **FastVAE-1 (`0.2.0a2` + Live)** | 48-ch fast decoder + live preview | 86 MB BF16 | *Preview release* |
| **Encoder Bridge (`r2`)** | 261M Inkling-to-PAN2 text bridge | 0.52 GB BF16 | *Preview release* |
| **Wren-1 (`R13`)** | Rank-16 physics planner LoRA (Mini-Base) | LoRA adapter | *Preview release* |

## Limitations and next steps

- **Blackwell required for NVFP4:** The 11.66 GB packed checkpoint uses native FP4 Tensor Cores (GB200, B200/B300, RTX 5090, DGX Spark). Hopper and older GPUs should use the 41.4 GB folded BF16 checkpoint.
- **Fixed 4-step schedule on folded exports:** Pre-folding the 4-step AdaLN lookup table and the 128-to-4 AnyFlow 2.0 output head locks exported checkpoints to 4 steps for zero-overhead serving.
- **Preview components still maturing:** FastVAE-1 trades ~1.6 dB median PSNR versus Wan2.2 on E35 Long (stock Wan stays default), the Encoder Bridge needs NVFP4 QAD re-alignment and `causal_conv1d`, and Wren-1's next iteration focuses on visually grounded contact verifiers to close the remaining gap on end-to-end Physics-IQ rollouts.
- **Local hardware timings in progress:** DGX Spark and RTX 5090 benchmarks will be populated before public launch.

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
.pan2-article .video-embed { border-radius:8px !important; }
.post-single .entry-cover { max-width: 760px; margin: 0 auto 1.6rem; }
.post-single .entry-cover img { border-radius: 10px; display: block; margin: 0 auto; }
</style>
