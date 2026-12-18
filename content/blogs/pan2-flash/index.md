+++
title = "PAN2-Flash: A Fast, Modular World-Model Stack"
description = "Keeping physical interactions intact in 4 denoising calls (1.43 s for 5 s on 4x GB200, 11.66 GB NVFP4) while pairing a 14.4x faster FastVAE-1 decoder, a 0.52 GB Inkling encoder bridge, and Wren-1."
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
    image = "img/cover.jpg"
    alt = "Billiard-ball collision rendered by 4-step NVFP4 PAN2-Flash"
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

Watch the yellow ball. The white ball should strike the blue one while the yellow one stays still. Can we keep that interaction intact with just **four calls** to the video model?

{{< pan2-sync-compare id="pan2-hero-cmp" mode="hero" >}}

On our matched **4× GB200 benchmark** (prepared captions, stock Qwen3.5 text encoding, 4-GPU parallel Wan2.2 VAE decode, and host transfer at `704×1248 @ 24 fps`), five seconds of video took **1.43 s** with 4-step **PAN2-Flash NVFP4** (`11.66 GB` DiT) versus **2.95 s** with unpruned 29.2B 8-step **FastPAN2** (`67.4 GB`) and **56.25 s** with 50-step **Base PAN 2** (`100` forwards). On the **seed-42 fixed-plan Physics-IQ Verified** benchmark (198 physical rollouts), PAN2-Flash NVFP4 scores **42.57**, edging out 8-step FastPAN2 (**41.87**) while running **2.06× faster** at 5 s and using **43 GB less VRAM per GPU**.

[PAN 2](https://arxiv.org/html/2611.38268v1) pairs a conceptual world planner (`Inkling-2-Mini`) that writes a time-grounded JSON plan with a separate `15.87 GB` Qwen3.5 text encoder, a `67.37 GB` 29.2B diffusion transformer, and a Wan2.2 causal VAE. In [FastPAN2](/blogs/fastpan2/), we cut 100 DiT forwards to 8 while leaving every surrounding component untouched. With **PAN2-Flash**, we rebuilt all four pieces so they can be used independently or stacked together:

<div class="pan2-hero-stats">
  <div class="ph-card"><span class="ph-num">1.43 s</span><span class="ph-lbl">5 s clip on 4× GB200 (vs 2.95 s FastPAN2, 56.25 s Base)</span></div>
  <div class="ph-card"><span class="ph-num">42.57</span><span class="ph-lbl">Physics-IQ Verified (seed-42 fixed-plan, +0.70 vs FastPAN2)</span></div>
  <div class="ph-card"><span class="ph-num">11.66 GB</span><span class="ph-lbl">4-step NVFP4 DiT (5.8× smaller than 67.4 GB Base)</span></div>
  <div class="ph-card"><span class="ph-num">−68.4%</span><span class="ph-lbl">compact stack unique weights (106.3 GB down to 33.6 GB)</span></div>
</div>

### Two configurations side by side: Benchmark vs. Compact

Because the encoder bridge and fast decoder have real latency and quality tradeoffs today, we keep two configurations clearly separated throughout this post:

{{< table title="Table 1. Benchmark configuration (default release path, 4× GB200 matched timers) versus Compact stack (modular preview path reducing total unique weights by 68.4%)." >}}
| Stage | Standard PAN 2 | Benchmark Config *(default)* | Compact Stack *(preview)* |
|---|---|---|---|
| **Planner** | Inkling-2-Mini (20.19 GB) | Prepared plan / Mini | Shared Inkling / Wren-1 (19.58 GB) |
| **Text encoder** | Qwen3.5 9B (15.87 GB) | Trimmed 30-layer Qwen3.5 (15.02 GB) | Same Inkling + 261M Bridge (**0.52 GB**, −15.35 GB) |
| **DiT + refiner** | 29.2B BF16, 100 fwd (67.37 GB) | **4-step NVFP4 (11.66 GB)** / BF16 (41.40 GB) | **4-step NVFP4 (11.66 GB)** + refiner |
| **Video decoder** | Wan2.2 BF16 dec (1.11 GB; 2.82 GB FP32 full) | Stock Wan2.2 VAE (4-GPU parallel) | **FastVAE-1 BF16 (86 MB**, 14.4× faster) + Live |
| **Unique weights** | **106.27 GB** *(full stack)* | 29.8 GB *(DiT + Qwen30 + refiner + Wan)* | **33.56 GB** *(I2V compact)* / 32.97 GB *(T2V)* |
| **Measured speed** | 56.25 s (5 s, 4× GB200) | **1.43 s** (5 s) / **2.86 s** (10 s) / **4.78 s** (15 s) | 3.19–3.22 s denoise + 53 ms decode *(1× GB200, offline bridge)* |
{{</ table >}}

{{< image src="img/fig_iso_stack_architecture.svg" alt="Exploded isometric comparison of Standard PAN 2 (106.3 GB across Inkling-2-Mini, Qwen3.5 9B, 67.37 GB Base DiT, and Wan2.2 VAE) versus the PAN2-Flash compact stack (33.6 GB across shared Inkling/Wren backbone, 0.52 GB Encoder Bridge, 11.66 GB 4-step NVFP4 DiT, and 86 MB FastVAE-1 BF16 decoder)." width="100%" title="Figure 1. Exploded isometric comparison of unique model weights: Standard PAN 2 (106.3 GB) versus the PAN2-Flash compact stack (33.6 GB, −68.4%). Accent highlights the three compressed or replaced Flash stages." >}}

---

## 1. FastVAE-1: why did the larger decoder run faster?

Once four DiT calls finish in ~1–3 seconds, decoding the 48-channel Wan2.2 latents back to `121×704×1248` RGB becomes a major share of memory and latency: stock Wan2.2 takes **779 ms** (745–779 ms across runs on 1× GB200) and allocates **~17 GB** of peak activation memory.

Our first instinct was to shrink parameter count. That failed. In a matched 4,000-step trunk ablation on 1× GB200, a **14.3M-parameter high-resolution decoder took 740 ms** (`30.08 dB`), whereas a **43.1M-parameter low-resolution decoder took just 58 ms** (`29.14 dB`). At `704×1248`, activation memory traffic at high spatial resolution dominates wall-clock time far more than parameter count does.

That finding shaped **FastVAE-1**, a deterministic decoder-only swap on Wan2.2's exact 48-channel latent space (keeping Wan's encoder untouched for I2V and shot continuation). Putting the heavy 7-block causal residual trunk at low latent resolution (`31×44×78`) slashes decode latency, at the cost of fine spatial detail on dense textures, text, and foliage.

To recover detail without paying high-resolution cost everywhere, we added a **selective refinement loop** at `61×88×156`:

- Every spatial tile takes **Pass 1** through the lightweight refinement block.
- A learned router selects the hardest **25% of tiles** (`858 / 3,432` real tiles) and sends only those tiles back through the **same shared attention block** for a second pass, before a `4×4` RGB pixel shuffle and color skip.
- Rather than training the router on raw reconstruction error (which wastes second passes on inherently irreducible noise), we train the router on the **Δ improvement that a second pass actually buys** for each tile.

{{< image src="img/fig_iso_fastvae_router.svg" alt="Isometric technical drawing of FastVAE-1: 7-block low-resolution trunk at 31x44x78 (43.1M, 58 ms), open tile grid where 4 of 16 tiles (25%, representing 858 of 3,432 real tiles) rise in accent to route back through a shared second-pass attention block trained on Δ gain, followed by 4x4 RGB shuffle at 54 ms total (14.4x faster than Wan)." width="100%" title="Figure 2. FastVAE-1 architecture. Doing the heavy work at low resolution (43.1M trunk = 58 ms vs 14.3M high-res = 740 ms) and sending only 25% of tiles through a shared second-pass attention block brings complete-decoder latency to 54 ms versus 779 ms for Wan2.2 (14.4×)." >}}

### Complete decoder comparison & same-latent inspection

Comparing decoder weights apples-to-apples in BF16, **FastVAE-1 is 86 MB (`43.1M`) versus ~1.11 GB for stock Wan2.2's BF16 decoder** (`~92%` smaller; the `2.82 GB` Wan2.2 file on disk also bundles the encoder in FP32). Across 48 full-resolution (`704×1248`) real sources, our latest **E35 Long** checkpoint cuts LPIPS by **54% relative to Core v2** (`0.0961 -> 0.0438`) and climbs to **36.08 dB** median PSNR, while stock Wan2.2 remains sharper on fine static textures (`37.71 dB`, `0.0161` LPIPS) and stays our default final decoder:

{{< table title="Table 2. Complete decoder comparison on 48 full-resolution (704×1248) real sources (median). FastVAE-1 achieves 14.4× faster complete decoding (54 ms vs 779 ms Wan) at 86 MB vs ~1.11 GB BF16 decoder weights." >}}
| Decoder | BF16 Decoder Size | 1× GB200 Decode | PSNR (↑) | LPIPS (↓) | Temporal Err (↓) |
|---|---:|---:|---:|---:|---:|
| *Stock Wan2.2 decoder* | ~1.11 GB *(2.82 GB FP32 enc+dec)* | 779 ms | 37.71 dB | 0.0161 | 0.0174 |
| FastVAE-1 Core v2 *(0.2.0a2)* | 86 MB (43.1M) | 54 ms (14.4×) | 33.40 dB | 0.0961 | 0.0186 |
| FastVAE-1 E31 Quality | 86 MB (43.1M) | 54 ms (14.4×) | 33.51 dB | 0.0659 | 0.0185 |
| **FastVAE-1 E35 Long** | **86 MB (43.1M)** | **54 ms (14.4×)** | **36.08 dB** | **0.0438 (−54% vs Core v2)** | **0.0182** |
{{</ table >}}

Different generators with the same seed cannot isolate decoder quality. The player below decodes the **exact same final 48-channel PAN2-Flash latent** through both Stock Wan2.2 and FastVAE-1 Core v2 at native `1248×704`, with identical crop, color conversion, and H.264 CRF-18 compression. Pause on the moving hand or wicker weave and click **2× Inspect**:

{{< pan2-sync-compare id="pan2-dec-cmp" mode="decoder" >}}

<!-- MEDIA SLOT (pre-publish): Add real E35 Long tile-routing mask overlay + magnified 1-pass vs 2-pass crops on a fine sign/foliage frame (`04_detail` PINE sign). -->

### Live previews while denoising (one wall clock, zero leaks)

Because FastVAE-1 decodes a `312×176` preview latent in milliseconds, **Live mode (`0.2.0a2`)** streams clean latent estimates mid-denoising using a **single shared CUDA stream per GPU** (fixing an earlier per-session stream allocator leak of `7.0 GB/session`, keeping persistent Live overhead to ~7.4 GB once per process + ~1.5 GB peak per request). On 1× GB200 NVFP4, first visible motion arrives at **1.20 s** while final delivery moves from **3.12 s to 3.25 s (+3.9%)**, with **0/74 observed final-frame diffs** in controlled paired runs and **0 allocator flushes** across 148-clip soak tests:

{{< pan2-live-timeline >}}

<!-- MEDIA SLOT (pre-publish): Drop synchronized single-wall-clock screen recording of Live On vs Live Off (3.4 s forward playback marking ~0.9 s first preview, 1.2 s first visible motion, and 3.12 s / 3.25 s final outputs). -->

<details class="pan2-details">
<summary>FastVAE-1 training, quantization &amp; tile-loop ablation details</summary>

- **Training data &amp; losses:** Trained on `44,554` audited real clips plus `200` PAN2-Flash trajectories (25% mix) with temporal residual difference loss and **E35 crop-boundary masking** (32 px spatial crop border + first 8 frames of mid-video crops), which drove the main `+2.68 dB` jump (`33.40 -> 36.08 dB`) over Core v2.
- **Selective tile-loop ablation:** On the hardest 25% of spatial crops, Single-pass scored `32.50 dB`, Routed 25% scored `32.57 dB`, and Dense 2-pass scored `32.59 dB`.
- **Precision choice:** Quantizing FastVAE-1 to NVFP4 lost `4.8 dB`, so `86 MB` BF16 is the release path.

</details>

---

## 2. Encoder Bridge: can the planner also encode the plan?

Standard PAN 2 keeps two large language models loaded side by side: `Inkling-2-Mini` (`20.19 GB`) writes the scene plan *W*, and then `Qwen3.5 9B` (`15.87 GB`) re-encodes that exact same text for the DiT.

Can the resident planner encode its own plan and drop Qwen3.5 entirely — saving **15.35 GB** of text-encoder weights (`15.87 GB -> 0.52 GB`) with zero diffusion retraining?

Two subtle obstacles break naive feature projection:

1. **Tokenizer boundaries drift.** In *"A yellow toy bus rolls behind a flowerpot"*, Qwen encodes `" rolls"` as **one** token while Inkling splits it into **two** (`" roll"` + `"s"`). Naive token-index matching shifts every subsequent token out of alignment. We solve this with **character-interval span alignment**, pooling Inkling's hidden states onto Qwen's exact character spans.
2. **Matching average features collapses spatial edits.** Our first prototype dropped raw L2 loss cleanly yet scored identically on shuffled wrong captions. If you edit *"behind"* to *"in front of"*, most of the prompt embedding barely moves — what changes the generated video is the **difference vector after PAN 2's frozen prompt refiner**. Training our **261.3M-parameter (`0.52 GB`) 8-layer bridge** on **6,126 minimal-edit pairs** with raw, frozen-refiner, and **edit-delta** losses forces the bridge to preserve the exact conditioning shifts the DiT reads.

{{< image src="img/fig_iso_bridge_dualpass.svg" alt="Isometric technical drawing of one resident Inkling-2-Mini backbone used twice: Pass 1 runs with planning LoRA attached to generate scene plan W; Pass 2 detaches LoRA with a fresh KV cache and reads four frozen layers (-31, -19, -7, -1) into a character-interval span aligner and 8-layer 261M bridge (0.52 GB, saving 15.35 GB vs Qwen3.5) feeding PAN2-Flash's frozen refiner." width="100%" title="Figure 3. One resident backbone used twice. Pass 1 writes scene plan W with planning LoRA enabled; Pass 2 switches LoRA off, clears KV cache for a fresh plan-only pass, taps four frozen layers (−31, −19, −7, −1), aligns token spans, and projects through a 0.52 GB bridge into the unchanged refiner." >}}

### Weight savings vs. honest runtime and precision gaps

- **Weight win (`−15.35 GB`):** Drops `15.87 GB` Qwen3.5 in favor of a `0.52 GB` bridge (`−5.4 GB` active VRAM).
- **Current runtime caveat (slower today):** Without `causal_conv1d` installed, the PyTorch fallback takes **568–667 ms** total (`458–544 ms` Inkling forward + `112–123 ms` bridge/refiner) versus **322–385 ms** for stock Qwen3.5.
- **BF16 vs. NVFP4 edit-contrast results side by side:** In our prototype ablation, span alignment + 4-layer features lifted prompt retrieval from `15.6% -> 89.1%`. On the final **261M bridge**, the preregistered BF16 edit-contrast test passed all four gates across 150 withheld families — while a 40-pair NVFP4 retest still trails Qwen, so **Qwen3.5 remains the default encoder** while the bridge ships in preview:

{{< table title="Table 3. Encoder Bridge (261M, 0.52 GB) edit-contrast results on BF16 (150 withheld families, preregistered) and NVFP4 QAD (40-pair retest) side by side. Note: 0.976 median token cosine measures consistency between two Inkling variants through the frozen bridge, not Inkling-to-Qwen cosine." >}}
| Evaluation | Inkling + 261M Bridge | Stock Qwen3.5 9B | Delta / Status |
|---|---:|---:|---|
| **BF16 Edit Contrast (150 families)** | **0.1286** | 0.1276 | **+0.0010** *(PASS)* |
| BF16 Own-Caption Alignment (150 fam) | 0.5488 | 0.5556 | −0.0068 *(PASS)* |
| BF16 Held-Out Audit (101 families) | **0.2778** | 0.2740 | **+0.0038** *(PASS)* |
| BF16 Wrong-Caption Control | −0.0026 | — | clean floor *(PASS)* |
| **NVFP4 QAD Edit Retest (40 pairs)** | 0.1808 | **0.2378** | **−0.0570** *(open gap)* |
| *Encoding Latency (1× GB200, n=40)* | *568–667 ms (PyTorch)* | **322–385 ms** | *slower pending `causal_conv1d`* |
{{</ table >}}

---

## 3. Wren-1: do better answers produce better videos?

**Wren-1 (`R13`)** trains a lightweight rank-16 LoRA on `Inkling-2-Mini-Base`'s 24 stored layers (12 recurrent shared layers evaluated across 3 visits) to strengthen physical reasoning and eliminate malformed PAN 2 JSON scene plans.

On our **288-question Forced-Choice Physics Probe** (48 held-out groups × 3 counterfactual variants × 2 option orders across `gap`, `contact`, `incline`, `occlusion`, `overhang`, and `domino`), **Wren-1 R13 doubles the number of whole groups solved cleanly — from `12 / 48` for Released Mini chat to `24 / 48` (`77.8%`, `+7.6 pts`)** — and generates **198 / 198 valid Physics-IQ JSON plans with 0 retries** (versus 8 retries for Released Mini):

{{< table title="Table 4. Forced-Choice Physics Probe (288 questions = 48 held-out groups × 3 variants × 2 swapped orders)." >}}
| Conceptual Planner | Correct / 288 | Accuracy | Both Orders Consistent | Whole Groups Solved |
|---|---:|---:|---:|---:|
| Untouched Inkling-2-Mini-Base | 160 / 288 | 55.6% | 70 / 144 | 2 / 48 |
| Released Inkling-2-Mini (chat) | 202 / 288 | 70.1% | 67 / 144 | 12 / 48 |
| Earlier Flash Director (D) | 196 / 288 | 68.1% | 79 / 144 | 11 / 48 |
| Wren-1 R13 SFT Parent | 211 / 288 | 73.3% | 96 / 144 | 20 / 48 |
| **Wren-1 R13 (Final)** | **224 / 288** | **77.8% (+7.6)** | **104 / 144** | **24 / 48 (2.0×)** |
{{</ table >}}

### The honest test: matched seed-123 planner swaps on real videos

Better text answers do not automatically guarantee better rendered physics. To test whether Wren-1's reasoning gains transfer end-to-end, we evaluated identical saved plans on 1× GB200 across **198 Physics-IQ** and **650 RBench** tasks under our **seed-123 planner-swap protocol** (kept strictly separate from Table 6's seed-42 fixed-plan renderer benchmark):

{{< table title="Table 5. Matched planner swaps (seed 123, 1× GB200, 198 Physics-IQ + 650 RBench). Wren-1 R13 leads RBench on Flash (+0.016, long-horizon 0.095 -> 0.162) with 0 PIQ retries, while Released Mini still scores higher on the matched Physics-IQ videos." >}}
| Planner -> Renderer Path | 1× GB200 Median | PIQ Verified *(seed 123)* | RBench Tasks / Emb | Notes |
|---|---:|---:|---:|---|
| *Released Mini -> FastPAN2 (Qwen + 8s + Wan)* | 8.29 s | **37.29** | **0.413** / **0.572** | 8 PIQ retries |
| **Released Mini -> Flash Stack** *(Bridge + 4s + FastVAE)* | ~3.3 s | **36.28** *(−1.02)* | 0.382 / 0.554 | 95% CI [−3.18, +1.25]; Single-Mini direct encode: **36.30** |
| *Earlier Director (D) -> Flash Stack* | 3.32 s | 34.84 *(−2.46)* | 0.338 / 0.545 | earlier adapter baseline |
| **Wren-1 R13 -> Flash Stack** | ~3.3 s | 34.57 | **0.398** / 0.546 | **0 PIQ retries**; long-horizon **0.095 -> 0.162** |
{{</ table >}}

The split is instructive: text-only counterfactual reward lifted multi-step robotics planning (`0.398` RBench, long-horizon `0.095 -> 0.162`) and schema reliability (`0` retries), while fine visual geometry (`doors`, visual counting) still favors Released Mini on rendered Physics-IQ (`36.28` vs `34.57`). Closing that gap with calibrated visual-contact verifiers is our next step for Wren-2.

<details class="pan2-details">
<summary>Wren-1 training stages &amp; order-invariant reward details</summary>

1. **Counterfactual triples:** Physics-rule and simulator-verified contrastive triples across 6 mechanisms (`gap`, `contact`, `incline`, `occlusion`, `overhang`, `domino`).
2. **15-stage SFT + replay:** Structured JSON scene schema compliance paired with replay to preserve diversity.
3. **Selective Nibbling:** Targeted refinement on Visual Block Counting (`1,523` geometries).
4. **Order-invariant binary reward:** `R = 0.65·mean(p, q) + 0.35·min(p, q) − 0.10·(p − q)²` across swapped option orders so the planner cannot exploit position bias. Early 90-clip video-grounded RL pilots (AdmiRL / RL360) stayed below automatic promotion gates and were not shipped.

</details>

---

## 4. Synchronized system comparisons: wins and an honest difficult case

Use the synchronized player below to scrub frame-by-frame or step down to **0.25× slow replay** across three contrasting prompts: **tabletop robotics** (grasp + tray release + stationary orange cube), **billiard-ball contact** (white→blue momentum transfer + stationary yellow ball), and an **honest difficult case** where the yellow toy bus should pass *behind* a flowerpot:

{{< pan2-sync-compare id="pan2-sys-cmp" mode="systems" >}}

---

## 5. Inside the 4-step DiT: pruning, folding, AnyFlow 2.0, and NVFP4 QAD

All four conditioning modes (`t2v`, `first_frame`, `continue_shot`, `first_last_frame`) run inside a single **20.06B active-parameter** DiT (`41.40 GB` BF16, **`11.66 GB`** packed NVFP4). Step through the interactive block diagram below to see how all 44 blocks shrink from `67.4 GB` to `11.66 GB`:

{{< pan2-compression-stepper >}}

### Static pruning (`−3.93B`) and bit-exact folding (`−5.27B`)

{{< image src="img/fig_squares_pan2.svg" alt="Area-scaled tiled squares showing PAN 2 shrinking from 67.4 GB (44 blocks) to 41.4 GB folded BF16 (41 blocks, 1.6x smaller) and 11.66 GB packed NVFP4 (5.8x smaller)." width="100%" title="Figure 4. Transformer disk size drawn strictly to scale by area: Base BF16 (67.4 GB) -> folded BF16 (41.4 GB, 1.6×) -> packed NVFP4 (11.66 GB, 5.8×)." >}}

A single-block omission probe across all 44 blocks revealed critical anchors at `0–2` and `40–43` (relative L2 up to `0.46`) and a shallow redundancy valley at blocks `8–11` (`0.064–0.075`). Cutting blocks `8, 10, 11` (keeping block `9` as a bridge) and freezing the late text branch from original block `32` (`−3.93B` total) held VBench aesthetics flat (`−0.01` zero-shot), whereas every more aggressive cut fell off a cliff (`−1.55` to `−3.51`).

Once the schedule is fixed to 4 steps, precomputing all 41 AdaLN modulation projections into an `8.1 MB` GPU table (`−4.18B`, computed at batch size 1 for bit-exact cuBLAS parity), hoisting the 4-layer prompt refiner to run once per clip (`−1.09B`, `5 ms`), and trimming Qwen3.5's two unused top layers (`−428M`) yields `0.0` max absolute difference across all 81.8M decoded RGB values.

<details class="pan2-details">
<summary>Block-sensitivity probe &amp; 10-cut pruning frontier charts</summary>

{{< image src="img/fig_block_sensitivity.svg" alt="Bar chart of single-block omission relative L2 sensitivity across all 44 PAN 2 blocks." width="100%" title="Figure 5. Single-block omission sensitivity across all 44 PAN 2 blocks. Lowest-impact blocks: 10 (0.064), 11 (0.072), 8 (0.073)." >}}

{{< image src="img/fig_pruning_frontier.svg" alt="Scatter plot of 10 zero-shot architectural cuts plotting parameters removed against VBench aesthetic delta." width="100%" title="Figure 6. Zero-shot pruning sweep across 10 candidate cuts. Quality stays flat through static3_freeze32 (3.93B removed), then drops sharply." >}}

</details>

### 4-mode teacher SFT, VSA2 (`sp=0.50`), AnyFlow 2.0 DTR, and 50/50 NVFP4 QAD

{{< pan2-pipeline-animator >}}

1. **DINOv3 cut-filtering + Unified 4-Mode Teacher LoRA SFT (`1.1 GB` rank-64):** Filtering `582` hard cuts with frozen DINOv3 and training a 500-step rank-64 LoRA across all four conditioning modes lifted multi-frame continuation PSNR from `19.2 -> 33.6 dB` (4-latent) and `15.4 -> 31.2 dB` (8-latent), raising 50-step Physics-IQ Verified from `43.76` to **`44.25`**.
2. **Richer sparse attention (`VSA2 sp=0.50`):** Because PAN2-Flash runs in 4 calls instead of FastPAN2's 8, we keep **5× more attention tiles active per step** (`sp=0.50` vs `sp=0.90`, `tile_size=128`, `first/last/last` boundary policy) while still running ~2× faster.
3. **AnyFlow 2.0 DTR + 128→4 export fold:** Starting from a 32-head PDD warm start on `static3_freeze32`, we expand `proj_out` to 128 shifted-`σ` (`shift=9.0`) curvature bases, distill across all four conditioning modes with a full-rank FP32 critic, and fold 128→4 at export (`201 MB -> 6 MB`).
4. **50/50 T2V+I2V Streaming Block-Recon NVFP4 QAD (`45 min`, 4× GB200):** Calibrating static scales (`448·6/amax`) across all **333 block linears** on 64 disjoint T2V+I2V prompts and running 150 steps of streaming per-block reconstruction cut validation block error **−33.6%** (`0.0268 -> 0.0178`), relative velocity error **−42.9%** (`1.141% -> 0.652%`), and free-rollout endpoint drift **−17.7%** (`0.3046 -> 0.2508`), bringing the DiT down to **`11.66 GB`**.

---

## 6. Core DiT benchmarks and 4× GB200 serving

### Physics-IQ (seed-42 fixed-plan renderer benchmark, 198 clips)

Evaluating the renderer checkpoints directly under the identical prepared-caption single-encode protocol (distinct from Table 5's seed-123 live-planner swaps):

{{< table title="Table 6. Seed-42 fixed-plan Physics-IQ benchmark (198 videos, single-encode). PAN2-Flash-4-Step-NVFP4 reaches 42.57 Verified (+0.70 over 29.2B 8-step FastPAN2) in half the calls and 5.8× less DiT storage." >}}
| Model | Fwd | DiT Size | Physics-IQ Verified | Physics-IQ Orig | Spatio-Temp IoU | Spatial IoU | Weighted Spatial | MSE (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PAN2 + Unified LoRA SFT (29.2B, 50s)** | 100 | +1.1 GB LoRA | **44.25** | **43.42** | **0.2989** | **0.5990** | **0.4162** | **0.00389** |
| *Base PAN 2 (29.2B, 50s CFG=2.5)* | 100 | 67.4 GB | 43.76 | 42.66 | 0.2816 | 0.5981 | 0.4133 | 0.00440 |
| *FastPAN2 (29.2B, 8s, sp=0.90)* | 8 | 67.4 GB | 41.87 | **42.13** | 0.2641 | **0.6020** | **0.4124** | 0.00493 |
| **PAN2-Flash-4-Step-BF16** *(20.06B, sp=0.50)* | **4** | 41.4 GB | **42.30** | 40.84 | **0.2767** | 0.5745 | 0.3883 | 0.00474 |
| **PAN2-Flash-4-Step-NVFP4** *(11.66 GB, QAD)* | **4** | **11.66 GB** | **42.57** | 41.31 | 0.2714 | 0.5848 | 0.3970 | **0.00464** |
{{</ table >}}

*(Note: `+0.27` NVFP4 vs BF16 on Physics-IQ Verified is within sampling noise — the win is matching BF16 at `11.66 GB`. FastPAN2 stays ahead on Physics-IQ Original `42.13 vs 41.31`, VBench `75.30 vs 74.90`, and DiT-only RBench `0.399 vs 0.372`.)*

### Native-resolution VBench (`704×1248`) and Physics Last Exam (PLE)

{{< table title="Table 7. 7-dimension VBench on native12 (704×1248, 121f, 4-step PAN2-Flash) and World Models' Last Exam in Physics (PLE, 160 clips, Qwen3.6-27B judge). NVFP4 matches BF16 within 0.11 VBench and within 0.0014 PLE while saving 29.7 GiB on 1× GB200." >}}
| Model | DiT Size | 1× GB200 VRAM | VBench mean7 | Subject | Background | Flicker | Motion | PLE Total (Eval / 160) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Base PAN 2 (100 fwd)* | 67.4 GB | — | 75.72 | — | — | — | — | 0.5098 (146/160) |
| *FastPAN2 (8 fwd)* | 67.4 GB | — | 75.30 | — | — | — | — | 0.4893 (149/160) |
| **PAN2-Flash-4-Step-BF16** | 41.4 GB | 85.73 GiB | **75.01** | 88.89 | 94.68 | 98.25 | 99.38 | **0.4158** (151/160) |
| *NVFP4 Raw PTQ* | 11.66 GB | 56.03 GiB | 74.86 | 88.06 | 94.41 | 98.32 | 99.32 | — |
| **PAN2-Flash-4-Step-NVFP4 (QAD)** | **11.66 GB** | **56.03 GiB** | **74.90** | **88.88** | **94.54** | **98.31** | **99.34** | **0.4144** *(within 0.0014; 139/160)* |
{{</ table >}}

### Reaching 3.5× real time on 4× GB200 (54 dB runtime agreement)

{{< image src="img/fig_latency_4gpu.svg" alt="Grouped bar chart of 4x GB200 warm end-to-end latency across 5s, 10s, and 15s clips comparing FastPAN2 (2.95 s, 5.39 s, 8.20 s) with PAN2-Flash 4-Step BF16 (1.55 s, 3.37 s, 5.58 s) and NVFP4 (1.43 s, 2.86 s, 4.78 s)." width="100%" title="Figure 7. Warm end-to-end latency on the same 4× GB200 node (704×1248, 24 fps, prepared captions + Qwen3.5 + DiT + 4-GPU parallel Wan2.2 VAE + host transfer)." >}}

{{< image src="img/fig_breakdown_4step.svg" alt="Stacked stage breakdown of PAN2-Flash 4-Step NVFP4 on 4x GB200: 5s is 1.43 s (DiT 1.06 s, VAE 0.19 s, text 0.15 s, prep+D2H 0.04 s); 10s is 2.86 s; 15s is 4.78 s." width="100%" title="Figure 8. Stage breakdown for PAN2-Flash 4-Step NVFP4 on 4× GB200. The hoisted refiner takes 5 ms and pinned NVLink-C2C transfer takes 4 to 11 ms." >}}

<details class="pan2-details">
<summary>4× GB200 runtime optimizations (54 dB agreement) &amp; kernel dispatch details</summary>

Five runtime changes (reaching **54 dB agreement** against eager unoptimized execution) bring 4× GB200 serving to `1.43 s / 2.86 s / 4.78 s`:

1. **Fused NVLink5 Ulysses All-to-All (`FASTVIDEO_ULYSSES_A2A=auto`):** Direct NVLink5 P2P copies replace NCCL `AllToAll4D` launches across all 41 blocks.
2. **Per-shape Blackwell `sm_100a` FP4 dispatch:** Routes `ff.fc_in` (`N>=16384`) to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` (`packed_k>=8192`) to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass` (recovering 13–45% over FlashInfer `auto`).
3. **Shared `to_qkv` + `to_gate_compress` input:** Fused in BF16 and quantized once in NVFP4.
4. **Rank-0 BF16 parallel VAE + pinned NVLink-C2C D2H:** Cuts host transfer from `704 ms` to `4 / 7 / 11 ms`.
5. **Compiled Qwen3.5 only (`torch.compile(dynamic=True)`):** Cuts text encoding `375 ms -> 151–155 ms` while keeping DiT eager around VSA2.
6. **Important serving pitfall:** `ForwardBatch` defaults `VSA_sparsity` to `0.0` (dense fallback) — always pass `VSA_sparsity=0.50` explicitly when invoking FastVideo's `ForwardBatch` directly.

</details>

At `11.66 GB`, the packed NVFP4 transformer also fits on desktop Blackwell hardware: all 41 blocks stay resident on a 32 GB **RTX 5090** (with text encoding loaded on demand) or fully resident alongside Qwen3.5 and Wan2.2 on **NVIDIA DGX Spark** (128 GB unified memory).

---

## Try it

```bash
# PAN2-Flash 4-Step NVFP4 on 4× GB200 (verify against release/flash_inference PR #2)
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 -m release.flash_inference.run_flash_inference \
  --model /path/to/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --realtime --compile-text --num-gpus 4 --num-frames 121 \
  --prompt "A white billiard ball rolls into a stationary blue ball on green felt. The blue ball moves away after contact. A third yellow ball stays still." \
  --out output.mp4
```

| Artifact | Role &amp; Precision | Size | Release |
|---|---|---:|---|
| **PAN2-Flash-4-Step-NVFP4** | 4-step DiT (NVFP4 QAD, Blackwell) | 11.66 GB DiT | `FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4` *(private pre-release)* |
| **PAN2-Flash-4-Step-BF16** | 4-step DiT (Folded BF16) | 41.40 GB DiT | `FastVideo/FastVideo-PAN2-Flash-4-Step-BF16` *(private pre-release)* |
| **PAN2-Unified-LoRA-SFT** | Rank-64 4-mode SFT adapter (Base PAN 2) | 1.1 GB adapter | *Upcoming FastVideo HF upload* |
| **FastVAE-1 (`0.2.0a2` + Live)** | 48-ch fast decoder + live preview | 86 MB BF16 | *Preview release (Wan remains default)* |
| **Encoder Bridge (`r2`)** | 261M Inkling-to-PAN2 text bridge | 0.52 GB BF16 | *Preview release (Qwen remains default)* |
| **Wren-1 (`R13`)** | Rank-16 physics planner LoRA | LoRA adapter | *Preview release* |

## Limitations

- **Blackwell required for NVFP4:** Hopper and older GPUs should use `PAN2-Flash-4-Step-BF16` (`41.40 GB`).
- **Fixed 4-step folded schedule:** Pre-folding AdaLN and the 128→4 output head locks exported checkpoints to 4 denoising steps for minimal serving overhead.
- **Preview components still maturing:** Stock Wan2.2 remains sharper on fine static textures (`37.71` vs `36.08 dB` E35 Long); the Encoder Bridge currently runs slower than Qwen pending `causal_conv1d` and trails Qwen on NVFP4 edit sensitivity (`0.1808` vs `0.2378`); and Wren-1's next iteration targets visually grounded contact verifiers to close the Physics-IQ video gap against Released Mini.
- **Rare FlashInfer FP4 nondeterminism:** In large-scale soak tests (`>1,900` generations on GB200), `5 / 1,932` repeated NVFP4 runs showed small run-to-run divergence starting at DiT call 3 from identical inputs.

## Acknowledgements

This work builds on [**PAN 2**](https://arxiv.org/html/2611.38268v1) (*"PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning"*, PAN Team at IFM, MBZUAI, and Carnegie Mellon University; Chen, Deng, Feng, Gu, Gwilliam, Liu, Xu, Liu, Xing et al.). We also build on [FastPAN2](/blogs/fastpan2/), NVIDIA FastGen's Parallel Decoding Distillation, AnyFlow 2.0 Dynamic Trajectory Rectification, and FlashInfer's Blackwell FP4 kernels. We thank the [vLLM project](https://vllm.ai/), [NVIDIA](https://www.nvidia.com/en-us/), and [MBZUAI](https://mbzuai.ac.ae/) for their support of FastVideo.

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
.pan2-article .pan2-details { margin: 1.1rem 0; padding: 10px 14px; border: 1px solid var(--border, #e5e5e2); border-radius: 8px; }
body.dark .pan2-article .pan2-details, .dark .pan2-article .pan2-details { border-color: #2b2d33; }
.pan2-article .pan2-details summary { cursor: pointer; font-weight: 620; font-size: 0.92rem; }
.post-single .entry-cover { max-width: 760px; margin: 0 auto 1.6rem; }
.post-single .entry-cover img { border-radius: 10px; display: block; margin: 0 auto; }
</style>
