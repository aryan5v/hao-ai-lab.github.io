+++
title = "PAN2-Flash: A ~70% Smaller, 4-Call World-Model Stack"
description = "Shrinking the PAN 2 world-model stack by ~70% (106.3 GB to 33.6 GB), running 39-67x faster than Base PAN 2 on 4x GB200 (1.43 s for 5 s), and maintaining Physics-IQ (42.57) across a 4-step NVFP4 DiT, FastVAE-1, an Inkling encoder bridge, and Wren-1."
date = 2026-12-18T00:00:00-08:00
authors = ["Aryan Kumar", "Will Lin", "Hao Zhang"]
author = "Aryan Kumar, Will Lin, Hao Zhang"
authorOnNewLine = true
ShowReadingTime = true
ShowToc = false
draft = true
contentClass = "post-content-justified pan2-article"
# Kept private / unlisted while in review: remove draft=true and [build] when ready to publish.
[build]
    list = "never"
url = "/blogs/pan2-flash/"
[cover]
    image = "img/cover.jpg"
    alt = "PAN2-Flash 4-step NVFP4 world simulation at 704x1248"
    caption = "Rendered in 4 denoising calls with 11.66 GB PAN2-Flash NVFP4 (704×1248 @ 24 fps, 1.43 s on 4× GB200)."
    relative = true
    hiddenInSingle = false
[socialIcons]
    [[socialIcons.icon]]
      name = "twitter"
      url = "https://twitter.com/haoailab"
    [[socialIcons.icon]]
      name = "github"
      url = "https://github.com/hao-ai-lab/FastVideo"
+++

<div class="p2-byline">
  <span class="p2-by-team">FastVideo</span>
  <span class="p2-by-item"><a href="https://github.com/aryan5v">Aryan Kumar</a> <a href="https://x.com/aryan_xv" aria-label="Aryan X"><i class="fab fa-x-twitter"></i></a> <a href="https://www.linkedin.com/in/aryan-kumar01" aria-label="Aryan LinkedIn"><i class="fab fa-linkedin"></i></a></span>
  <span class="p2-by-sep">·</span>
  <span class="p2-by-item"><a href="https://github.com/SolitaryThinker">Will Lin</a> <a href="https://x.com/wlsaidhi" aria-label="Will X"><i class="fab fa-x-twitter"></i></a></span>
  <span class="p2-by-sep">·</span>
  <span class="p2-by-item"><a href="https://github.com/zhisbug">Hao Zhang</a> <a href="https://x.com/haozhangml" aria-label="Hao X"><i class="fab fa-x-twitter"></i></a></span>
</div>

{{< socialBadges github="hao-ai-lab/FastVideo" huggingface="https://huggingface.co/FastVideo" slack="https://join.slack.com/t/fastvideo/shared_invite/zt-3f4lao1uq-u~Ipx6Lt4J27AlD2y~IdLQ" >}}

<nav class="p2-index" aria-label="Contents">
  <a href="#the-stack">The stack</a>
  <a href="#fastvae-1">FastVAE-1 &amp; Live</a>
  <a href="#encoder-bridge">Encoder bridge</a>
  <a href="#wren-1">Wren-1</a>
  <a href="#four-step-dit">Teacher SFT &amp; 4-step DiT</a>
  <a href="#benchmarks">Benchmarks</a>
  <a href="#cookbook">Cookbook</a>
  <a href="#gallery">Collage</a>
</nav>

Rollout cost sets the planning horizon of a world model. [PAN 2](https://arxiv.org/html/2611.38268v1) predicts collisions, fluid flow, and tabletop manipulation well, yet serving it takes **106.3 GB** of unique weights across four models, **100 forward passes** of a 29.2B diffusion transformer per clip, and **56.25 seconds** for a single 5-second video on four GB200 GPUs.

**PAN2-Flash** reworks all four stages of that stack. Every component can be adopted on its own or combined into a single compact runtime:

<div class="p2-ledger">
  <div class="p2-led-cell pop"><span class="p2-led-num">~70%</span><span class="p2-led-txt">smaller full stack (106.3 &rarr; 33.6 GB; DiT 5.8× smaller at 11.66 GB)</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">39–67×</span><span class="p2-led-txt">faster than Base PAN 2 on 4× GB200 (1.43 s / 2.86 s / 4.78 s for 5 / 10 / 15 s)</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">42.57</span><span class="p2-led-txt">Physics-IQ Verified (+0.70 over 29.2B 8-step FastPAN2)</span></div>
  <div class="p2-led-cell"><span class="p2-led-num">14.4×</span><span class="p2-led-txt">faster VAE decode (54 ms vs 779 ms Wan) with 1.2 s Live previews</span></div>
</div>

The carousel below plays **50-step Base PAN 2** (`100` forwards), **8-step FastPAN2** (`29.2B`), and **4-call PAN2-Flash NVFP4** (`11.66 GB`) in sync on matched prompts.

{{< pan2-threeway-carousel id="pan2-main-tri" >}}

---

## The stack at a glance {#the-stack}

In [FastPAN2](/blogs/fastpan2/), we cut 100 DiT forwards to 8 while leaving the 29.2B transformer, the separate 15.9 GB Qwen3.5 encoder, and the Wan2.2 decoder intact. In **PAN2-Flash**, each piece swaps independently. Dropping just our **11.66 GB 4-step DiT** into the standard Qwen + Wan pipeline runs 5 s video in **1.43 s** on 4× GB200 (**2.06×** faster than FastPAN2, **−43 GB VRAM/GPU**). Combining all four parts brings the full stack from **106.3 GB down to 33.6 GB**.

{{< pan2-fig name="fig_iso_stack_architecture" title="Figure 1. Standard PAN 2 or FastPAN2 (106.3 GB across four separate models) alongside the modular PAN2-Flash compact stack (33.6 GB, ~70% smaller). Highlighted components drop in independently." >}}

Most of these gains came from measuring where time and memory actually went at each stage rather than scaling up training compute. The decoder was the clearest example.

---

## 1. FastVAE-1: why a 3× larger decoder ran 13× faster {#fastvae-1}

Once four DiT calls finish in roughly a second on 4× GB200 (or ~3 seconds on a single GPU), Wan2.2's 3D causal VAE stops being negligible. Decoding `121×704×1248` frames takes **779 ms** on 1× GB200 and peaks around **17 GB** of activation memory.

Shrinking parameter count did not fix it. In a matched 4,000-step ablation on 1× GB200, a **14.3M-parameter high-resolution decoder took 740 ms**, whereas a **43.1M-parameter low-resolution decoder took 58 ms**: three times the weights, nearly thirteen times the speed. At `704×1248`, moving large high-resolution feature maps through HBM bounds latency far more than FLOPs.

**FastVAE-1** therefore keeps its 7-block causal residual trunk at low latent resolution (`31×44×78`) and expands only at the end. Flat regions reconstruct cleanly at that resolution, while fine text, foliage, and fingers soften. Instead of paying high-resolution compute across the entire frame, we run a selective two-pass loop at `61×88×156`:

1. Every spatial tile gets one fast pass.
2. A lightweight router selects the hardest **25% of tiles** (`858 / 3,432`) and routes only those tiles back through the same shared attention block for a second pass.
3. The router is supervised on the actual improvement (Δ) a second pass achieves on each tile, rather than raw reconstruction error, which avoids spending compute on irreducible noise.

Because FastVAE-1 decodes Wan2.2's exact 48-channel latent space (leaving Wan's encoder untouched for I2V and video continuation), it drops directly onto **Base PAN 2, FastPAN2, and PAN2-Flash** without retraining.

{{< pan2-fig name="fig_iso_fastvae_router" title="Figure 2. FastVAE-1 runs its 7-block trunk at low resolution and lifts only the top 25% of spatial tiles through a shared second-pass refinement block, decoding 704×1248 in 54 ms across PAN 2, FastPAN2, and PAN2-Flash." >}}

Comparing BF16 decoder weights apples-to-apples, **FastVAE-1 is 86 MB (`43.1M`) versus ~1.11 GB for stock Wan2.2's BF16 decoder** (`~92%` smaller; the `2.82 GB` checkpoint on disk bundles the encoder in FP32). Adding temporal residual loss and crop-boundary masking pushed **FastVAE-1 Quality** to **36.08 dB** median PSNR across 48 full-resolution videos and reduced LPIPS by **54% relative to FastVAE-1 Fast** (`0.0961` to `0.0438`). Stock Wan2.2 remains sharper on fine static textures (`37.71 dB`) and stays the default final decoder when maximum static detail is the priority.

{{< table title="Table 1. Complete decoder comparison across 48 full-resolution (704×1248) real videos (median). FastVAE-1 drops directly onto PAN 2, FastPAN2, and PAN2-Flash latents." >}}
| Decoder | BF16 Decoder Size | 1× GB200 Decode | PSNR (↑) | LPIPS (↓) | Temporal Err (↓) |
|---|---:|---:|---:|---:|---:|
| *Stock Wan2.2 Decoder* | ~1.11 GB *(2.82 GB FP32 enc+dec)* | 779 ms | 37.71 dB | 0.0161 | 0.0174 |
| **FastVAE-1 Fast** | 86 MB (43.1M) | **54 ms (14.4×)** | 33.40 dB | 0.0961 | 0.0186 |
| **FastVAE-1 Quality** | **86 MB (43.1M)** | **54 ms (14.4×)** | **36.08 dB** | **0.0438 (−54% vs Fast)** | **0.0182** |
{{</ table >}}

### Comparing decoders on the same latent

Comparing two separate generations hides decoder behavior behind sampling noise. Below, both decoders read the **exact same final 48-channel latent** at `1248×704` with identical crop, color conversion, and CRF-18 H.264 compression. Pause on moving fingers or wicker weave and toggle **2× Zoom**.

{{< pan2-sync-compare id="pan2-dec-cmp" mode="decoder" >}}

### Live stage previews during denoising

When full-resolution decoding takes 54 ms, decoding a `312×176` preview latent mid-denoising costs almost nothing. **FastVAE-1 Live** streams clean latent estimates on a single shared CUDA stream per GPU, avoiding per-session stream allocator fragmentation (`0` allocator flushes across 148-clip soaks and `0/74` observed final-frame diffs).

In interactive simulation, seeing motion early changes the feedback loop more than trimming another 100 ms off the final frame. You see rough scene framing at **0.90 s** and full **24 fps motion at 1.20 s** instead of waiting behind a blank frame until `3.12 s`, at **+3.9%** total overhead (`3.25 s` vs `3.12 s`).

{{< pan2-live-timeline >}}

*Queued media: single-wall-clock screen capture of Live off versus Live on (`0.9 s` layout, `1.2 s` motion, `3.25 s` final frame) will be dropped in here prior to publish.*

---

## 2. Encoder bridge: reusing the planner to encode its own plan {#encoder-bridge}

In standard PAN 2, a 20.2 GB planner (`Inkling-2-Mini` or `Wren-1`) writes a structured scene plan, and then a second 15.9 GB language model (`Qwen3.5 9B`) immediately reads that exact text again solely to produce conditioning tokens for the DiT.

We wanted to reuse the resident planner backbone and remove the 15.87 GB Qwen3.5 encoder without retraining the DiT. Two bugs broke our first attempts.

First, the two tokenizers split words differently. In *"A yellow toy bus rolls behind a flowerpot"*, Qwen encodes `" rolls"` as one token while Inkling splits `" roll"` and `"s"`, shifting every subsequent token index out of alignment. Pooling Inkling hidden states over Qwen's **character intervals** fixes the drift cleanly.

Second, ordinary feature MSE collapses spatial edits. Our first prototype lowered L2 loss steadily while assigning nearly identical similarity to shuffled wrong captions. When you change *"behind"* to *"in front of"*, roughly 95% of the prompt embedding stays fixed; what steers the video is the **difference vector after PAN 2's frozen prompt refiner**. Training a **261M-parameter (`0.52 GB`) 8-layer bridge** on **6,126 minimal-edit pairs** with raw, post-refiner, and edit-delta losses preserved those spatial shifts.

{{< pan2-fig name="fig_iso_bridge_dualpass" title="Figure 3. One resident Inkling or Wren backbone used twice. Pass 1 docks the planning LoRA to write scene plan W; Pass 2 lifts LoRA off, clears the KV cache, and projects four frozen layers through a 0.52 GB bridge into the unchanged prompt refiner." >}}

Across **150 withheld minimal-edit prompt families**, the `0.52 GB` bridge matches `15.87 GB` Qwen3.5 on semantic edit contrast (**`0.1286`** vs **`0.1276`**, wrong-caption floor **`−0.0026`**) while saving **15.35 GB** of encoder weights (`−5.4 GB` active VRAM). Because the current PyTorch path is slower than Qwen (`568–667 ms` vs `322–385 ms`) until `causal_conv1d` lands, Qwen3.5 remains the default encoder and the bridge ships as an opt-in memory-saving preview.

{{< table title="Table 2. Encoder Bridge (0.52 GB) vs. Stock Qwen3.5 9B (15.87 GB) across 150 withheld minimal-edit families (zero diffusion retraining)." >}}
| Metric | Inkling + 261M Bridge | Stock Qwen3.5 9B | Difference |
|---|---:|---:|---|
| **Encoder Weights** | **0.52 GB** | 15.87 GB | **−15.35 GB saved** |
| **Edit Contrast (150 families)** | **0.1286** | 0.1276 | +0.0010 (parity) |
| Own-Caption Alignment | 0.5488 | 0.5556 | −0.0068 (parity) |
| Wrong-Caption Control | −0.0026 | — | Clean zero-collapse floor |
| *Encoding Latency (1× GB200)* | *568–667 ms (PyTorch)* | **322–385 ms** | *Pending `causal_conv1d`* |
{{</ table >}}

---

## 3. Wren-1: physics-native conceptual planner (preview) {#wren-1}

A fast video renderer still depends on a conceptual planner that gets physical causality right and emits clean scene plans. Following Base Labs' [Nibbling](https://labs.baseten.co/) approach of auditing environments carefully and running focused post-training stages instead of noisy RL sweeps, we began post-training `Inkling-2-Mini-Base` (a looped 12-layer architecture evaluated across 3 recurrent visits) into **Wren-1**.

Even as an early rank-16 LoRA preview trained on physics-verified counterfactual triples, structured SFT with replay, targeted Nibbling on visual counting scenes, and an order-invariant binary reward, **Wren-1** improves three concrete metrics over the default chat planner:

- On our 288-question Forced-Choice Physics Probe (48 held-out groups × 3 counterfactuals × 2 swapped option orders across `gap`, `contact`, `incline`, `occlusion`, `overhang`, and `domino`), Wren-1 reaches **77.8%** (**`224 / 288`**, `+7.6 pts` over Released Mini's `70.1%`), doubles whole groups solved cleanly (**`12 → 24 / 48`**), and improves order-flip consistency from `67` to **`104 / 144`**.
- It generates **198 / 198** valid Physics-IQ JSON scene plans with **0 retries**, compared to 8 retries for Released Mini.
- Paired with PAN2-Flash on RBench robotics tasks, it reaches **0.398** task mean and lifts long-horizon planning from **`0.095` to `0.162`**.

{{< table title="Table 3. Forced-Choice Physics Probe (288 questions = 48 held-out groups × 3 counterfactual variants × 2 swapped option orders)." >}}
| Conceptual Planner | Correct / 288 | Accuracy | Both Orders Consistent | Whole Groups Solved |
|---|---:|---:|---:|---:|
| Inkling-2-Mini-Base | 160 / 288 | 55.6% | 70 / 144 | 2 / 48 |
| Released Inkling-2-Mini (chat) | 202 / 288 | 70.1% | 67 / 144 | 12 / 48 |
| **Wren-1 (Preview)** | **224 / 288** | **77.8% (+7.6)** | **104 / 144** | **24 / 48 (2.0×)** |
{{</ table >}}

We are continuing pre-release training on **Wren-1**, combining our verified physics environments with visually grounded contact rewards before releasing final planner weights.

---

## 4. Inside the 4-step DiT: teacher SFT, pruning, AnyFlow 2.0, and NVFP4 QAD {#four-step-dit}

### Step A — Heal continuation drift first (releasing the 1.1 GB Teacher LoRA)

Raw 50-step Base PAN 2 struggled to hold multi-frame prefixes in `continue_shot` mode, often drifting or blowing out within 0.25 seconds. Distilling directly from a drifting teacher would lock that drift into the 4-step student.

We filtered our 51k clip pool down to 23k clean real-world videos, removing **582 mid-clip hard cuts** with frozen **DINOv3** semantic cosine drops (unlike pixel difference, DINOv3 does not false-trigger on fast legitimate motion). We then trained a reversible **1.1 GB rank-64 video-only LoRA** for 500 steps across all four conditioning modes (`40% continue_shot`, `30% first_frame`, `25% t2v`, `5% first_last_frame`) with 2× boundary weighting. Prefix continuation PSNR rose from **19.2 to 33.6 dB** (4-latent) and **15.4 to 31.2 dB** (8-latent), lifting 50-step Physics-IQ Verified from `43.76` to **`44.25`**. We are releasing this **1.1 GB LoRA** as a standalone upgrade for Base PAN 2.

<div class="p2-sft-grid">
  <div class="p2-sft-head">
    <span></span>
    <div class="p2-sft-arm" style="grid-column:2 / span 3;">Base PAN 2 (50 steps)</div>
    <span></span>
    <div class="p2-sft-arm pop" style="grid-column:6 / span 3;">Teacher LoRA SFT (rank-64, 500 steps · releasing)</div>
    <span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small><span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small>
  </div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip A</b><span>10.3 &rarr; <em>23.9 dB</em></span></div><img src="img/teacher_sft/csf_p035_base_6.jpg" alt="Clip A base 0.25s"><img src="img/teacher_sft/csf_p035_base_12.jpg" alt="Clip A base 0.5s"><img src="img/teacher_sft/csf_p035_base_24.jpg" alt="Clip A base 1.0s"><span></span><img src="img/teacher_sft/csf_p035_sft_6.jpg" alt="Clip A SFT 0.25s"><img src="img/teacher_sft/csf_p035_sft_12.jpg" alt="Clip A SFT 0.5s"><img src="img/teacher_sft/csf_p035_sft_24.jpg" alt="Clip A SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip B</b><span>11.3 &rarr; <em>24.6 dB</em></span></div><img src="img/teacher_sft/csf_p041_base_6.jpg" alt="Clip B base 0.25s"><img src="img/teacher_sft/csf_p041_base_12.jpg" alt="Clip B base 0.5s"><img src="img/teacher_sft/csf_p041_base_24.jpg" alt="Clip B base 1.0s"><span></span><img src="img/teacher_sft/csf_p041_sft_6.jpg" alt="Clip B SFT 0.25s"><img src="img/teacher_sft/csf_p041_sft_12.jpg" alt="Clip B SFT 0.5s"><img src="img/teacher_sft/csf_p041_sft_24.jpg" alt="Clip B SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip C</b><span>11.5 &rarr; <em>25.0 dB</em></span></div><img src="img/teacher_sft/csf_p047_base_6.jpg" alt="Clip C base 0.25s"><img src="img/teacher_sft/csf_p047_base_12.jpg" alt="Clip C base 0.5s"><img src="img/teacher_sft/csf_p047_base_24.jpg" alt="Clip C base 1.0s"><span></span><img src="img/teacher_sft/csf_p047_sft_6.jpg" alt="Clip C SFT 0.25s"><img src="img/teacher_sft/csf_p047_sft_12.jpg" alt="Clip C SFT 0.5s"><img src="img/teacher_sft/csf_p047_sft_24.jpg" alt="Clip C SFT 1.0s"></div>
  <p class="p2-sft-cap">Figure 4. Before vs. after 500-step rank-64 Teacher LoRA SFT on multi-frame shot continuation. Prefix PSNR climbs from 19.2 &rarr; 33.6 dB (4-latent) and 15.4 &rarr; 31.2 dB (8-latent), raising 50-step Physics-IQ from 43.76 to 44.25.</p>
</div>

### Step B — Prune in the redundancy valley, then fold without error

Skipping each of PAN 2's 44 blocks one at a time mapped out untouchable input/output anchors (`0–2`, `40–43`) and a clear redundancy valley across blocks `8–11`. Dropping blocks `8, 10, 11` (leaving block `9` as a bridge) and freezing the late text stream from block `32` cut **3.93B parameters** at **−0.01 zero-shot aesthetic**, right before deeper cuts fell by `−1.55` to `−3.51`.

Once the schedule locks to 4 steps, folding all 41 AdaLN timestep projections into an `8.1 MB` table (`−4.18B`, precomputed at batch 1 for exact cuBLAS parity), hoisting the 4-layer prompt refiner out of the denoising loop (`−1.09B`, `5 ms`), and dropping Qwen3.5's two unused top layers (`−428M`) removes **5.27B more parameters with `0.0` max RGB difference**.

{{< pan2-fig name="fig_dit_prune_fold_unified" title="Figure 5. Left: single-block omission probe across all 44 blocks guiding our cut (blocks 8, 10, 11 and frozen text stream 32–43). Right: DiT storage shrinking from 67.4 GB down to 11.66 GB packed NVFP4 (5.8× smaller)." >}}

{{< pan2-compression-stepper >}}

### Step C — VSA2 (`sp=0.50`), 4-step AnyFlow 2.0, and 11.66 GB NVFP4 QAD

Running 4 calls instead of FastPAN2's 8 leaves room for **5× denser sparse attention per step** (`VSA2 sp=0.50` vs `sp=0.90`). Starting from a 32-head PDD warm-start, we expand `proj_out` into **128 continuous shifted-σ (`shift=9.0`) curvature bases**, distill across all four conditioning modes using **AnyFlow 2.0 Dynamic Trajectory Rectification** with a full-rank FP32 critic, and fold `128 → 4` at export (`201 MB → 6 MB`).

Quantizing straight to NVFP4 without calibration hurt rollout stability. Running **45 minutes (150 steps on 4× GB200)** of **50/50 T2V + I2V streaming per-block reconstruction QAD** across all **333 block linears** cut block reconstruction error by **33.6%**, velocity error by **42.9%**, and free-rollout endpoint drift by **17.7%**.

{{< pan2-pipeline-animator >}}

### Synchronized system showcase (4 wins and 1 failure case)

Scrub frame-by-frame or switch to **0.25×** across five scenes, including robotics, billiard contact, stop-motion paper folding, carved wood text, and a spatial-occlusion failure case.

{{< pan2-sync-compare id="pan2-sys-cmp" mode="systems" >}}

---

## 5. Benchmarks and 3.5× real-time serving on 4× GB200 {#benchmarks}

On the full **198-video seed-42 fixed-plan Physics-IQ** benchmark, 4-call **11.66 GB PAN2-Flash NVFP4** scores **42.57 Verified** (**+0.70** over 29.2B 8-step FastPAN2 at **41.87**) and lowers pixel MSE (`0.00493 → 0.00464`). It matches its 41.4 GB BF16 teacher on 7-dim VBench (**74.90** vs **75.01**, saving `29.7 GiB` on 1× GB200) and stays within **0.0014** on World Models' Last Exam in Physics (`0.4144` vs `0.4158`).

{{< pan2-fig name="fig_benchmarks_unified" title="Figure 6. Seed-42 fixed-plan Physics-IQ Verified and pixel MSE across 198 clips. PAN2-Flash NVFP4 clears unpruned 29.2B 8-step FastPAN2 in half the calls and 5.8× less DiT storage." >}}

On the same **4× GB200** node (`704×1248 @ 24 fps`, compiled Qwen3.5 + DiT + 4-GPU parallel Wan2.2 VAE + host transfer), **PAN2-Flash NVFP4** renders 5 s in **1.43 s** (**3.5× real time**, **2.06×** faster than FastPAN2, **39.3×** faster than Base PAN 2), 10 s in **2.86 s** (**56.5×** faster than Base), and 15 s in **4.78 s** (**67.2×** faster than Base) at **54 dB agreement** against eager execution while saving **43 GB VRAM per GPU**.

{{< pan2-fig name="fig_latency_breakdown_unified" title="Figure 7. Warm 4× GB200 end-to-end latency across 5 s, 10 s, and 15 s clips (left) and stage-by-stage timing breakdown for PAN2-Flash NVFP4 (right). At 11.66 GB, the packed DiT fits natively on RTX 5090 and DGX Spark." >}}

<details class="pan2-details">
<summary>4× GB200 runtime optimizations (54 dB agreement) &amp; Blackwell kernel dispatch</summary>

1. **Fused NVLink5 Ulysses All-to-All (`FASTVIDEO_ULYSSES_A2A=auto`):** Direct NVLink5 P2P copies replace NCCL `AllToAll4D` launches across all 41 blocks.
2. **Per-shape Blackwell FP4 dispatch:** Routes `ff.fc_in` (`N>=16384`) to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` (`packed_k>=8192`) to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass`.
3. **Shared `to_qkv` + `to_gate_compress` input:** Fused in BF16 and quantized once in NVFP4.
4. **Rank-0 BF16 parallel VAE + pinned NVLink-C2C transfer:** Cuts host copy time from `704 ms` to `4 / 7 / 11 ms`.
5. **Compiled Qwen3.5 only (`torch.compile(dynamic=True)`):** Cuts text encoding `375 ms → 151–155 ms` while keeping the DiT eager around VSA2.
6. **Serving note:** Pass `VSA_sparsity=0.50` explicitly when calling `ForwardBatch` directly; the default `0.0` falls back to dense attention.

</details>

---

## 6. FastVideo Cookbook: running PAN2-Flash {#cookbook}

### Recipe 1 — 4-Step Text-to-Video & First-Frame I2V

```bash
# 4× GB200 real-time serving (1.43 s for 5 s, 2.86 s for 10 s, 4.78 s for 15 s)
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --realtime --compile-text --num-gpus 4 --num-frames 121 \
  --prompt "A white billiard ball rolls into a stationary blue ball on green felt. The blue ball moves away after contact. A third yellow ball stays still." \
  --out billiards.mp4
```

### Recipe 2 — Video Continuation & First+Last Frame Interpolation

```bash
# Causal multi-frame continuation (k=4 -> 13 prefix frames; k=8 -> 29 prefix frames)
python -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-BF16 \
  --prefix-video prefix_clip.mp4 --prefix-latent-k 4 --clamp-cond-latents \
  --prompt "The robot gripper lowers the blue cube into the tray and releases its fingers." \
  --out continued.mp4

# First-and-last-frame interpolation (isolated still anchors)
python -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --image start.png --last-image end.png \
  --prompt "Smooth camera orbit between the two views with steady lighting." \
  --out interp.mp4
```

### Recipe 3 — Release Artifacts

| Artifact | Precision &amp; Size | Target Hardware | Hugging Face |
|---|---|---|---|
| **PAN2-Flash-4-Step-NVFP4** | NVFP4 QAD (`11.66 GB` DiT) | GB200, B200/B300, RTX 5090, DGX Spark | `FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4` *(pre-release)* |
| **PAN2-Flash-4-Step-BF16** | Folded BF16 (`41.40 GB` DiT) | Hopper, Ada, Blackwell | `FastVideo/FastVideo-PAN2-Flash-4-Step-BF16` *(pre-release)* |
| **PAN2-Unified-LoRA-SFT** | Rank-64 BF16 LoRA (`1.1 GB`) | Drop-in for Base 29.2B PAN 2 | *Upcoming FastVideo HF release* |
| **FastVAE-1 + Live** | BF16 decoder (`86 MB`) | Drop-in for PAN 2, FastPAN2 &amp; Flash | *Preview release* |
| **Encoder Bridge &amp; Wren-1** | `0.52 GB` bridge + planner LoRA | Shared Inkling backbone stack | *Preview release* |

---

## 7. Showcase Collage {#gallery}

A mixed-size collage of 4-call **PAN2-Flash** generations across fluid viscosity, rigid-body collisions, robotics, stop-motion texture, carved text, and fast spray motion, alongside three queued slots for upcoming long-horizon and continuation reels.

{{< pan2-video-collage >}}

---

## Limitations

- **Blackwell required for NVFP4:** Hopper and older GPUs should run `PAN2-Flash-4-Step-BF16` (`41.40 GB`).
- **Fixed 4-step folded schedule:** Pre-folding AdaLN and the `128 → 4` output head removes runtime overhead and locks exported checkpoints to 4 steps.
- **Preview modules:** Stock Wan2.2 stays default when fine static detail is the priority; the Encoder Bridge runs slower than Qwen pending `causal_conv1d`; and Wren-1 remains in active pre-release training for tighter visual-contact grounding.
- **Rare FlashInfer FP4 nondeterminism:** Across `>1,900` GB200 soak runs, `5 / 1,932` repeated NVFP4 runs showed slight run-to-run divergence starting at DiT call 3 from identical inputs.

## Acknowledgements

We thank the teams whose open models, kernels, and writing made this work possible:

- [**PAN 2**](https://arxiv.org/html/2611.38268v1) (*PAN Team at IFM, MBZUAI, and Carnegie Mellon University*) for open-sourcing PAN 2, its Generative Latent Prediction framework, and its evaluation suite.
- **Thinking Machines** for **Inkling-2-Mini**, the looped conceptual backbone behind our Encoder Bridge and Wren-1 planner work.
- [**Base Labs (Baseten)**](https://labs.baseten.co/) for **Nibbling**, both its open post-training methodology on audited environments and the clarity of its technical writing.
- **Meta AI** for **DINOv3**, which powered our semantic hard-cut continuation filter.
- **Alibaba Wan &amp; Qwen Teams** for the **Wan2.2 48-channel causal VAE** and **Qwen3.5** text encoder.
- **NVIDIA FastGen &amp; AnyFlow 2.0**, **FlashInfer** (Blackwell FP4 kernels), [**FastPAN2 / VSA2**](/blogs/fastpan2/), the [**vLLM project**](https://vllm.ai/), [**NVIDIA**](https://www.nvidia.com/en-us/), and [**MBZUAI**](https://mbzuai.ac.ae/) for their support of FastVideo.

<style>
/* Calm editorial deck3 system — bound strictly to PaperMod's light & .dark classes */
.pan2-article {
  --p2-pop: #E8400C;
  --p2-ink: #181816;
  --p2-muted: #686762;
  --p2-border: #e4e3dd;
  --p2-surface: #f7f6f2;
}
.dark .pan2-article, body.dark .pan2-article {
  --p2-pop: #FF6333;
  --p2-ink: #ededf0;
  --p2-muted: #9b9ca4;
  --p2-border: #34363e;
  --p2-surface: #24252a;
}

.pan2-article h2 {
  font-family: "Iowan Old Style", "Charter", "Palatino Linotype", Georgia, serif;
  letter-spacing: -0.015em;
  font-weight: 600;
}
.pan2-article h3 {
  font-family: "Iowan Old Style", "Charter", Georgia, serif;
  font-weight: 600;
}
.pan2-article a { text-decoration-color: rgba(232,64,12,.38); }
.dark .pan2-article a, body.dark .pan2-article a { text-decoration-color: rgba(255,99,51,.42); }

.post-single .entry-cover { max-width: 840px; margin: 0 auto 1.35rem; }
.post-single .entry-cover img { border-radius: 5px; display: block; margin: 0 auto; border: 1px solid var(--p2-border, #e4e3dd); }
.post-single .entry-cover p { font-size: 0.82rem; color: var(--p2-muted, #686762); text-align: center; margin-top: 0.5rem; }

/* Clean top author byline */
.p2-byline {
  display:flex; align-items:baseline; flex-wrap:wrap; gap:8px;
  margin: 0.2rem 0 0.75rem; padding: 7px 0;
  border-top: 1px solid var(--p2-border); border-bottom: 1px solid var(--p2-border);
  font-size: 0.88rem; color: var(--p2-muted);
}
.p2-by-team { font-weight: 600; color: var(--p2-ink); margin-right: 4px; }
.p2-by-item a { color: var(--p2-ink); text-decoration: none; }
.p2-by-item a:hover { color: var(--p2-pop); }
.p2-by-sep { color: var(--p2-muted); }

/* Quiet inline contents strip (no sticky pill bar) */
.p2-index {
  display:flex; flex-wrap:wrap; gap:6px 16px;
  margin: 0.75rem 0 1.4rem; padding: 8px 0;
  border-bottom: 1px solid var(--p2-border);
  font-size: 0.82rem;
}
.p2-index a {
  color: var(--p2-muted); text-decoration: none;
  border-bottom: 1px solid transparent; padding-bottom: 1px;
  transition: color .15s, border-color .15s;
}
.p2-index a:hover { color: var(--p2-ink); border-bottom-color: var(--p2-pop); }

/* Flat editorial summary ledger (replaces SaaS KPI card boxes) */
.p2-ledger {
  display:grid; grid-template-columns:repeat(4, minmax(0,1fr));
  margin: 1.3rem 0 1.6rem;
  border-top: 1.5px solid var(--p2-ink);
  border-bottom: 1px solid var(--p2-border);
}
@media (max-width:680px){ .p2-ledger { grid-template-columns:repeat(2, minmax(0,1fr)); } }
.p2-led-cell { padding: 12px 12px 12px 0; }
.p2-led-cell + .p2-led-cell { border-left: 1px solid var(--p2-border); padding-left: 12px; }
@media (max-width:680px){
  .p2-led-cell:nth-child(3) { border-left: 0; padding-left: 0; border-top: 1px solid var(--p2-border); }
  .p2-led-cell:nth-child(4) { border-top: 1px solid var(--p2-border); }
}
.p2-led-num {
  display:block; font-family:"Iowan Old Style","Charter",Georgia,serif;
  font-size: 1.65rem; font-weight: 600; line-height: 1.12;
  color: var(--p2-ink); font-variant-numeric: tabular-nums;
}
.p2-led-cell.pop .p2-led-num { color: var(--p2-pop); }
.p2-led-txt { display:block; font-size: 0.77rem; line-height: 1.42; margin-top: 5px; color: var(--p2-muted); }

/* Inline SVG figure wrapper */
.p2-fig { margin: 1.55rem 0 1.75rem; }
.p2-fig-stage { width: 100%; }
.p2-fig-cap {
  margin-top: 8px; padding-top: 7px; border-top: 1px solid var(--p2-border);
  font-size: 0.82rem; line-height: 1.5; color: var(--p2-muted);
}

/* Teacher SFT before/after grid (clean hairline framing, no outer box) */
.p2-sft-grid {
  margin: 1.45rem 0 1.65rem; padding: 12px 0;
  border-top: 1px solid var(--p2-border); border-bottom: 1px solid var(--p2-border);
}
.p2-sft-head, .p2-sft-row { display:grid; grid-template-columns:104px repeat(3,1fr) 12px repeat(3,1fr); gap:5px; align-items:center; }
.p2-sft-head { margin-bottom:6px; text-align:center; }
.p2-sft-arm {
  font-size: 11.5px; font-weight: 600; color: var(--p2-ink);
  border-bottom: 1.5px solid var(--p2-ink); padding-bottom: 4px;
}
.p2-sft-arm.pop { color: var(--p2-pop); border-bottom-color: var(--p2-pop); }
.p2-sft-head small { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.6px; color:var(--p2-muted); }
.p2-sft-row { margin-top:5px; }
.p2-sft-row img { width:100%; border-radius:2px; display:block; }
.p2-sft-lbl b { display:block; font-family:"Iowan Old Style","Charter",Georgia,serif; font-size:0.88rem; font-weight:600; color:var(--p2-ink); }
.p2-sft-lbl span { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.3px; color:var(--p2-muted); }
.p2-sft-lbl em { font-style:normal; color:var(--p2-pop); font-weight:600; }
.p2-sft-cap { margin:10px 0 0; font-size:0.81rem; line-height:1.5; color:var(--p2-muted); }
@media (max-width:640px) { .p2-sft-head, .p2-sft-row { grid-template-columns:68px repeat(3,1fr) 6px repeat(3,1fr); gap:3px; } }

.pan2-article .pan2-details { margin:1.1rem 0; padding:10px 0; border-top:1px solid var(--p2-border); border-bottom:1px solid var(--p2-border); }
.pan2-article .pan2-details summary { cursor:pointer; font-weight:600; font-size:0.9rem; color:var(--p2-ink); }
</style>
