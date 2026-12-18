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
    alt = "PAN2-Flash: 4-step NVFP4 world simulation at 704x1248"
    caption = "Rendered in 4 denoising calls with 11.66 GB PAN2-Flash NVFP4 (704×1248 @ 24 fps — 1.43 s on 4× GB200)."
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

<div class="p2-authors-top">
  <span class="p2-au-label">FASTVIDEO TEAM</span>
  <span class="p2-au-item"><a href="https://github.com/aryan5v">Aryan Kumar</a> <a href="https://x.com/aryan_xv" aria-label="Aryan X"><i class="fab fa-x-twitter"></i></a> <a href="https://www.linkedin.com/in/aryan-kumar01" aria-label="Aryan LinkedIn"><i class="fab fa-linkedin"></i></a></span>
  <span class="p2-au-sep">·</span>
  <span class="p2-au-item"><a href="https://github.com/SolitaryThinker">Will Lin</a> <a href="https://x.com/wlsaidhi" aria-label="Will X"><i class="fab fa-x-twitter"></i></a></span>
  <span class="p2-au-sep">·</span>
  <span class="p2-au-item"><a href="https://github.com/zhisbug">Hao Zhang</a> <a href="https://x.com/haozhangml" aria-label="Hao X"><i class="fab fa-x-twitter"></i></a></span>
</div>

{{< socialBadges github="hao-ai-lab/FastVideo" huggingface="https://huggingface.co/FastVideo" slack="https://join.slack.com/t/fastvideo/shared_invite/zt-3f4lao1uq-u~Ipx6Lt4J27AlD2y~IdLQ" >}}

<nav class="p2-toc" aria-label="Article sections">
  <span class="p2-toc-lbl">SECTIONS</span>
  <a href="#the-stack">0 · The Stack</a>
  <a href="#fastvae-1">1 · FastVAE-1 &amp; Live</a>
  <a href="#encoder-bridge">2 · Encoder Bridge</a>
  <a href="#wren-1">3 · Wren-1 Preview</a>
  <a href="#four-step-dit">4 · Teacher SFT &amp; 4-Step DiT</a>
  <a href="#benchmarks">5 · Benchmarks &amp; Serving</a>
  <a href="#cookbook">6 · Cookbook</a>
  <a href="#gallery">7 · Collage</a>
</nav>

A world model that plans has to imagine many futures — which means rollout cost decides how far ahead it can think. [PAN 2](https://arxiv.org/html/2611.38268v1) has unusually strong physical intuition across collisions, fluids, and manipulation, but running the full stack is heavy: **106.3 GB** of unique weights across four separate models, **100 forward passes** of a 29.2B diffusion transformer per clip, and **56.25 seconds** for a single 5-second video even on four GB200 GPUs.

With **PAN2-Flash**, we took the whole stack apart and rebuilt every layer so it stays fast, modular, and physically faithful:

<div class="pan2-hero-stats">
  <div class="ph-card pop"><span class="ph-num">~70%</span><span class="ph-lbl">smaller full stack (106.3 GB → 33.6 GB; DiT 5.8× smaller at 11.66 GB)</span></div>
  <div class="ph-card"><span class="ph-num">39–67×</span><span class="ph-lbl">faster than Base PAN 2 on 4× GB200 (1.43 s 5 s · 2.86 s 10 s · 4.78 s 15 s)</span></div>
  <div class="ph-card"><span class="ph-num">42.57</span><span class="ph-lbl">Physics-IQ Verified maintained (+0.70 over 29.2B 8-step FastPAN2)</span></div>
  <div class="ph-card"><span class="ph-num">14.4×</span><span class="ph-lbl">faster VAE decode (54 ms vs 779 ms Wan) with 1.2 s Live previews</span></div>
</div>

Before reading a single equation, judge the physics directly. Step through the synchronized 3-way carousel below comparing **50-step Base PAN 2** (`100` forwards), **8-step FastPAN2** (`29.2B`), and **4-call PAN2-Flash NVFP4** (`11.66 GB`) on the exact same prompts:

{{< pan2-threeway-carousel id="pan2-main-tri" >}}

---

## The stack at a glance {#the-stack}

In [FastPAN2](/blogs/fastpan2/), we cut 100 DiT forwards to 8 while keeping the full 29.2B transformer, the separate 15.9 GB Qwen3.5 text encoder, and the slow Wan2.2 decoder untouched. In **PAN2-Flash**, every piece can swap in independently — use just our **11.66 GB 4-step DiT** inside the standard Qwen + Wan benchmark pipeline (**1.43 s** on 4× GB200, **2.06× faster than FastPAN2** at **−43 GB VRAM/GPU**), or combine all four pieces to shrink the full stack by **~70%** (`106.3 GB → 33.6 GB`):

{{< image src="img/fig_iso_stack_architecture.svg" alt="Exploded isometric comparison of PAN 2 or FastPAN2 (106.3 GB across Inkling/Wren planner, Qwen3.5 9B text encoder, 67.4 GB DiT, and 1.11 GB BF16 Wan2.2 decoder) versus the PAN2-Flash compact stack (33.6 GB across shared Inkling/Wren backbone, 0.52 GB Encoder Bridge, 11.66 GB 4-step NVFP4 DiT, and 86 MB FastVAE-1)." width="100%" title="Figure 1. Standard PAN 2 / FastPAN2 (106.3 GB) versus the modular PAN2-Flash compact stack (33.6 GB, ~70% smaller). Every vermilion block drops in independently." >}}

Like Base Labs' [Nibbling](https://labs.baseten.co/) report on making reasoning models radically leaner without sacrificing reliability, most of the real wins here did not come from throwing bigger runs at the wall. They came from asking stubbornly simple engineering questions at each stage — starting with the decoder.

---

## 1. FastVAE-1: why did a 3× larger decoder run 13× faster? {#fastvae-1}

Once four DiT calls finish in roughly a second on 4× GB200 (or ~3 seconds on a single GPU), Wan2.2's 3D causal VAE stops being an afterthought: decoding `121×704×1248` frames takes **779 ms** on 1× GB200 and eats **~17 GB** of peak activation memory.

Our first reflex was to make the decoder tiny. It backfired. In a matched 4,000-step ablation on 1× GB200, a **14.3M-parameter high-resolution decoder took 740 ms**, while a **43.1M-parameter low-resolution decoder took 58 ms** — three times the parameters, nearly thirteen times the speed. At `704×1248`, moving giant high-resolution feature maps through HBM dominates latency far more than FLOPs or weight count.

So we flipped the architecture. **FastVAE-1** puts its 7-block causal residual trunk at low latent resolution (`31×44×78`) and only expands at the very end. That fixes speed immediately, at the expected cost: flat backgrounds look great, while fine text, foliage, and hand edges soften.

Rather than paying high-resolution compute across every pixel, we added a **selective refinement loop** at `61×88×156`:

1. Every spatial tile gets **one fast pass**.
2. A lightweight router picks the hardest **25% of tiles** (`858 / 3,432`) and sends *only* those tiles back through the **same shared attention block** for a second pass.
3. The router is not trained on raw error (which wastes compute on irreducible noise); it is trained on the **actual improvement (Δ)** a second pass buys on that tile.

Because FastVAE-1 decodes **Wan2.2's exact 48-channel latent space** (leaving Wan's encoder untouched for I2V and video continuation), it is a **zero-retraining drop-in that works identically with Base PAN 2, FastPAN2, and PAN2-Flash**.

{{< image src="img/fig_iso_fastvae_router.svg" alt="Animated isometric drawing of FastVAE-1: 43.1M low-resolution trunk (58 ms vs 740 ms high-res) feeding a tile tray where 25% of tiles rise along the z axis to route through a shared second-pass attention block before the 4x4 RGB shuffle (54 ms total, 14.4x faster than Wan2.2)." width="100%" title="Figure 2. FastVAE-1 architecture. Doing the heavy work at low resolution and routing only the top 25% of tiles for a second pass delivers 14.4× faster complete decoding (54 ms vs 779 ms Wan) across PAN 2, FastPAN2, and PAN2-Flash." >}}

Comparing BF16 decoder weights apples-to-apples, **FastVAE-1 is 86 MB (`43.1M`) versus ~1.11 GB for stock Wan2.2's BF16 decoder** (`~92%` smaller; the `2.82 GB` file on disk also bundles the encoder in FP32). Adding temporal residual loss and crop-boundary masking pushed **FastVAE-1 Quality** to **36.08 dB** median PSNR across 48 full-resolution sources, cutting LPIPS by **54% relative to FastVAE-1 Fast** (`0.0961 → 0.0438`). Stock Wan2.2 remains sharper on fine static textures (`37.71 dB`) and stays the default final decoder when maximum static detail matters.

{{< table title="Table 1. Complete decoder comparison across 48 full-resolution (704×1248) real videos (median). FastVAE-1 drops cleanly onto PAN 2, FastPAN2, and PAN2-Flash latents." >}}
| Decoder | BF16 Decoder Size | 1× GB200 Decode | PSNR (↑) | LPIPS (↓) | Temporal Err (↓) |
|---|---:|---:|---:|---:|---:|
| *Stock Wan2.2 Decoder* | ~1.11 GB *(2.82 GB FP32 enc+dec)* | 779 ms | 37.71 dB | 0.0161 | 0.0174 |
| **FastVAE-1 Fast** | 86 MB (43.1M) | **54 ms (14.4×)** | 33.40 dB | 0.0961 | 0.0186 |
| **FastVAE-1 Quality** | **86 MB (43.1M)** | **54 ms (14.4×)** | **36.08 dB** | **0.0438 (−54% vs Fast)** | **0.0182** |
{{</ table >}}

### Isolating decoder quality on the exact same final latent

Comparing two different generators on the same seed hides decoder differences behind sampling variance. The rolling inspector below decodes the **exact same final 48-channel latent** through both Stock Wan2.2 and FastVAE-1 at native `1248×704`, with identical crop, color conversion, and CRF-18 H.264 compression. Pause on the moving fingers or wicker weave and click **2× Inspect**:

{{< pan2-sync-compare id="pan2-dec-cmp" mode="decoder" >}}

### Why Live stages change how generation feels

When a decoder runs in 54 ms at full resolution, decoding a `312×176` preview latent mid-denoising is nearly free. **FastVAE-1 Live** streams clean latent estimates on a **single shared CUDA stream per GPU** (eliminating per-session stream allocator fragmentation, verified with `0` allocator flushes across 148-clip soaks and `0/74` observed final-frame diffs).

In interactive world simulation, **time to first motion matters more than shaving 100 ms off the end**: you know at **1.2 seconds** whether the physics and framing worked — long before a blank spinner would finish at `3.12 s` — for just **+3.9%** total overhead (`3.25 s` vs `3.12 s`):

{{< pan2-live-timeline >}}

<div class="p2-slot-box">
  <span class="p2-slot-tag">MEDIA SLOT · LIVE RECORDING</span>
  <strong>Single-Wall-Clock Screen Capture (Live Off vs. Live On)</strong>
  <p>Queued capture showing Live Off (blank until 3.12 s) next to Live On (~0.9 s composition → 1.2 s 24 fps motion → 3.25 s final frame) advancing against one shared wall clock.</p>
</div>

---

## 2. Encoder Bridge: can the planner also encode its own plan? {#encoder-bridge}

In Standard PAN 2, a 20.2 GB planner (`Inkling-2-Mini` or `Wren-1`) carefully writes a structured scene plan — and then a *second* 15.9 GB language model (`Qwen3.5 9B`) immediately reads that exact same text all over again just to produce conditioning tokens for the DiT.

Can we reuse the resident planner backbone and **delete the 15.87 GB Qwen3.5 encoder** without retraining a single DiT weight?

Two subtle traps broke our early attempts:

- **Tokenizers drift out of sync.** In *"A yellow toy bus rolls behind a flowerpot"*, Qwen encodes `" rolls"` as one token while Inkling splits it into `" roll"` + `"s"`. Naive index matching shifts every remaining word off by one. Mapping Inkling hidden states onto Qwen's **character intervals** aligns every word cleanly.
- **Average-feature MSE collapses spatial edits.** Our first prototype drove raw L2 loss down cleanly yet gave nearly identical scores to shuffled wrong captions. When you change *"behind"* to *"in front of"*, 95% of the prompt embedding stays the same — what actually steers the video is the **difference vector after PAN 2's frozen prompt refiner**. Training our **261M-parameter (`0.52 GB`) 8-layer bridge** on **6,126 minimal-edit pairs** with raw, post-refiner, and **edit-delta** losses taught it to preserve the exact conditioning shifts the DiT cares about.

{{< image src="img/fig_iso_bridge_dualpass.svg" alt="Animated isometric drawing of one resident Inkling/Wren backbone used twice: Pass 1 docks the planning LoRA to emit scene plan W; Pass 2 lifts LoRA off with cleared KV cache, taps four frozen layers (-31, -19, -7, -1) into a character-interval span aligner and 0.52 GB bridge saving 15.35 GB versus Qwen3.5." width="100%" title="Figure 3. One resident backbone used twice. Pass 1 writes the scene plan with planning LoRA docked; Pass 2 switches LoRA off, clears KV cache for a fresh plan-only pass, and projects four frozen layers through a 0.52 GB bridge into the frozen refiner." >}}

Across **150 withheld minimal-edit prompt families**, the `0.52 GB` bridge matches `15.87 GB` Qwen3.5 on semantic edit contrast (**`0.1286`** vs **`0.1276`**, wrong-caption floor **`−0.0026`**) while saving **15.35 GB** of encoder weights (`−5.4 GB` active VRAM). Because the current PyTorch path runs slower than Qwen (`568–667 ms` vs `322–385 ms`) until `causal_conv1d` lands, Qwen3.5 remains the default encoder while the bridge ships as an opt-in memory-saving preview:

{{< table title="Table 2. Encoder Bridge (0.52 GB) vs. Stock Qwen3.5 9B (15.87 GB) across 150 withheld minimal-edit families (zero diffusion retraining)." >}}
| Metric | Inkling + 261M Bridge | Stock Qwen3.5 9B | Takeaway |
|---|---:|---:|---|
| **Encoder Weights** | **0.52 GB** | 15.87 GB | **−15.35 GB saved** |
| **Edit Contrast (150 families)** | **0.1286** | 0.1276 | Matches Qwen (+0.0010) |
| Own-Caption Alignment | 0.5488 | 0.5556 | Parity (−0.0068) |
| Wrong-Caption Control | −0.0026 | — | Clean zero-collapse floor |
| *Encoding Latency (1× GB200)* | *568–667 ms (PyTorch)* | **322–385 ms** | *Pending `causal_conv1d`* |
{{</ table >}}

---

## 3. Wren-1: toward a physics-native conceptual planner (preview) {#wren-1}

A fast perceptual renderer only shines when the conceptual planner directing it understands physical causality and never emits broken JSON. Inspired by Base Labs' [Nibbling](https://labs.baseten.co/) — auditing environments carefully and training lightweight, high-signal post-training stages rather than bloated RL runs — we began post-training `Inkling-2-Mini-Base` (a compact looped architecture with 12 recurrent shared layers evaluated across 3 visits) into **Wren-1**.

Even as an early rank-16 LoRA preview trained on physics-verified counterfactual triples, structured SFT + replay, selective Nibbling on visual counting geometries, and an order-invariant binary reward, **Wren-1** already delivers three clear gains over the default chat planner:

- **Doubles whole physics groups solved cleanly (`12 → 24 / 48`):** On our 288-question Forced-Choice Physics Probe (48 held-out groups × 3 counterfactuals × 2 swapped option orders across `gap`, `contact`, `incline`, `occlusion`, `overhang`, and `domino`), Wren-1 reaches **77.8%** (**`224 / 288`**, `+7.6 pts` over Released Mini's `70.1%`) while cutting order-flip inconsistency sharply (`67 → 104 / 144` both orders consistent).
- **Zero-retry PAN 2 scene plans:** **198 / 198** valid Physics-IQ JSON plans with **0 retries** (versus 8 retries for Released Mini).
- **Stronger long-horizon robotics planning:** Reaches **0.398** RBench task mean on PAN2-Flash (lifting long-horizon planning from **`0.095 → 0.162`**).

{{< table title="Table 3. Forced-Choice Physics Probe (288 questions = 48 held-out groups × 3 counterfactual variants × 2 swapped option orders)." >}}
| Conceptual Planner | Correct / 288 | Accuracy | Both Orders Consistent | Whole Groups Solved |
|---|---:|---:|---:|---:|
| Inkling-2-Mini-Base | 160 / 288 | 55.6% | 70 / 144 | 2 / 48 |
| Released Inkling-2-Mini (chat) | 202 / 288 | 70.1% | 67 / 144 | 12 / 48 |
| **Wren-1 (Preview)** | **224 / 288** | **77.8% (+7.6)** | **104 / 144** | **24 / 48 (2.0×)** |
{{</ table >}}

We are actively continuing pre-release training on **Wren-1** — pairing our verified physics environments with visually grounded contact rewards — before releasing final Wren-1 weights alongside the full stack.

---

## 4. Inside the 4-step DiT: healing the teacher, pruning, AnyFlow 2.0, and NVFP4 QAD {#four-step-dit}

### Step A — Fix the data and teacher first (releasing our 1.1 GB Teacher LoRA)

Before distilling a single step, we hit a surprise: raw 50-step Base PAN 2 could not reliably hold multi-frame prefixes in `continue_shot` mode — scenes drifted or blew out within 0.25 seconds. Distilling from a drifting teacher would bake that drift permanently into our 4-step student.

We cleaned a 51k → 23k real-world clip pool, filtered **582 mid-clip hard cuts** using frozen **DINOv3** semantic cosine drops (unlike pixel difference, DINOv3 does not false-trigger on fast legitimate motion), and trained a reversible **1.1 GB rank-64 video-only LoRA** for 500 steps across all four conditioning modes (`40% continue_shot`, `30% first_frame`, `25% t2v`, `5% first_last_frame`) with 2× boundary weighting. Prefix continuation PSNR jumped from **19.2 → 33.6 dB** (4-latent) and **15.4 → 31.2 dB** (8-latent), lifting 50-step Physics-IQ Verified from `43.76` to **`44.25`**. We are releasing this **1.1 GB LoRA** as a drop-in continuation upgrade for Base PAN 2:

<div class="p2-sft-grid">
  <div class="p2-sft-head">
    <span></span>
    <div class="p2-sft-arm" style="grid-column:2 / span 3;">BASE PAN 2 · 50 steps</div>
    <span></span>
    <div class="p2-sft-arm pop" style="grid-column:6 / span 3;">TEACHER LoRA SFT · rank-64, 500 steps (releasing)</div>
    <span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small><span></span><small>0.25 s</small><small>0.5 s</small><small>1.0 s</small>
  </div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip A</b><span>10.3 → <em>23.9 dB</em></span></div><img src="img/teacher_sft/csf_p035_base_6.jpg" alt="Clip A base 0.25s"><img src="img/teacher_sft/csf_p035_base_12.jpg" alt="Clip A base 0.5s"><img src="img/teacher_sft/csf_p035_base_24.jpg" alt="Clip A base 1.0s"><span></span><img src="img/teacher_sft/csf_p035_sft_6.jpg" alt="Clip A SFT 0.25s"><img src="img/teacher_sft/csf_p035_sft_12.jpg" alt="Clip A SFT 0.5s"><img src="img/teacher_sft/csf_p035_sft_24.jpg" alt="Clip A SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip B</b><span>11.3 → <em>24.6 dB</em></span></div><img src="img/teacher_sft/csf_p041_base_6.jpg" alt="Clip B base 0.25s"><img src="img/teacher_sft/csf_p041_base_12.jpg" alt="Clip B base 0.5s"><img src="img/teacher_sft/csf_p041_base_24.jpg" alt="Clip B base 1.0s"><span></span><img src="img/teacher_sft/csf_p041_sft_6.jpg" alt="Clip B SFT 0.25s"><img src="img/teacher_sft/csf_p041_sft_12.jpg" alt="Clip B SFT 0.5s"><img src="img/teacher_sft/csf_p041_sft_24.jpg" alt="Clip B SFT 1.0s"></div>
  <div class="p2-sft-row"><div class="p2-sft-lbl"><b>Clip C</b><span>11.5 → <em>25.0 dB</em></span></div><img src="img/teacher_sft/csf_p047_base_6.jpg" alt="Clip C base 0.25s"><img src="img/teacher_sft/csf_p047_base_12.jpg" alt="Clip C base 0.5s"><img src="img/teacher_sft/csf_p047_base_24.jpg" alt="Clip C base 1.0s"><span></span><img src="img/teacher_sft/csf_p047_sft_6.jpg" alt="Clip C SFT 0.25s"><img src="img/teacher_sft/csf_p047_sft_12.jpg" alt="Clip C SFT 0.5s"><img src="img/teacher_sft/csf_p047_sft_24.jpg" alt="Clip C SFT 1.0s"></div>
  <p class="p2-sft-cap">Figure 4. Before vs. after 500-step rank-64 Teacher LoRA SFT on multi-frame shot continuation. Prefix PSNR jumps from 19.2 → 33.6 dB (4-latent) and 15.4 → 31.2 dB (8-latent), raising 50-step Physics-IQ from 43.76 to 44.25.</p>
</div>

### Step B — Prune where sensitivity bottoms out, then fold with zero error

Skipping each of PAN 2's 44 blocks one by one exposed untouchable input/output anchors (`0–2`, `40–43`) and a deep redundancy valley at blocks `8–11`. Removing blocks `8, 10, 11` (keeping block `9` as a bridge) and freezing the late text stream from block `32` cut **3.93B parameters** at **−0.01 zero-shot aesthetic**, right before the cliff where deeper cuts fell by `−1.55` to `−3.51`.

Once the schedule locks to 4 steps, folding all 41 AdaLN timestep projections into an `8.1 MB` table (`−4.18B`, precomputed at batch 1 for exact cuBLAS parity), hoisting the 4-layer prompt refiner out of the denoising loop (`−1.09B`, `5 ms`), and trimming Qwen3.5's two unused top layers (`−428M`) removes **5.27B more parameters with `0.0` max RGB difference**:

{{< image src="img/fig_dit_prune_fold_unified.svg" alt="Two-panel deck3-styled chart: Left shows single-block omission relative L2 sensitivity across 44 blocks highlighting removed blocks 8, 10, 11 in vermilion and frozen text stream 32-43; Right shows DiT weight waterfall shrinking from 67.4 GB to 54.9 GB pruned, 41.4 GB folded BF16, and 11.66 GB packed NVFP4." width="100%" title="Figure 5. Left: 44-block omission probe guiding our cut (blocks 8, 10, 11 + freeze text 32–43). Right: DiT weight waterfall from 67.4 GB down to 11.66 GB NVFP4 (5.8× smaller)." >}}

Step interactively through all 44 blocks below:

{{< pan2-compression-stepper >}}

### Step C — VSA2 (`sp=0.50`), 4-step AnyFlow 2.0, and 11.66 GB NVFP4 QAD

Because **PAN2-Flash** runs in 4 calls instead of FastPAN2's 8, we afford **5× richer sparse attention per step** (`VSA2 sp=0.50` vs `sp=0.90`). Starting from a 32-head PDD warm-start, we expand `proj_out` into **128 continuous shifted-`σ` (`shift=9.0`) curvature bases**, distill across all four conditioning modes using **AnyFlow 2.0 Dynamic Trajectory Rectification** with a full-rank FP32 critic, fold 128→4 at export (`201 MB → 6 MB`), and finish with **45 minutes (150 steps, 4× GB200)** of **50/50 T2V+I2V streaming per-block reconstruction NVFP4 QAD** across all **333 block linears** (`−33.6%` block error, `−42.9%` velocity error, `−17.7%` rollout drift):

{{< pan2-pipeline-animator >}}

### Synchronized system showcase (5 rolling cases — wins & an honest difficult case)

Scrub frame-by-frame or switch to **0.25× slow replay** across five diverse prompts — including robotics, billiard contact, stop-motion paper style, weathered carved text, and an honest spatial-occlusion failure case:

{{< pan2-sync-compare id="pan2-sys-cmp" mode="systems" >}}

---

## 5. Benchmarks and 3.5× real-time serving on 4× GB200 {#benchmarks}

On the full **198-video seed-42 fixed-plan Physics-IQ** benchmark, 4-call **11.66 GB PAN2-Flash NVFP4** reaches **42.57 Verified** (**+0.70** over 29.2B 8-step FastPAN2 at **41.87**), lowers pixel MSE (`0.00493 → 0.00464`), matches its 41.4 GB BF16 teacher on 7-dim VBench (**74.90** vs **75.01**, `−29.7 GiB` on 1× GB200), and matches BF16 **within 0.0014** on World Models' Last Exam in Physics (`0.4144` vs `0.4158`):

{{< image src="img/fig_benchmarks_unified.svg" alt="Unified horizontal bar chart comparing Physics-IQ Verified (higher better) and Pixel MSE (lower better) across PAN 2 + LoRA SFT (44.25), Base PAN 2 (43.76), FastPAN2 8-step (41.87), PAN2-Flash BF16 4-step (42.30), and PAN2-Flash NVFP4 4-step (42.57 in vermilion)." width="100%" title="Figure 6. Seed-42 fixed-plan Physics-IQ Verified and pixel MSE across 198 clips. PAN2-Flash NVFP4 beats unpruned 29.2B 8-step FastPAN2 in half the calls and 5.8× less DiT storage." >}}

On the exact same **4× GB200** node (`704×1248 @ 24 fps`, prepared captions + Qwen3.5 + DiT + 4-GPU parallel Wan2.2 VAE + host transfer), **PAN2-Flash NVFP4** renders 5 s in **1.43 s** (**3.5× real time**, **2.06×** faster than FastPAN2, **39.3×** faster than Base PAN 2), 10 s in **2.86 s** (**56.5×** faster than Base), and 15 s in **4.78 s** (**67.2×** faster than Base) at **54 dB agreement** against eager execution while saving **43 GB VRAM per GPU**:

{{< image src="img/fig_latency_breakdown_unified.svg" alt="Two-panel deck3-styled chart: Left compares 4x GB200 warm end-to-end latency across 5s, 10s, and 15s clips for FastPAN2 (2.95s, 5.39s, 8.20s), Flash BF16 (1.55s, 3.37s, 5.58s), and Flash NVFP4 (1.43s, 2.86s, 4.78s in vermilion); Right breaks down Flash NVFP4 into DiT, 4-GPU parallel Wan VAE, compiled Qwen, and hoisted refiner + pinned C2C D2H." width="100%" title="Figure 7. Combined 4× GB200 end-to-end latency (left) and PAN2-Flash NVFP4 stage breakdown (right). At 11.66 GB, the packed NVFP4 DiT also fits natively on desktop Blackwell GPUs (RTX 5090 and DGX Spark)." >}}

<details class="pan2-details">
<summary>4× GB200 runtime optimizations (54 dB agreement) &amp; Blackwell kernel dispatch</summary>

1. **Fused NVLink5 Ulysses All-to-All (`FASTVIDEO_ULYSSES_A2A=auto`):** Direct NVLink5 P2P copies replace NCCL `AllToAll4D` launches across all 41 blocks.
2. **Per-shape Blackwell FP4 dispatch:** Routes `ff.fc_in` (`N>=16384`) to `cute-dsl` (6,142 TFLOPs), `ff.fc_out` (`packed_k>=8192`) to `cudnn` (5,708 TFLOPs), and attention projections to `cutlass`.
3. **Shared `to_qkv` + `to_gate_compress` input:** Fused in BF16 and quantized once in NVFP4.
4. **Rank-0 BF16 parallel VAE + pinned NVLink-C2C transfer:** Cuts host copy time from `704 ms` to `4 / 7 / 11 ms`.
5. **Compiled Qwen3.5 only (`torch.compile(dynamic=True)`):** Cuts text encoding `375 ms → 151–155 ms`; keeps DiT eager around VSA2.
6. **Serving pitfall:** Always pass `VSA_sparsity=0.50` explicitly when calling `ForwardBatch` directly (the default `0.0` falls back to dense attention).

</details>

---

## 6. FastVideo Cookbook: Try PAN2-Flash {#cookbook}

### Recipe 1 — 4-Step Text-to-Video & First-Frame I2V (1 GPU or 4× GB200)

```bash
# 4× GB200 real-time serving (1.43 s for 5 s, 2.86 s for 10 s, 4.78 s for 15 s)
FASTVIDEO_ULYSSES_A2A=auto \
torchrun --nproc_per_node=4 -m release.flash_inference.run_flash_inference \
  --model FastVideo/FastVideo-PAN2-Flash-4-Step-NVFP4 --packed-nvfp4 \
  --realtime --compile-text --num-gpus 4 --num-frames 121 \
  --prompt "A white billiard ball rolls into a stationary blue ball on green felt. The blue ball moves away after contact. A third yellow ball stays still." \
  --out billiards.mp4
```

### Recipe 2 — Unified Video Continuation & First+Last Frame Interpolation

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

A mixed-size collage of 4-call **PAN2-Flash** generations spanning fluid viscosity, rigid-body collisions, robotics, stylized stop-motion, text/foliage detail, and fast motion — plus ready slots for additional long-horizon and multi-mode reels:

{{< pan2-video-collage >}}

---

## Limitations

- **Blackwell required for NVFP4:** Hopper and older GPUs should use `PAN2-Flash-4-Step-BF16` (`41.40 GB`).
- **Fixed 4-step folded schedule:** Pre-folding AdaLN and the 128→4 output head gives zero-overhead serving and locks exported checkpoints to 4 steps.
- **Preview modules maturing:** Stock Wan2.2 stays default when maximum fine-texture sharpness matters; the Encoder Bridge currently runs slower than Qwen pending `causal_conv1d`; and Wren-1 continues pre-release training toward stronger visual-contact grounding.
- **Rare FlashInfer FP4 nondeterminism:** Across `>1,900` GB200 soak runs, `5 / 1,932` repeated NVFP4 runs showed small run-to-run divergence starting at DiT call 3 from identical inputs.

## Acknowledgements

This work builds directly on an extraordinary open ecosystem — we gratefully acknowledge:

- [**PAN 2**](https://arxiv.org/html/2611.38268v1) (*PAN Team at IFM, MBZUAI, and Carnegie Mellon University*) for open-sourcing PAN 2, its Generative Latent Prediction framework, and its evaluation suite.
- **Thinking Machines** for **Inkling-2-Mini**, the looped conceptual backbone behind our Encoder Bridge and Wren-1 planner work.
- [**Base Labs (Baseten)**](https://labs.baseten.co/) for **Nibbling** — both its open methodology on audited environment post-training and the editorial clarity that inspired this write-up.
- **Meta AI** for **DINOv3**, which powered our semantic hard-cut continuation filter.
- **Alibaba Wan &amp; Qwen Teams** for the **Wan2.2 48-channel causal VAE** and **Qwen3.5** text encoder.
- **NVIDIA FastGen &amp; AnyFlow 2.0**, **FlashInfer** (Blackwell FP4 kernels), [**FastPAN2 / VSA2**](/blogs/fastpan2/), the [**vLLM project**](https://vllm.ai/), [**NVIDIA**](https://www.nvidia.com/en-us/), and [**MBZUAI**](https://mbzuai.ac.ae/) for their continued support of FastVideo.

<style>
/* Unified deck3 editorial styling: crisp paper/ink monochrome + #E8400C vermilion pop */
.pan2-article {
  --p2-pop: #E8400C;
  --p2-ink: #111111;
  --p2-muted: #666666;
  --p2-border: #d8d8d4;
  --p2-panel: #f7f7f5;
}
body.dark .pan2-article, .dark .pan2-article {
  --p2-pop: #FF5A26; --p2-ink: #ededeb; --p2-muted: #9a9a94; --p2-border: #2d3038; --p2-panel: #191a1f;
}
@media (prefers-color-scheme:dark) {
  body:not(.light) .pan2-article {
    --p2-pop: #FF5A26; --p2-ink: #ededeb; --p2-muted: #9a9a94; --p2-border: #2d3038; --p2-panel: #191a1f;
  }
}
.pan2-article h2 { font-family: "Iowan Old Style", "Charter", "Palatino Linotype", Georgia, serif; letter-spacing: -0.015em; }
.pan2-article h3 { font-family: "Iowan Old Style", "Charter", Georgia, serif; }
.pan2-article a { text-decoration-color: rgba(232,64,12,.4); }
.post-single .entry-cover { max-width: 820px; margin: 0 auto 1.4rem; }
.post-single .entry-cover img { border-radius: 8px; display: block; margin: 0 auto; border: 1px solid var(--p2-border, #d8d8d4); }
.post-single .entry-cover p { font-size: 0.82rem; color: var(--p2-muted, #666); text-align: center; margin-top: 0.45rem; }

.p2-authors-top {
  display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin: 0.25rem 0 0.85rem;
  padding: 8px 12px; border-top: 1.5px solid var(--p2-ink); border-bottom: 1px solid var(--p2-border);
  font-size: 0.86rem;
}
.p2-au-label { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:10px; font-weight:700; letter-spacing:.14em; color:var(--p2-pop); margin-right:6px; }
.p2-au-item a { color:var(--p2-ink); font-weight:600; text-decoration:none; }
.p2-au-item a:hover { color:var(--p2-pop); }
.p2-au-sep { color:var(--p2-muted); }

.p2-toc {
  position: sticky; top: 8px; z-index: 20;
  display:flex; align-items:center; gap:6px; flex-wrap:wrap;
  background: var(--theme, #ffffff); border: 1px solid var(--p2-border); border-left: 3px solid var(--p2-pop);
  border-radius: 6px; padding: 7px 11px; margin: 0.9rem 0 1.4rem;
  backdrop-filter: blur(8px);
}
body.dark .p2-toc, .dark .p2-toc { background: rgba(20,21,24,0.92); }
.p2-toc-lbl { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.5px; font-weight:700; letter-spacing:.14em; color:var(--p2-pop); margin-right:4px; }
.p2-toc a {
  font-family:"SF Mono",Menlo,Consolas,monospace; font-size:10.5px; color:var(--p2-muted);
  text-decoration:none; padding:2px 7px; border-radius:4px; border:1px solid transparent;
}
.p2-toc a:hover { color:var(--p2-ink); border-color:var(--p2-border); background:var(--p2-panel); }

.pan2-article .pan2-hero-stats { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:10px; margin:1.3rem 0 1.5rem; }
@media (max-width:680px){ .pan2-article .pan2-hero-stats{ grid-template-columns:repeat(2, minmax(0,1fr)); } }
.pan2-article .ph-card { background:transparent; border-top:2.5px solid var(--p2-ink); border-right:1px solid var(--p2-border); border-bottom:1px solid var(--p2-border); border-left:1px solid var(--p2-border); border-radius:4px; padding:11px 12px; }
.pan2-article .ph-card.pop { border-top-color: var(--p2-pop); }
.pan2-article .ph-num { display:block; font-family:"Iowan Old Style","Charter",Georgia,serif; font-size:1.7rem; font-weight:600; line-height:1.1; color:var(--p2-ink); font-variant-numeric:tabular-nums; }
.pan2-article .ph-card.pop .ph-num { color:var(--p2-pop); }
.pan2-article .ph-lbl { display:block; font-size:0.76rem; line-height:1.38; margin-top:5px; color:var(--p2-muted); }

.p2-slot-box { margin:1.1rem 0; padding:13px 16px; border:1.5px dashed var(--p2-border); border-radius:6px; background:var(--p2-panel); }
.p2-slot-tag { display:block; font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.8px; font-weight:700; letter-spacing:.14em; color:var(--p2-pop); margin-bottom:3px; }
.p2-slot-box p { margin:4px 0 0; font-size:0.86rem; color:var(--p2-muted); }

.p2-sft-grid { margin:1.3rem 0; padding:14px; border:1px solid var(--p2-border); border-radius:8px; background:var(--p2-panel); }
.p2-sft-head, .p2-sft-row { display:grid; grid-template-columns:108px repeat(3,1fr) 14px repeat(3,1fr); gap:5px; align-items:center; }
.p2-sft-head { margin-bottom:6px; text-align:center; }
.p2-sft-arm { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:10px; font-weight:700; letter-spacing:.1em; color:var(--p2-ink); border-bottom:1.5px solid var(--p2-ink); padding-bottom:3px; }
.p2-sft-arm.pop { color:var(--p2-pop); border-bottom-color:var(--p2-pop); }
.p2-sft-head small { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.8px; color:var(--p2-muted); }
.p2-sft-row { margin-top:5px; }
.p2-sft-row img { width:100%; border-radius:3px; display:block; }
.p2-sft-lbl b { display:block; font-family:"Iowan Old Style","Charter",Georgia,serif; font-size:0.9rem; color:var(--p2-ink); }
.p2-sft-lbl span { font-family:"SF Mono",Menlo,Consolas,monospace; font-size:9.5px; color:var(--p2-muted); }
.p2-sft-lbl em { font-style:normal; color:var(--p2-pop); font-weight:700; }
.p2-sft-cap { margin:10px 0 0; font-size:0.8rem; color:var(--p2-muted); }
@media (max-width:640px) { .p2-sft-head, .p2-sft-row { grid-template-columns:72px repeat(3,1fr) 6px repeat(3,1fr); gap:3px; } }

.pan2-article .pan2-details { margin:1.1rem 0; padding:10px 14px; border:1px solid var(--p2-border); border-radius:6px; }
.pan2-article .pan2-details summary { cursor:pointer; font-weight:650; font-size:0.9rem; color:var(--p2-ink); }
</style>
