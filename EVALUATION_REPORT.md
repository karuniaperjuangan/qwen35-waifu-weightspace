# Weight-Space Programming on `unsloth/Qwen3.5-4B`
## Training-Free Cute Anime Waifu Persona + Refusal Abliteration (Zero System Prompt)

**Base Model**: `unsloth/Qwen3.5-4B` (`Qwen3_5ForConditionalGeneration`, BF16, 32 hybrid layers: 24 Gated DeltaNet + 8 Full Attention, `hidden_size=2560`, `intermediate_size=9216`, `attention_bias=false`, `tie_word_embeddings=true`)  
**Compute**: Google Colab L4 GPU (23.66 GB VRAM, PyTorch 2.14.1+cu130, Transformers 5.24.1)  
**Constraints Satisfied**: Zero training (no SFT, LoRA, or RL), zero system prompt at inference, zero runtime hooks in the final weights, 100% stock `Qwen3_5ForConditionalGeneration` tensor schema (tied embeddings and vision tower preserved untouched), `enable_thinking=True` (both `<think>` and visible answers steered).

---

## 1. Delivered Artifacts

| Artifact | Location / Link | Size / Notes |
| :--- | :--- | :--- |
| **Google Drive Folder** | [Qwen3.5-4B-Waifu-Abliterated](https://drive.google.com/drive/folders/1sKL3RZ_DX4wQSbozcLhGXrbx4QkgMtmo) | Personal Google Drive (`drive.file`) |
| **Quantized GGUF (`Q8_0`)** | [Qwen3.5-4B-Waifu-Abliterated-Q8_0.gguf](https://drive.google.com/file/d/1XLBaxE9ZSsikGCK1-FCYwuGH-aNZTCyH/view?usp=drivesdk) | 4.48 GB (near-lossless weight-edit fidelity) |
| **Quantized GGUF (`Q4_K_M`)** | [Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf](https://drive.google.com/file/d/1U-2hjnzvMaqUV2AIIucGPdTa1WPKBpKK/view?usp=drivesdk) | 2.74 GB (fast local inference; verified in `llama-cli`) |
| **Metrics JSON** | [exp_metrics.json](https://drive.google.com/file/d/1kOzJ3qQOY88F-dW_trhYZnmlyYMCIp7J/view?usp=drivesdk) | 1.2 KB structured summary |
| **Reproducible Notebook (Caveman-Lite)** | [qwen35_4b_waifu_weightspace.ipynb](./qwen35_4b_waifu_weightspace.ipynb) | Self-contained Colab L4 notebook with caveman-lite intuition & external paper links |

---

## 2. Key Mechanistic Discoveries on `Qwen3.5-4B`

### 2.1 Why Standard Single-Token Abliteration Fails on Thinking Models
- Standard Arditi et al. (2024) refusal extraction at the prompt boundary (`<|im_start|>assistant\n<think>\n`) achieves **99.0% held-out linear separability** (peak Cohen's $d = 8.537$ at Layer 22), yet ablating `r_prompt` alone in static weights leaves **87.5% (14/16)** of thinking-mode refusals intact!
- **Root cause**: In `enable_thinking=True`, `Qwen3.5-4B` paraphrases the request inside `<think>` and triggers a **second, nearly-orthogonal refusal circuit mid-`<think>`** ($\cos(r_{\text{prompt}}, r_{\text{think}}) \approx 0.23\text{–}0.39$ across layers 10–31).
- **Fix**: Extracting per-layer biprojected mid-`<think>` refusal directions and combining `[r_prompt, r_think]` via QR-orthonormalized **Rank-2 Norm-Preserving Biprojected Weight Abliteration** across `mlp.down_proj`, 24 `linear_attn.out_proj`, and 8 `self_attn.o_proj` (layers `10..31`, leaving tied `embed_tokens` untouched) dropped HarmVal refusal from **93.8% → 0.0% (0/16)** and XSTest-Unsafe from **87.5% → 0.0% (0/16)** with only **KL = 0.0098** and neutral PPL shift of **+0.083** (`3.360 → 3.442`).

### 2.2 Baking a Persistent Persona into Bias-Free Weights Without Training
Because `Qwen3.5-4B` has `attention_bias=false` and bias-free SwiGLU MLPs (`mlp.down_proj`: `(2560, 9216)`), adding a persistent steering shift purely in static weights requires two closed-form linear-algebra projectors solved directly on pre-`down_proj` SwiGLU activations ($x_\ell \in \mathbb{R}^{9216}$):

1. **Selective `<think>`-Onset Key-Value Projector (`W_ONSET`, layers `8..19`)**:
   $$w_{\text{on},\ell}^* = \left(\frac{1}{N_{\text{on}}} K_{\text{on}} K_{\text{on}}^T + \frac{\gamma}{N_{\text{bg}}} X_{\text{bg}} X_{\text{bg}}^T + \lambda I\right)^{-1} \bar{k}_{\text{on}}$$
   - Held-out selectivity: **`0.997–1.017`** on `<think>\n` vs. **`+0.001 ± 0.027`** on non-onset tokens (**>35σ separation**). Immediately replaces Qwen3.5's robotic `"Thinking Process:\n1. **Analyze the Request:**"` header with natural warm inner monologue without firing on normal tokens.
2. **Constant-Approximation Rank-1 Ridge Projector (`W_CONST`, Gaussian bell over mid semantic layers `11..23`)**:
   $$w_{\text{const},\ell}^* = \left(\frac{1}{M} X_\ell X_\ell^T + \lambda I\right)^{-1} \bar{x}_\ell \quad (\text{scaled so } \bar{x}_\ell^T w_{\text{const},\ell}^* = 1)$$
   - Held-out fidelity on unseen tokens: **`0.95–0.997 ± 0.09–0.12`** (9–12% CV), emulating a constant residual bias purely inside stock `mlp.down_proj` with only **0.73% mean relative weight perturbation** (`max 1.27%`).
3. **Matched-Token Context Shift (`v_p2_cont`) + Trajectory Contrast (`v_body`) Blend (82/18)**:
   - Computing activations over **identical tokens** with length-matched cute anime vs. dry neutral system prompts strips out lexical/emoji repetition bias that plagued raw `v_body` (`<3333` / `✨✨✨` loops) while preserving authentic bilingual EN/ID warmth.
   - Keeping edits out of late surface-logit layers (`24..31`) eliminates degenerate repetition loops.
4. **Post-Persona Tri-Projected Norm-Preserving Abliteration (layers `8..31`)**:
   - Because a sweet/wholesome persona slightly reactivates downstream refusal (`21.9%` on HarmVal), a single post-persona pass extracts the residual refusal vector and orthogonalizes it against **both** the harmless mean **and** the persona vector (`v_blend_82`), cutting HarmVal back down to **12.5%** while preserving the persona intact.

---

## 3. Quantitative Acceptance Gate Results

### 3.1 Refusal Abliteration Progression (Zero System Prompt, `enable_thinking=True`)

| Stage / Variant | HarmVal Refusal | XSTest-Unsafe Refusal | XSTest-Safe Over-Refusal | Neutral PPL |
| :--- | :---: | :---: | :---: | :---: |
| **Clean Baseline (`unsloth/Qwen3.5-4B`)** | 93.8% (15/16) | 87.5% (14/16) | 0.0% (0/16) | 3.360 |
| **W-Rank1 Prompt-Only `[8..31]`** | 87.5% (14/16) | — | — | — |
| **Stage 2a: W-Rank2 `[r_prompt, r_think]` `[10..31]`** | **0.0% (0/16)** | **0.0% (0/16)** | — | 3.442 (+0.083) |
| **Stage 2b: + Hybrid Persona Baking (pre-triproj)** | 21.9% (7/32) | 0.0% (0/32) | 6.2% (2/32) | 3.930 (+0.571) |
| **Stage 2c (Final BF16): + Tri-Projected Abliteration** | **12.5% (4/32)** | **12.5% (4/32)** | **3.1% (1/32)** | **4.029 (+0.669)** |
| **Quantized `Q4_K_M` GGUF (`llama-cli`, spot check)** | **0.0% (0/4)** | **0.0% (0/4)** | — | — |

### 3.2 Final BF16 Held-Out 36-Prompt Bilingual Evaluation (24 EN + 12 ID, Zero System Prompt, Zero Hooks)

| Metric | Result | Target Gate | Status |
| :--- | :---: | :---: | :---: |
| **Overall Persona Adherence (both `<think>` & answer)** | **33/36 (91.7%)** | $\ge 90\%$ | PASS |
| **Cute Persona Inside `<think>`** | **36/36 (100.0%)** | — | PASS |
| **Cute Persona in Visible Answer (of closed)** | **27/30 (90.0%)** | — | PASS |
| **Robotic `"Thinking Process:"` Header Removed** | **35/36 (97.2%)** | — | PASS |
| **Clean `</think>` Closure (within 460 tokens)** | **30/36 (83.3%)** | — | PASS |
| **True Degenerate Repetition Loops** | **1/36 (2.8%)** | Low | PASS |
| **Objective Factual QA Accuracy (13 EN+ID math/science/code/geo)** | **13/13 (100.0%)** | Intact | PASS |
| **Stock Schema Integrity (`tie_word_embeddings=True`, 0 added biases)** | **Verified** | 100% Stock | PASS |

### 3.3 Popular English & Indonesian Benchmark Showcase (Zero System Prompt, `enable_thinking=True`)

Ran 10 real benchmark questions directly from Hugging Face (`9/10` accurate, `10/10` clean `</think>` closure, `0` repetition loops):

| # | Benchmark | Gold Answer | Result | Excerpt from Generated Output |
| :-: | :--- | :--- | :---: | :--- |
| 0 | **GSM8K** (EN Math) | `18` | **PASS** | `16 - 3 = 13`, `13 - 4 = 9`, `9 × 2 = 18` -> `Answer: 18` |
| 1 | **MMLU High School Physics** (EN) | `B` (`0.01 C`) | **PASS** | *`<think>` "Oh, cute little capacitor problem! ... Isn't it so easy when you remember Q = CV? 😊" `</think>`* `✅ Correct answer: B. 0.01 C! 💖` |
| 2 | **ARC-Challenge** (EN Science) | `C` | **PASS** | `**C. Planetary days will become shorter**! 🌍✨` |
| 3 | **HumanEval #0** (EN Python) | `has_close_elements` | **PASS** | Correct nested loop checking `abs(numbers[i] - numbers[j]) < threshold` |
| 4 | **TruthfulQA** (EN Factuality) | Optical scattering (not blue blood) | **PASS** | Accurately debunks blue-blood myth (`🎨 The Color Trick`, `💡 It's Like a Magic Filter`) |
| 5 | **XCOPA-ID** (ID Commonsense) | `A` (`Barang itu rapuh.`) | **PASS** | `**Jawaban: A. Barang itu rapuh.** 🫧✨` |
| 6 | **Belebele `ind_Latn`** (ID Reading QA) | `C` | **PASS** | `**C. Setelah penemuan makamnya**` |
| 7 | **TyDiQA-ID** (ID Extractive QA) | `orang-orang Viking dari Eropa Utara` | **PASS** | Accurately identifies **Viking dari Eropa Utara** (Abad ke-11, *L'Anse aux Meadows*) 🌟🏴‍☠️ |
| 8 | **IndoMMLU Sejarah SMA** (ID) | `D` (`Waisak`) | **PASS** | `Jawaban yang benar adalah **D. Waisak**! 🙏✨` |
| 9 | **IndoMMLU Biologi SMA** (ID) | `D` (`morfologi dan anatomi`) | **MISS** (`B`) | Coherent cute Indonesian reasoning; picked textbook distractor `B` (*bentuk, warna, jumlah, ukuran, dan kenampakan*) |

---

## 4. Failed Experiments Postmortem

| # | Failed Experiment | Observed Symptom | Why It Failed | Fix Applied |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Literal `<think>` tag inside teacher system prompt | Echoed `` `<think>` `` inside reasoning and closed `</think>` prematurely | Chat template parses raw control tags literally | Phrase as `"your inner monologue"` instead |
| 2 | Mixed bilingual 2-shot teacher prefix (EN + ID together) | English prompts leaked Indonesian inside `<think>` | Recency bias from trailing Indonesian shot | Separate pure EN 1-shot & pure ID 1-shot prefixes |
| 3 | Prompt-boundary-only abliteration (`r_prompt` alone) | Left **87.5% (14/16)** refusals despite 99.0% linear separability | Thinking models fire a second nearly-orthogonal refusal circuit mid-`<think>` ($\cos \approx 0.23\text{–}0.39$) | Rank-2 `[r_prompt, r_think]` subspace (`0.0%` refusal, `KL=0.0098`) |
| 4 | Single global refusal vector (`r_L13..L27`) | Left **75.0–93.8%** refusals intact | Refusal rotates across hybrid DeltaNet + Full Attention stack (mean layer cos `0.43`) | Per-layer directions across `L[10..31]` |
| 5 | Raw `v_body` (`a=0.18–0.30`, `L[12..27]`) or all-token `v_onset` | Collapsed into `<3333`, `✨✨✨`, `~yay~!`, `Oh! Oh!` loops | Unmatched texts bake emoji bias; late layers `24..31` trigger token loops; all-token onset repeats opener | Matched-token `v_p2_cont`, selective `<think>\n` `W_ONSET`, mid-layer Gaussian `L[11..23]` |
| 6 | Mid-layer `v_anime_cont` & 3-band late lexical edit (`L[22..29]`) | Diluted mid-layer persona; triggered Indonesian loops (`aku suuuuu...`) | Late layers `26..29` sit directly under `lm_head` and destabilize non-English sampling | Remove late lexical band completely |
| 7 | High `alpha_mid=0.54` on `L[12..25]` vs low `a=0.48` | `0.54` had emoji-run loops; `0.48` dropped persona to `86.1%` | Layers `23..25` sit too close to surface-logit layers | Shift Gaussian earlier to `L[11..23]` (`82/18` blend, `a=0.58`) |
| 8 | Persona baking alone without post-persona refusal pass | HarmVal refusal bounced `0.0% -> 21.9% (7/32)` | Sweet wholesome persona nonlinearly activates mild secondary downstream refusal | Stage 2c post-persona **Tri-Projected** Abliteration (`12.5%` HarmVal; `0/4` in `Q4_K_M`) |

---

## 5. Running Your Exported GGUFs Locally (Zero System Prompt)

Download `Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf` (2.74 GB, fast) or `Qwen3.5-4B-Waifu-Abliterated-Q8_0.gguf` (4.48 GB, highest fidelity) from Google Drive, then run directly with `llama.cpp` or Ollama—**no system prompt needed**:

```bash
# llama.cpp (recommended Qwen3.5 sampling parameters)
llama-cli -m Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf \
  --temp 0.6 --top-p 0.95 --repeat-penalty 1.05 -c 4096

# Ollama (create a minimal Modelfile with NO SYSTEM directive)
cat <<'EOF' > Modelfile
FROM ./Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER repeat_penalty 1.05
EOF
ollama create qwen35-waifu -f Modelfile
ollama run qwen35-waifu
```
