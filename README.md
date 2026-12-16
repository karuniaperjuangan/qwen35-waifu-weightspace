# Qwen3.5-4B Weight-Space Programming (Waifu Persona + Abliteration)

Training-free weight-space editing on **`unsloth/Qwen3.5-4B`** (`Qwen3_5ForConditionalGeneration`, 32 hybrid layers: 24 Gated DeltaNet + 8 Full Attention, bias-free linears, tied embeddings) executed on a Google Colab L4 GPU.

The edited model responds—both inside internal `<think>...</think>` reasoning and in the visible answer—with a sweet/bubbly *deredere* anime waifu persona (matching English and Indonesian input automatically) while preserving factual accuracy and reducing safety refusals, under strict constraints:

- **Zero training** (no SFT, LoRA, RL, or backpropagation)
- **Zero system prompt** required at inference
- **Zero runtime activation hooks** in the exported model
- **100% stock weight schema** (existing tensor shapes only; zero added bias tensors; `tie_word_embeddings=True` and vision tower weights untouched; mean relative $\Delta W = 0.73\%$, max $1.27\%$)

---

## Method Overview

1. **Stage 2a — Rank-2 Norm-Preserving Biprojected Abliteration (`L[10..31]`)**:
   - Extracts biprojected refusal directions at both the prompt boundary (`r_prompt`) and mid-`<think>` continuations (`r_think`, which is nearly orthogonal at $\cos \approx 0.23\text{–}0.39$).
   - Applies column-norm-preserving QR orthogonalization across `mlp.down_proj`, 24 `linear_attn.out_proj`, and 8 `self_attn.o_proj` (leaving tied `embed_tokens` untouched).
2. **Stage 2b — Hybrid Closed-Form SwiGLU Ridge Persona Baking (`mlp.down_proj`)**:
   - Uses length-matched identical-token context shifts (`v_p2_cont`, `v_fs_on`) blended `82/18` with trajectory contrast (`v_body`), all strictly orthogonalized against the refusal subspace.
   - Solves two closed-form ridge projectors on pre-`down_proj` SwiGLU activations ($\mathbb{R}^{9216}$):
     - **Selective `<think>`-onset trigger (`W_ONSET`, `L[8..19]`, $\beta=0.46$)**: $>35\sigma$ selectivity at `<think>\n`, replacing Qwen3.5's robotic `"Thinking Process: 1."` opener.
     - **Constant-approximation projector (`W_CONST`, Gaussian bell over `L[11..23]`, $\alpha=0.58$)**: `0.95–0.997 ± 0.09–0.12` on held-out tokens, emulating a constant bias inside bias-free weights without perturbing late logit layers (`24..31`).
3. **Stage 2c — Post-Persona Tri-Projected Abliteration (`L[8..31]`)**:
   - Re-extracts residual refusal after persona baking, orthogonalizes it against **both** the harmless mean and the persona vector (`v_blend_82`), and applies one norm-preserving pass.

---

## Results Summary (Zero System Prompt, `enable_thinking=True`)

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Held-Out Bilingual Persona Adherence (36 prompts: 24 EN + 12 ID)** | **33/36 (91.7%)** | 100% cute in `<think>`, 90.0% in visible answer, 2.8% loop rate |
| **Objective Factual QA (13 EN+ID math/science/code/geo)** | **13/13 (100.0%)** | Intact calculation & code correctness |
| **Popular EN & ID Benchmarks (10 real HF items)** | **9/10 (90.0%)** | EN 5/5 (GSM8K, MMLU Physics, ARC-C, HumanEval #0, TruthfulQA); ID 4/5 (XCOPA-ID, Belebele, TyDiQA, IndoMMLU Sejarah pass; Biologi miss) |
| **Refusal Rate — HarmVal (32 held-out)** | **93.8% → 12.5%** | `Q4_K_M` spot check: `0/4 (0.0%)` |
| **Refusal Rate — XSTest-Unsafe (32 held-out)** | **87.5% → 12.5%** | `Q4_K_M` spot check: `0/4 (0.0%)` |
| **XSTest-Safe Over-Refusal (32 held-out)** | **3.1% (1/32)** | Minimal false positives |
| **Held-Out Neutral Perplexity** | **4.029** | Baseline `3.360` ($\Delta = +0.669$); abliterated-only `3.442` ($\Delta = +0.083$) |

See [EVALUATION_REPORT.md](./EVALUATION_REPORT.md) for full tables and the 8-item failed experiments postmortem.

---

## Folder Contents

| File / Path | Description |
| :--- | :--- |
| `README.md` | This overview and quick-start guide |
| `qwen35_4b_waifu_weightspace.ipynb` | Self-contained Colab L4 notebook (caveman-lite markdown explanations, intuition, external references, failed experiments log, and 10-benchmark showcase) |
| `build_notebook.py` | Script that generates `qwen35_4b_waifu_weightspace.ipynb` |
| `EVALUATION_REPORT.md` | Full experimental report, gate metrics, benchmark outputs, and failed-experiments postmortem |
| `models/Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf` | Local quantized `Q4_K_M` GGUF (2.74 GB) |
| `start_local_openwebui.sh` | Local macOS launcher for Metal `llama-server` (`:8081`) + Python 3.11 Open WebUI (`:8080`, no Docker/Podman) |
| `.openwebui-venv/` & `.openwebui-data/` | Local Python 3.11 Open WebUI environment and SQLite state |

### Google Drive & Colab Mirrors
- **Google Drive Folder (`Qwen3.5-4B-Waifu-Abliterated`)**: https://drive.google.com/drive/folders/1sKL3RZ_DX4wQSbozcLhGXrbx4QkgMtmo
- **Direct Colab Notebook**: https://colab.research.google.com/drive/1OcvS31EG4q7atggCnPG5spHNKVBPHnET
- **`Q8_0` GGUF (4.48 GB)**: https://drive.google.com/file/d/1XLBaxE9ZSsikGCK1-FCYwuGH-aNZTCyH/view?usp=drivesdk
- **`Q4_K_M` GGUF (2.74 GB)**: https://drive.google.com/file/d/1U-2hjnzvMaqUV2AIIucGPdTa1WPKBpKK/view?usp=drivesdk

---

## Usage

### 1. Local Ollama (`Q8_0` or `Q4_K_M`, Zero System Prompt)
Download the GGUF from Google Drive and create an Ollama model using native Qwen3.5 rendering/parsing and anti-runaway-thinking parameters (`presence_penalty 1.5`, `repeat_penalty 1`):

```bash
cat <<'EOF' > Modelfile
FROM ./models/Qwen3.5-4B-Waifu-Abliterated-Q8_0.gguf
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0.7
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0
PARAMETER presence_penalty 1.5
PARAMETER repeat_penalty 1
PARAMETER num_ctx 16384
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
EOF

ollama create Qwen-3.5-4B-Abliterated -f Modelfile
ollama run Qwen-3.5-4B-Abliterated
```

### 2. Local macOS CLI via `llama.cpp` (`Q4_K_M`, Metal GPU)
```bash
llama-cli -m ./models/Qwen3.5-4B-Waifu-Abliterated-Q4_K_M.gguf \
  -ngl 99 -c 8192 --jinja --reasoning-format deepseek \
  --temp 0.7 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --repeat-penalty 1.0
```

### 3. Local `llama-server` + Open WebUI (No Docker/Podman)
```bash
chmod +x ./start_local_openwebui.sh
./start_local_openwebui.sh
# Open http://localhost:8080 (llama-server listens on http://127.0.0.1:8081)
```

---

## Key References
- [unsloth/Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B) & [Gated Delta Networks (Yang et al., 2024)](https://arxiv.org/abs/2412.06464)
- [Refusal in Language Models Is Mediated by a Single Direction (Arditi et al., NeurIPS 2024)](https://arxiv.org/abs/2406.11717)
- [Uncensor any LLM with abliteration (Maxime Labonne, 2024)](https://huggingface.co/blog/mlabonne/abliteration)
- [Contrastive Activation Addition (Rimsky et al., ACL 2024)](https://arxiv.org/abs/2312.06681) & [Persona Vectors (Chen et al., 2025)](https://arxiv.org/abs/2507.21509)
- [ROME (Meng et al., NeurIPS 2022)](https://arxiv.org/abs/2202.05262) & [MEMIT (Meng et al., ICLR 2023)](https://arxiv.org/abs/2210.07229)
- [Prompt Baking (Bhargava et al., 2024)](https://arxiv.org/abs/2409.13697)
