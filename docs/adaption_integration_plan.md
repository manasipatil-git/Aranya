# ARANYA — Adaption AI Authenticated Integration Plan

**Project:** ARANYA — OOTY HACKS 2026 (Mission 02: *Beyond the Canopy*)  
**Baseline:** `main @ a0f2485` (`48` real observations: `20` audio `is_perch=False`, `28` image w/ BioCLIP 2 `[20, 768]`, `288` falsification test rows, `0` validation issues, `0` cross-modal links)  
**Live Preflight Report:** [`outputs/adaption/preflight_report.json`](../outputs/adaption/preflight_report.json) (**`0` credits spent**)

> **⚠️ Critical Credit Discrepancy Caught by `estimate=True`:**  
> This API key's live account currently reports **`available_credits = 1,000.0`** — **NOT `3,750`**.  
> Before launching training, check the Adaption web dashboard to confirm whether the remaining `2,750` credits are in another organization, require voucher redemption, or are on a separate key. Both budgets (`1,000` live vs `3,750` if unlocked) are planned below.

---

## 1. Live Authenticated Preflight Results (`0` Credits Spent)

| Check | Live Result |
|---|---|
| SDK & version | **`adaption 0.21.0`** |
| Authentication | **`True`** (key loaded silently from gitignored `.env`, never printed) |
| Existing datasets | **`0`** |
| Existing AutoScientist runs | **`0`** |
| Live `available_credits` (from `estimate=True`) | **`1,000.0`** *(discrepancy vs reported `3,750`!)* |
| Dedicated credits/balance SDK endpoint | **None** in SDK `0.21.0` |
| `invent_domains()` | **`42` domains** (auto-selected `animal_nature.wildlife`, `animal_nature.birds_avian`, `animal_nature.animal_conservation`, `science.biology`, `science.environmental_science`, `science.scientific_method`) |
| Adaptive Data methods verified | `invent`, `adapt` (improve), `augment`, `expand`, `translate`, `localize`, `extend_trajectories`, `get_evaluation`, `get_preprocessing_credits` |
| `estimate=True` live support | Confirmed on `invent`, `adapt`, `augment`, `expand`, `extend_trajectories`, `translate`, `localize` (**NOT** on `autoscientist.create()`) |
| Live `errors` | **`[]` (zero errors)** |

---

## 2. Live `estimate=True` Cost Results

| Operation | Rows | `estimated_credits` | `available_credits` | Est. Duration |
|---|---:|---:|---:|---|
| `datasets.invent` (`instruction_dataset`) | **`1,000`** | **`100.0`** (`0.10`/row) | `1,000.0` | *Not returned by API* |
| `datasets.invent` (`instruction_dataset`) | **`1,200`** | **`120.0`** (`0.10`/row) | `1,000.0` | *Not returned by API* |
| `datasets.adapt` (improve real seed) | `48` | *Requires uploading seed JSONL first (0-credit upload)* | — | — |
| `datasets.augment` / `expand` / `extend_trajectories` | — | *Requires existing dataset ID first* | — | — |
| `autoscientist.create` (`SFT` LoRA) | `≥1,000` | *No `estimate=True` param in SDK — check Adaption UI before launching!* | — | — |

---

## 3. Live AutoScientist Model Catalog (`17` Models Returned)

**Best compact candidates for ARANYA (`min_rows = 1,000` documented for small models; verify exact live threshold after uploading dataset):**

| Model ID | Size | Methods | Training Types | Reasoning | Recommendation |
|---|---:|---|---|---|---|
| **`Qwen/Qwen3.5-2B`** | `2B` | `sft`, `dpo` | `lora`, `full` | **`True`** | **Top pick under `1,000` credits** (compact + reasoning!) |
| **`Qwen/Qwen3.5-4B`** | `4B` | `sft`, `dpo` | `lora`, `full` | **`True`** | **Top pick if `3,750` credits available** |
| `Qwen/Qwen3-4B-Base` | `4B` | `sft`, `dpo` | `lora`, `full` | `True` | Base (prefer Instruct `Qwen3.5`) |
| `google/gemma-3-4b-pt` | `4B` | `sft` | `lora`, `full` | `False` | Pretrained only (no reasoning flag) |
| `Qwen/Qwen3.5-9B` | `9B` | `sft`, `dpo` | `lora` | `False` | Larger; higher cost |
| `openai/gpt-oss-20b` / `120b` | `20B`/`120B` | `sft`, `dpo` | `lora` | `True` | Skip (budget/row constraints) |
| `Qwen/Qwen3.6-27B`, `gemma-4-31B-it`, `gemma-4-31B-it-VLM`, `35B-A3B`, `122B-A10B`, `Llama-3.3-70B`, `Llama-4-Scout`, `Mixtral-8x7B`, `Nemotron-30B/120B` | `27B–122B` | `sft`, `dpo` | varies | varies | Skip for 2–3 day hackathon sprint |

**Hosted Inference Models (`9` returned by `client.models.list()`):**  
`gemma-4-26b-a4b-it`, `gemma-4-31b-it`, `glm-5.3-flash`, `glm-5.2`, `qwen3.5-397b`, `qwen4-35b-a3b`, `nemotron-SEA-LION-v4.8-120b-a12b`, `qwen-SEA-LION-v5-397b-a17b-plus`, `deepseek-v4.1-flash-1017`.

*(Note: `client.training_models.list()` emits a `DeprecationWarning` — use `client.autoscientist.list_models()` instead.)*

---

## 4. Revised Safe Execution Budget

### Scenario A — Current Live Balance (`1,000.0` credits)
| Step | Action | Est. Credits | Status |
|---|---|---:|---|
| 1 | Build & upload real `48`-row ARANYA seed JSONL + Scientific Challenge Arena holdout (local only) | **`0`** | Ready next |
| 2 | `datasets.invent` (`1,000–1,200` synthetic falsification-reasoning examples, clearly tagged synthetic) | **`100–120`** *(live verified!)* | Approved when ready |
| 3 | `datasets.adapt` (improve real `48`-row seed) + `get_evaluation` | *TBD via `estimate=True` after upload* (cap **`100`**) | Check estimate first |
| 4 | One compact **AutoScientist SFT LoRA** run (`Qwen/Qwen3.5-2B`) | *Check exact price in Adaption UI first* (cap **`550`**) | Hold until UI price confirmed |
| 5 | Baseline vs. adapted evaluation on **Scientific Challenge Arena** (Responses API) | Cap **`100`** | Hold until Step 4 done |
| Reserve | Unspent buffer | **`≥ 130–150`** | Safety margin |

### Scenario B — If Remaining `2,750` Credits Are Unlocked (`3,750` total)
- Same Steps 1–3 (`~220` credits), upgrade Step 4 to **`Qwen/Qwen3.5-4B`** SFT LoRA (reasoning enabled), add optional **Tamil / Hindi Nilgiris localization** of the `48` real verdict summaries, and preserve **`≥ 600` credits** for live judge demos!

---

## 5. Immediate Recommended Next Step (Still `0` Credits!)
1. **Confirm in the Adaption web dashboard** why this API key sees **`1,000.0`** credits instead of `3,750` (and note the UI's estimated cost for a `Qwen/Qwen3.5-2B` / `4B` AutoScientist SFT run).
2. Reply **`build seed`** and I will (at **`0` credits**):
   - Create `data/adaption/aranya_real_seed.jsonl` (`48` real observations, never fabricating links/scores).
   - Create `data/adaption/aranya_challenge_arena.jsonl` (**Scientific Challenge Arena** holdout benchmark with real contradictions + adversarial traps).
   - Upload the real seed (free) and run **`estimate=True`** for `adapt`, `augment`, `expand`, and `extend_trajectories` so you have **100% real credit quotes before spending a single credit**.
3. *(Minor housekeeping)* Your `.env` contains the raw key without the `ADAPTION_API_KEY=` prefix — I loaded it safely in memory without printing it, and `.env` is gitignored. Adding `ADAPTION_API_KEY=` at the start of line 1 ensures standard SDK auto-loading in other scripts too.
