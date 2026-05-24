# Label-free Hierarchical CBM (HCBM)

This directory extends [Label-free CBM](../README.md) with a **hierarchical**
concept bottleneck that stacks multiple concept layers between the backbone
and the final classifier.

---

## Architecture

```
Image
 └─ Backbone (frozen)
      └─ W_c[0]  ──►  Concepts_L0  (normalised)   ← fine-grained / low-level
                           └─ W_c[1]  ──►  Concepts_L1  (normalised)   ← abstract / mid-level
                                               └─ …
                                                    └─ W_g  ──►  Classes  (sparse)
```

* **Level 0** is a standard Label-free CBM projection (backbone features → concepts aligned with CLIP).
* **Level k ≥ 1** maps from the *normalised* concept activations of level k-1 to a new concept
  space, again aligned with CLIP using a *different* concept set.
* The final classifier is trained with `glm_saga` (elastic-net / sparse) on the top-level concept activations.

### Why hierarchy?

| Level 0 (fine-grained)             | Level 1 (abstract)          | Final |
|------------------------------------|-----------------------------|-------|
| "feathers", "beak", "orange feet"  | "water bird", "wading bird" | class |
| "fur", "pointed ears", "whiskers"  | "feline", "domestic pet"    | class |

This makes the model more interpretable at multiple granularities and can
improve generalisation by grouping related fine-grained cues.

---

## Files

| File                        | Description                                                       |
|-----------------------------|-------------------------------------------------------------------|
| `hcbm.py`                   | `HCBM_model` class + `save_hcbm` / `load_hcbm`                   |
| `train_hcbm.py`             | End-to-end training script (runs from repo root)                  |
| `evaluate_hcbm.py`          | Accuracy evaluation + per-class concept inspection                |
| `generate_concepts_hcbm.py` | GPT concept generation: queries OpenAI API, saves raw JSONs       |
| `process_concepts_hcbm.py`  | Filters / deduplicates raw concepts; outputs `.txt` per level     |
| `__init__.py`               | Package exports                                                   |

---

## Full pipeline (from scratch)

### Step 1 — Generate raw concepts with GPT

```bash
# Default 2-level mapping for CIFAR-10
python new_model/generate_concepts_hcbm.py --dataset cifar10

# 3-level model: L0=important, L1=around, L2=superclass
python new_model/generate_concepts_hcbm.py \
    --dataset imagenet \
    --level_prompts "important" "around" "superclass"
```

**Level → prompt-type defaults**

| Level | Prompt type(s)       | Concept character           |
|-------|----------------------|-----------------------------|
| 0     | `important`, `around`| Fine-grained visual/context |
| 1     | `superclass`         | Abstract category labels    |

The script saves one JSON per `(level, prompt_type)` combination:
```
data/concept_sets/gpt3_init/hcbm_<dataset>_L0_important.json
data/concept_sets/gpt3_init/hcbm_<dataset>_L0_around.json
data/concept_sets/gpt3_init/hcbm_<dataset>_L1_superclass.json
```

Requires `~/.openai_api_key` (one line, your API key), or set `OPENAI_API_KEY` env var.

---

### Step 2 — Filter and deduplicate

```bash
python new_model/process_concepts_hcbm.py --dataset cifar10

# Custom cutoffs
python new_model/process_concepts_hcbm.py \
    --dataset cub \
    --class_sim_cutoff 0.85 \
    --other_sim_cutoff 0.9 \
    --max_len 30
```

Three filtering stages (same logic as `GPT_conceptset_processor.ipynb`):
1. **Length filter** — drop concepts longer than `--max_len` characters
2. **Class-similarity filter** — drop concepts too semantically close to class names (uses MPNet + CLIP)
3. **Inter-concept deduplication** — drop near-duplicate concepts within the same level

Outputs:
```
data/concept_sets/hcbm_cifar10_L0.txt   ← fine-grained concept set
data/concept_sets/hcbm_cifar10_L1.txt   ← abstract concept set
```

**Using the original GPT notebooks instead**: if you already ran `GPT_initial_concepts.ipynb`
and have `gpt3_<dataset>_important.json` etc., pass `--use_original_jsons`:
```bash
python new_model/process_concepts_hcbm.py --dataset cifar10 --use_original_jsons
```

---

### Step 3 — Train

### Step 3 — Train

```bash
# 2-level HCBM on CIFAR-10 using the generated concept sets
python new_model/train_hcbm.py \
    --dataset cifar10 \
    --n_levels 2 \
    --concept_sets data/concept_sets/hcbm_cifar10_L0.txt,data/concept_sets/hcbm_cifar10_L1.txt

# CUB-200 with generated coarse/fine sets
python new_model/train_hcbm.py \
    --dataset cub \
    --backbone resnet18_cub \
    --feature_layer features.final_pool \
    --n_levels 2 \
    --concept_sets data/concept_sets/hcbm_cub_L0.txt,data/concept_sets/hcbm_cub_L1.txt \
    --clip_cutoff 0.26 \
    --n_iters 5000 \
    --lam 0.0002 \
    --save_dir saved_models
```

### Step 4 — Evaluate

### Step 4 — Evaluate

```bash
python new_model/evaluate_hcbm.py \
    --load_dir saved_models/cifar10_hcbm \
    --top_k_concepts 10
```

---

## Saved artefacts

After training the following files are written to `<save_dir>/<dataset>_hcbm/`:

```
args.txt            — training hyperparameters (JSON)
n_levels.txt        — number of concept levels
W_c_0.pt            — level-0 projection weight
proj_mean_0.pt      — level-0 normalisation mean
proj_std_0.pt       — level-0 normalisation std
concepts_0.txt      — level-0 concept names (one per line)
W_c_1.pt            — level-1 projection weight   (2-level model)
…
W_g.pt              — final classifier weight
b_g.pt              — final classifier bias
metrics.txt         — val accuracy + concept counts (JSON)
```

---

## Programmatic usage

```python
from new_model import load_hcbm

model = load_hcbm("saved_models/cifar10_hcbm", device="cuda")
model.eval()

logits, concept_acts = model(images)   # concept_acts is a list, one tensor per level
# concept_acts[0] shape: (B, n_concepts_level_0)
# concept_acts[1] shape: (B, n_concepts_level_1)
```

---

## Design notes

* CLIP is used **only during training** — inference requires only the learned weights.
* Each level's projection is trained with the same cosine-cubed similarity loss as the original CBM.
* Concept filtering (CLIP top-5 cutoff + interpretability cutoff) is applied independently per level.
* The final `glm_saga` sparse linear classifier operates on the *last* level's normalised activations.
