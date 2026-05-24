"""
generate_concepts_hcbm.py — Tree-based hierarchical concept generation for HCBM.

Generates a TAXONOMIC TREE of visual concepts per class in one LLM call:

  L0 (coarse): 3-5 broad visual properties shared by ALL members of the class category.
  L1 (medium): 3-5 intermediate features that narrow the sub-type.
               Each L1 concept names its specific parent from L0.
  L2 (fine):   4-7 specific, discriminative features unique to this class.
               Each L2 concept names its specific parent from L1.

This enables per-concept hierarchical gating in HCBM:
  gated_score(L1_j) = CLIP(L1_j) x sigmoid(raw_score(parent_L0(j)))
  gated_score(L2_i) = CLIP(L2_i) x sigmoid(gated_score(parent_L1(i)))

Example (Ferrari):
  L0: ["has four wheels", "rigid metal body"]
  L1: [{"text": "aerodynamic body shape", "parent": "rigid metal body"},
       {"text": "low chassis stance",      "parent": "has four wheels"}]
  L2: [{"text": "bright scuderia red",         "parent": "aerodynamic body shape"},
       {"text": "prancing horse hood badge",    "parent": "aerodynamic body shape"}]

Output
------
  data/concept_sets/gpt3_init/hcbm_<dataset>_tree.json
  Format: {class_name: {"L0": [...], "L1": [{text, parent}, ...], "L2": [...]}}

Usage
-----
  python new_model/generate_concepts_hcbm.py --dataset cub
  python new_model/generate_concepts_hcbm.py --dataset cifar100 --model google/gemini-flash-1.5
  python new_model/generate_concepts_hcbm.py --dataset cub --skip_existing

Next step
---------
  python new_model/process_concepts_hcbm.py --dataset <dataset>
"""

import os
import sys
import json
import re
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

TREE_PROMPT_SYSTEM = (
    "You are a visual taxonomy expert. "
    "Your task is to produce a 3-level hierarchical taxonomy of VISUAL concepts "
    "for a given class, strictly in JSON format with no extra text. "
    "You are an expert computer vision taxonomist specializing in fine-grained visual categorization. Your task is to decompose a given object class into a 3-level hierarchical tree of EXCLUSIVELY VISUAL, MACROSCOPIC, and DISCRIMINATIVE concepts.\n\n"
    "CRITICAL RULES TO PREVENT HYPER-SPECIFICITY:\n"
    "1. MINIMUM VISUAL RESOLUTION: Every concept must be large enough to be clearly visible even if the object occupies only 30% of the image frame, is blurry, or is viewed from a medium distance (10-20 meters away).\n"
    "2. BAN MICRO-DETAILS & ASSEMBLY PARTS: Absolutely forbidden to mention tiny mechanical or biological components, internal structures, specific materials (e.g., 'brushed aluminum', 'chrome', 'carbon fiber'), or fasteners (e.g., 'lug nuts', 'screws', 'stitching').\n"
    "3. NO ABSTRACT OR FUNCTIONAL CONCEPTS: Do not include behavior, habitat, taxonomy, or utility. Every concept must describe a concrete visual property visible in a static image.\n"
    "4. FOCUS ON MACRO-GEOMETRY, COLOR PATTERNS, AND SURFACE VOLUMES: Force Level 1 and Level 2 to describe prominent visual traits, such as distinct silhouettes, major color segmentations, open/closed spatial volumes, or dominant texturing.\n\n"
    "Output strictly in valid JSON format. No conversational text, no markdown outside the JSON block."
)

TREE_PROMPT_USER = (
    "Generate a balanced 3-level visual taxonomy tree for the target class: \"{class_name}\". "
    "To make Level 2 discriminative but robust, contrast \"{class_name}\" against its closest visual look-alikes, focusing only on macro-visual differences.\n\n"
    "LEVEL DEFINITIONS & SCHEMA:\n"
    "- L0 (Macro-Components): 3-5 major physical zones or global volumes present in the category (e.g., 'front cabin volume', 'lower wheel zone', 'rear cargo section').\n"
    "- L1 (Geometric & Structural Shapes): 3-5 intermediate features describing the overall silhouette, macro-proportions, or basic structural layout of an L0 component (Each must name exactly ONE L0 parent).\n"
    "- L2 (Robust Visual Signatures): 4-7 visible properties detailing major color patches, dominant patterns, high-contrast parts, or large sub-shapes that identify \"{class_name}\" (Each must name exactly ONE L1 parent).\n\n"
    "Format your output EXACTLY as this JSON template:\n"
    "{{\n"
    "  \"L0\": [\"broad_zone_a\", \"broad_zone_b\"],\n"
    "  \"L1\": [\n"
    "    {{\"text\": \"macro shape or silhouette of zone a\", \"parent\": \"broad_zone_a\"}}\n"
    "  ],\n"
    "  \"L2\": [\n"
    "    {{\"text\": \"prominent color pattern or large part on that shape\", \"parent\": \"macro shape or silhouette of zone a\"}}\n"
    "  ]\n"
    "}}\n"
)

# Few-shot example shown before every real request
FEW_SHOT_EXAMPLE = {
  "class_name": "semi-truck",
  "output": {
    "L0": [
      "front cab volume",
      "lower wheel and chassis zone",
      "rear cargo coupling area"
    ],
    "L1": [
      {"text": "tall boxy vertical silhouette", "parent": "front cab volume"},
      {"text": "multiple repetitive wheel units", "parent": "lower wheel and chassis zone"},
      {"text": "exposed horizontal lower frame", "parent": "rear cargo coupling area"}
    ],
    "L2": [
      {"text": "large continuous rectangular windshield glass", "parent": "tall boxy vertical silhouette"},
      {"text": "prominent central dark rectangular grille block", "parent": "tall boxy vertical silhouette"},
      {"text": "thick dark circular tire shapes clustered in the back", "parent": "multiple repetitive wheel units"},
      {"text": "open empty metallic platform space behind the cab", "parent": "exposed horizontal lower frame"}
    ]
  }
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate hierarchical visual concept trees for HCBM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--n_levels", type=int, default=3,
                        help="Number of tree levels (default: 3)")
    parser.add_argument("--model", type=str, default="openai/gpt-4o-mini",
                        help="OpenRouter model; use one that reliably outputs JSON")
    parser.add_argument("--max_tokens", type=int, default=700)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--n_retries", type=int, default=3,
                        help="Retries with error feedback on validation failure")
    parser.add_argument("--save_dir", type=str, default="data/concept_sets/gpt3_init")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip classes already present in the output JSON")
    parser.add_argument("--api_key_file", type=str,
                        default=os.path.join(os.path.expanduser("~"), ".gemini_api_key"))
    parser.add_argument("--base_url", type=str, default="https://generativelanguage.googleapis.com/v1beta/openai/")
    parser.add_argument("--site_url", type=str, default="")
    parser.add_argument("--app_name", type=str, default="HCBM")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_api_key(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"OpenRouter API key not found at {path}. "
            "Set OPENROUTER_API_KEY env var or create the key file."
        )
    with open(path) as f:
        return f.read().strip()


def _extract_json(text):
    """Extract the first JSON object from text (handles markdown fences)."""
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _validate_tree(tree, n_levels):
    """Returns (ok: bool, error_msg: str)."""
    for k in range(n_levels):
        key = f"L{k}"
        if key not in tree:
            return False, f"Missing key '{key}'"
        if k == 0:
            if not isinstance(tree[key], list) or not all(isinstance(c, str) for c in tree[key]):
                return False, "L0 must be a list of strings"
            if len(tree[key]) == 0:
                return False, "L0 is empty"
        else:
            parent_texts = (
                set(tree["L0"]) if k == 1
                else {item["text"] for item in tree[f"L{k-1}"]}
            )
            for item in tree[key]:
                if not isinstance(item, dict):
                    return False, f"L{k} items must be dicts, got {type(item)}"
                if "text" not in item or "parent" not in item:
                    return False, f"L{k} item missing 'text' or 'parent': {item}"
                if item["parent"] not in parent_texts:
                    return False, (
                        f"L{k} concept '{item['text']}' has unknown parent "
                        f"'{item['parent']}' (not in L{k-1})"
                    )
    return True, ""


def _query_tree(client, class_name, model, temperature, max_tokens, n_levels, n_retries):
    """Query the LLM for a validated concept tree for class_name."""
    few_shot_user = TREE_PROMPT_USER.format(class_name=FEW_SHOT_EXAMPLE["class_name"])
    few_shot_assistant = json.dumps(FEW_SHOT_EXAMPLE["output"], indent=2)
    real_user = TREE_PROMPT_USER.format(class_name=class_name)

    messages = [
        {"role": "system",    "content": TREE_PROMPT_SYSTEM},
        {"role": "user",      "content": few_shot_user},
        {"role": "assistant", "content": few_shot_assistant},
        {"role": "user",      "content": real_user},
    ]

    last_err = "no response yet"
    for attempt in range(n_retries):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature + attempt * 0.1,
            max_tokens=max_tokens,
            top_p=1,
        )
        raw = response.choices[0].message.content or ""
        tree = _extract_json(raw)
        if tree is None:
            last_err = f"could not parse JSON\n{raw[:300]}"
            continue
        ok, err = _validate_tree(tree, n_levels)
        if not ok:
            last_err = f"validation failed: {err}"
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": (
                f"Your output has an error: {err}. "
                "Please correct it and output ONLY valid JSON matching the schema."
            )})
            continue
        return tree

    raise RuntimeError(
        f"Failed to get valid tree for '{class_name}' after {n_retries} retries. "
        f"Last error: {last_err}"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()

    cls_file = data_utils.LABEL_FILES[args.dataset]
    with open(cls_file) as f:
        classes = [c for c in f.read().split("\n") if c.strip()]

    print(f"Dataset  : {args.dataset}  ({len(classes)} classes)")
    print(f"Levels   : {args.n_levels}")
    print(f"Model    : {args.model}")

    try:
        import openai
    except ImportError:
        raise ImportError("pip install openai")

    api_key = os.environ.get("OPENROUTER_API_KEY") or _load_api_key(args.api_key_file)
    extra_headers = {}
    if args.site_url:
        extra_headers["HTTP-Referer"] = args.site_url
    if args.app_name:
        extra_headers["X-Title"] = args.app_name

    client = openai.OpenAI(
        api_key=api_key,
        base_url=args.base_url,
        default_headers=extra_headers or None,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    out_path = os.path.join(args.save_dir, f"hcbm_{args.dataset}_tree.json")

    all_trees = {}
    if args.skip_existing and os.path.exists(out_path):
        with open(out_path) as f:
            all_trees = json.load(f)
        print(f"  Loaded {len(all_trees)} existing trees from {out_path}")

    errors = []
    for i, class_name in enumerate(classes):
        if class_name in all_trees:
            print(f"  [{i+1}/{len(classes)}] {class_name}  [skip]")
            continue

        print(f"  [{i+1}/{len(classes)}] {class_name} ...", flush=True)
        try:
            tree = _query_tree(
                client, class_name,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                n_levels=args.n_levels,
                n_retries=args.n_retries,
            )
            all_trees[class_name] = tree
            counts = [len(tree["L0"])] + [
                len(tree[f"L{k}"]) for k in range(1, args.n_levels)
            ]
            print(f"    -> " + ", ".join(f"L{k}:{counts[k]}" for k in range(args.n_levels)))
        except RuntimeError as e:
            print(f"    ERROR: {e}")
            errors.append(class_name)

        # Crash-safe: save after every class
        with open(out_path, "w") as f:
            json.dump(all_trees, f, indent=2)

    print(f"\n=== Done ===")
    print(f"  Generated : {len(all_trees)} classes   Errors: {len(errors)}")
    if errors:
        print(f"  Failed    : {errors}")
    print(f"  Tree file : {out_path}")
    print(f"\nNext step:")
    print(f"  python new_model/process_concepts_hcbm.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
