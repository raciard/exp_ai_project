"""
generate_concepts_taxo_cub.py — Generate CUB-specific taxonomic concept trees.

This is a CUB-only concept generator for the taxonomic HCBM variant.
It keeps the SAME JSON schema used by process_concepts_hcbm.py so the
existing processing pipeline can still be used.

Target hierarchy
----------------
L0: family/superset-level visual concepts
    Broad visual properties shared by the bird family or superset
    (for example, gull-like body, webbed feet, long narrow wings).

L1: species-level discriminative concepts
    Visual traits that distinguish the target species from sibling species
    in the same family. Each concept must point to exactly one L0 parent.

L2+: optional finer species-specific concepts
    Additional visual refinements attached to the previous level.

Output format
-------------
{
  "Species Name": {
    "L0": ["...", "..."],
    "L1": [{"text": "...", "parent": "..."}],
    "L2": [{"text": "...", "parent": "..."}]
  }
}

Usage
-----
python src/generate_concepts_taxo_cub.py --n_levels 2
python src/generate_concepts_taxo_cub.py --n_levels 3 --skip_existing

Next step
---------
python src/process_concepts_hcbm.py --dataset cub --gpt_dir data/concept_sets/gpt3_init_taxo
"""

import os
import sys
import json
import re
import argparse
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

TREE_PROMPT_SYSTEM = (
    "You are a fine-grained bird vision expert. "
    "Your task is to produce a hierarchical taxonomy of VISUAL bird concepts "
    "for CUB-200 species, strictly in JSON format with no extra text. "
    "The hierarchy must follow taxonomic granularity: coarse family/superset "
    "visual properties first, then species-specific distinguishing traits.\n\n"
    "RULES:\n"
    "1. ONLY VISUAL CONCEPTS: every concept must be visible in a still image.\n"
    "2. NO NON-VISUAL KNOWLEDGE: do not mention behavior, habitat, diet, migration, song, range, or taxonomy labels themselves.\n"
    "3. L0 MUST BE FAMILY/SUPERSET SHARED: L0 concepts must be plausible for multiple sibling species in the same family/superset.\n"
    "4. L1 MUST DISTINGUISH THE TARGET SPECIES: compare against sibling species from the same family and describe visible traits that separate the target species.\n"
    "5. MACROSCOPIC ONLY: concepts must remain visible at medium distance; avoid tiny anatomy details.\n"
    "6. SHORT PHRASES: each concept should be a compact noun phrase or adjective phrase, not a full sentence.\n"
    "7. PARENT CONSISTENCY: every L1+ concept must name exactly one parent from the immediately previous level.\n"
    "8. DIVERSITY: avoid near-duplicate wording inside the same level.\n\n"
    "Return valid JSON only."
)

TREE_PROMPT_USER = (
    "Target species: \"{class_name}\"\n"
    "Bird family/superset: \"{family_name}\"\n"
    "Sibling species in the same family/superset: {sibling_species}\n\n"
    "Generate a {n_levels}-level hierarchical visual concept tree for the target species.\n\n"
    "Level semantics:\n"
    "- L0: 3-6 broad visual concepts SHARED across the family/superset \"{family_name}\".\n"
    "- L1: 4-7 visible traits that distinguish \"{class_name}\" from its sibling species. Every L1 item must reference exactly one L0 parent.\n"
    "- L2 and deeper, if requested: 3-6 more specific visual refinements of the previous level, still robust and visible, each with exactly one parent from the previous level.\n\n"
    "Do not use the class name itself, species labels, or family names as concepts.\n"
    "Do not mention behaviors or habitats.\n"
    "Prefer concepts about silhouette, beak shape, leg length, wing shape, tail shape, dominant color regions, bold markings, and large texture patterns.\n\n"
    "Output EXACTLY valid JSON with this schema:\n"
    "{{\n"
    "  \"L0\": [\"shared family trait\", \"shared family trait\"],\n"
    "  \"L1\": [\n"
    "    {{\"text\": \"species-distinguishing visible trait\", \"parent\": \"shared family trait\"}}\n"
    "  ]{extra_levels}\n"
    "}}"
)

FEW_SHOT_EXAMPLE = {
    "class_name": "Ring billed Gull",
    "family_name": "Gull",
    "sibling_species": [
        "California Gull",
        "Glaucous winged Gull",
        "Heermann Gull",
        "Herring Gull",
        "Ivory Gull",
        "Slaty backed Gull",
        "Western Gull"
    ],
    "output": {
        "L0": [
            "streamlined seabird body",
            "long narrow pointed wings",
            "webbed feet",
            "medium-length straight bill",
            "pale underbody"
        ],
        "L1": [
            {"text": "bright yellow bill with dark ring near the tip", "parent": "medium-length straight bill"},
            {"text": "light gray upperwings with clean white head", "parent": "streamlined seabird body"},
            {"text": "yellow legs standing out against pale body", "parent": "webbed feet"},
            {"text": "crisp black wingtips contrasting with pale wing panels", "parent": "long narrow pointed wings"},
            {"text": "mostly white head and underparts without strong dark hood", "parent": "pale underbody"}
        ]
    }
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate CUB taxonomic concept trees",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--n_levels", type=int, default=2,
                        help="Number of concept levels to generate")
    parser.add_argument("--model", type=str, default="gemini-3.1-flash-lite")
    parser.add_argument("--max_tokens", type=int, default=700)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--n_retries", type=int, default=3)
    parser.add_argument("--rate_limit_retries", type=int, default=6,
                        help="Extra retries for Google rate limits before failing")
    parser.add_argument("--rate_limit_delay", type=float, default=5.0,
                        help="Initial wait in seconds before retrying after rate limiting")
    parser.add_argument("--save_dir", type=str, default="data/concept_sets/gpt3_init_taxo")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--taxonomy_json", type=str,
                        default="data/cub_species_to_family.json",
                        help="species -> family mapping generated by data/cub_taxonomy.py")
    parser.add_argument("--api_key_file", type=str,
                        default=os.path.join(os.path.expanduser("~"), ".gemini_api_key"))
    parser.add_argument("--base_url", type=str,
                        default="https://generativelanguage.googleapis.com/v1beta/openai/")
    parser.add_argument("--site_url", type=str, default="")
    parser.add_argument("--app_name", type=str, default="HCBM_Taxo_CUB")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_api_key(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"API key not found at {path}. Set OPENROUTER_API_KEY or create the key file."
        )
    with open(path) as f:
        return f.read().strip()


def _extract_json(text):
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


def _extra_levels_template(n_levels):
    parts = []
    for k in range(2, n_levels):
        parts.append(
            ",\n"
            f"  \"L{k}\": [\n"
            "    {\"text\": \"finer visible trait\", \"parent\": \"concept from previous level\"}\n"
            "  ]"
        )
    return "".join(parts)


def _validate_tree(tree, n_levels):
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
            parent_texts = set(tree["L0"]) if k == 1 else {item["text"] for item in tree[f"L{k-1}"]}
            if not isinstance(tree[key], list) or len(tree[key]) == 0:
                return False, f"L{k} must be a non-empty list"
            for item in tree[key]:
                if not isinstance(item, dict):
                    return False, f"L{k} items must be dicts"
                if "text" not in item or "parent" not in item:
                    return False, f"L{k} item missing 'text' or 'parent': {item}"
                if item["parent"] not in parent_texts:
                    return False, (
                        f"L{k} concept '{item['text']}' has unknown parent "
                        f"'{item['parent']}'"
                    )
        if len(tree[key]) != len(set(tree[key])) if k == 0 else False:
            return False, "L0 contains duplicate concepts"
    return True, ""


def _load_taxonomy(taxonomy_json, classes):
    with open(taxonomy_json) as f:
        species_to_family = json.load(f)

    family_to_species = defaultdict(list)
    for class_name in classes:
        if class_name not in species_to_family:
            raise KeyError(
                f"Class '{class_name}' missing from taxonomy file {taxonomy_json}. "
                "Run python data/cub_taxonomy.py first."
            )
        family_name = species_to_family[class_name]["family"]
        family_to_species[family_name].append(class_name)

    return species_to_family, dict(family_to_species)


def _is_google_rate_limit_error(exc):
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True

    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True

    message = str(exc).lower()
    needles = [
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "too many requests",
        "quota",
        "429",
    ]
    return any(needle in message for needle in needles)


def _query_tree(client, class_name, family_name, sibling_species,
                model, temperature, max_tokens, n_levels, n_retries,
                rate_limit_retries, rate_limit_delay):
    few_shot_user = TREE_PROMPT_USER.format(
        class_name=FEW_SHOT_EXAMPLE["class_name"],
        family_name=FEW_SHOT_EXAMPLE["family_name"],
        sibling_species=", ".join(FEW_SHOT_EXAMPLE["sibling_species"]),
        n_levels=2,
        extra_levels="",
    )
    few_shot_assistant = json.dumps(FEW_SHOT_EXAMPLE["output"], indent=2)
    real_user = TREE_PROMPT_USER.format(
        class_name=class_name,
        family_name=family_name,
        sibling_species=", ".join(sibling_species) if sibling_species else "none",
        n_levels=n_levels,
        extra_levels=_extra_levels_template(n_levels),
    )

    messages = [
        {"role": "system", "content": TREE_PROMPT_SYSTEM},
        {"role": "user", "content": few_shot_user},
        {"role": "assistant", "content": few_shot_assistant},
        {"role": "user", "content": real_user},
    ]

    last_err = "no response yet"
    for attempt in range(n_retries):
        rate_limit_attempt = 0
        while True:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature + attempt * 0.1,
                    max_tokens=max_tokens,
                    top_p=1,
                )
                break
            except Exception as exc:
                if not _is_google_rate_limit_error(exc):
                    raise
                if rate_limit_attempt >= rate_limit_retries:
                    last_err = (
                        "google rate limit persisted after "
                        f"{rate_limit_retries + 1} attempts: {exc}"
                    )
                    response = None
                    break

                wait_s = rate_limit_delay * (2 ** rate_limit_attempt)
                print(
                    f"    rate limited by Google; retrying in {wait_s:.1f}s "
                    f"({rate_limit_attempt + 1}/{rate_limit_retries})",
                    flush=True,
                )
                time.sleep(wait_s)
                rate_limit_attempt += 1

        if response is None:
            continue

        raw = response.choices[0].message.content or ""
        tree = _extract_json(raw)
        if tree is None:
            last_err = f"could not parse JSON\n{raw[:300]}"
            continue
        ok, err = _validate_tree(tree, n_levels)
        if not ok:
            last_err = f"validation failed: {err}"
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"Your output has an error: {err}. "
                    "Please correct it and return ONLY valid JSON matching the schema."
                ),
            })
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
    if args.dataset != "cub":
        raise ValueError("This generator is CUB-specific. Use --dataset cub.")

    with open(data_utils.LABEL_FILES["cub"]) as f:
        classes = [c for c in f.read().splitlines() if c.strip()]

    species_to_family, family_to_species = _load_taxonomy(args.taxonomy_json, classes)

    print(f"Dataset  : cub ({len(classes)} classes)")
    print(f"Levels   : {args.n_levels}")
    print(f"Model    : {args.model}")
    print(f"Save dir : {args.save_dir}")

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
    out_path = os.path.join(args.save_dir, "hcbm_cub_tree.json")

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

        family_name = species_to_family[class_name]["family"]
        sibling_species = [s for s in family_to_species[family_name] if s != class_name]

        print(f"  [{i+1}/{len(classes)}] {class_name}  | family={family_name}", flush=True)
        try:
            tree = _query_tree(
                client,
                class_name=class_name,
                family_name=family_name,
                sibling_species=sibling_species,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                n_levels=args.n_levels,
                n_retries=args.n_retries,
                rate_limit_retries=args.rate_limit_retries,
                rate_limit_delay=args.rate_limit_delay,
            )
            all_trees[class_name] = tree
            counts = [len(tree["L0"])] + [len(tree[f"L{k}"]) for k in range(1, args.n_levels)]
            print("    -> " + ", ".join(f"L{k}:{counts[k]}" for k in range(args.n_levels)))
        except RuntimeError as e:
            print(f"    ERROR: {e}")
            errors.append(class_name)

        with open(out_path, "w") as f:
            json.dump(all_trees, f, indent=2)

    print("\n=== Done ===")
    print(f"  Generated : {len(all_trees)} classes   Errors: {len(errors)}")
    if errors:
        print(f"  Failed    : {errors}")
    print(f"  Tree file : {out_path}")
    print("\nNext step:")
    print("  python src/process_concepts_hcbm.py --dataset cub --n_levels "
          f"{args.n_levels} --gpt_dir {args.save_dir}")


if __name__ == "__main__":
    main()
