"""
process_concepts_hcbm.py — Build per-level concept sets with parent-link files from tree JSON.

Reads the tree JSON produced by generate_concepts_hcbm.py and:

1. Extracts per-level concept vocabularies (deduplicated across classes).
2. Assigns each level-k concept its majority-vote parent from level k-1.
3. Applies quality filters (length, class-name similarity, inter-concept dedup).
4. Saves aligned concept + parent files consumed by train_hcbm.py.

Output files
------------
  data/concept_sets/hcbm_<dataset>_L<k>.txt          — one concept per line
  data/concept_sets/hcbm_<dataset>_parent_L<k>.txt   — parent concept text per line
                                                        (same order as L<k>.txt)
                                                        absent for L0 (no parents)

The parent files use TEXT (not indices) so that index resolution happens during
training, AFTER any further manual edits to the concept lists.

Usage
-----
  python new_model/process_concepts_hcbm.py --dataset cub
  python new_model/process_concepts_hcbm.py --dataset imagenet --class_sim_cutoff 0.82
"""

import os
import sys
import json
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils
import conceptset_utils


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Process HCBM concept trees into filtered per-level text files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default="cub")
    parser.add_argument("--n_levels", type=int, default=3)

    # Quality filters
    parser.add_argument("--class_sim_cutoff", type=float, default=0.85)
    parser.add_argument("--other_sim_cutoff",  type=float, default=0.90)
    parser.add_argument("--max_len",           type=int,   default=40,
                        help="Max character length for a concept phrase (default: 40)")
    parser.add_argument("--print_prob", type=float, default=0.0,
                        help="Fraction of deleted concepts to print")

    # Paths
    parser.add_argument("--gpt_dir",  type=str, default="data/concept_sets/gpt3_init")
    parser.add_argument("--save_dir", type=str, default="data/concept_sets")
    parser.add_argument("--device",   type=str, default="cuda")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Tree parsing
# ---------------------------------------------------------------------------

def load_tree_json(gpt_dir, dataset):
    path = os.path.join(gpt_dir, f"hcbm_{dataset}_tree.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tree JSON not found: {path}\n"
            "Run  python new_model/generate_concepts_hcbm.py --dataset {dataset}  first."
        )
    with open(path) as f:
        return json.load(f)


def build_level_data(all_trees, n_levels):
    """
    From the per-class tree JSON, build per-level concept data.

    Returns
    -------
    level_concepts : list of list-of-str
        level_concepts[k]  = sorted list of all unique concept texts at level k
    parent_votes   : list of dict
        parent_votes[k][concept_text] = Counter({parent_text: n_classes})
        (empty for k=0)
    """
    # concept_text -> Counter({parent_text: count})
    votes = [{} for _ in range(n_levels)]

    for class_name, tree in all_trees.items():
        # Level 0 — no parent
        for text in tree.get("L0", []):
            if text not in votes[0]:
                votes[0][text] = Counter()
            votes[0][text]["__root__"] += 1

        # Level k >= 1 — each item has {"text": ..., "parent": ...}
        for k in range(1, n_levels):
            key = f"L{k}"
            for item in tree.get(key, []):
                text   = item.get("text",   "")
                parent = item.get("parent", "")
                if not text:
                    continue
                if text not in votes[k]:
                    votes[k][text] = Counter()
                votes[k][text][parent] += 1

    level_concepts = [sorted(votes[k].keys()) for k in range(n_levels)]
    return level_concepts, votes


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def filter_level(level_idx, concepts_raw, classes,
                 class_sim_cutoff, other_sim_cutoff, max_len, print_prob, device):
    """Apply the standard 3-stage GPT filter pipeline to one level's concept set."""
    concepts = list(concepts_raw)
    n_before = len(concepts)
    print(f"\n  L{level_idx}: {n_before} raw concepts")

    # Stage 1: length
    concepts = conceptset_utils.remove_too_long(concepts, max_len, print_prob)

    # Stage 2: class-name similarity
    concepts = conceptset_utils.filter_too_similar_to_cls(
        concepts, classes, class_sim_cutoff, device, print_prob)

    # Stage 3: intra-level near-duplicate removal
    concepts = conceptset_utils.filter_too_similar(
        concepts, other_sim_cutoff, device, print_prob)

    print(f"  L{level_idx}: {len(concepts)} concepts after filtering "
          f"(removed {n_before - len(concepts)})")
    return sorted(concepts)


# ---------------------------------------------------------------------------
# Parent resolution
# ---------------------------------------------------------------------------

def resolve_parents(filtered_k, votes_k, filtered_prev, fallback_idx=0):
    """
    For each concept in filtered_k, return the text of its designated parent
    in filtered_prev. Falls back to filtered_prev[fallback_idx] if the assigned
    parent was removed during filtering.

    Returns a list of parent texts (same length as filtered_k).
    """
    prev_set = set(filtered_prev)
    parents = []
    for concept in filtered_k:
        # majority-vote parent for this concept across all classes
        best_parent = votes_k[concept].most_common(1)[0][0]
        if best_parent in prev_set:
            parents.append(best_parent)
        else:
            # Parent was filtered out — fall back to the fallback concept
            parents.append(filtered_prev[fallback_idx])
    return parents


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()

    print(f"Dataset          : {args.dataset}")
    print(f"Levels           : {args.n_levels}")
    print(f"class_sim_cutoff : {args.class_sim_cutoff}")
    print(f"other_sim_cutoff : {args.other_sim_cutoff}")
    print(f"max_len          : {args.max_len}")

    # Load class names
    cls_file = data_utils.LABEL_FILES[args.dataset]
    with open(cls_file) as f:
        classes = [c for c in f.read().split("\n") if c.strip()]

    # Load and parse tree JSON
    print(f"\nLoading tree JSON ...")
    all_trees = load_tree_json(args.gpt_dir, args.dataset)
    print(f"  {len(all_trees)} class trees loaded")

    level_raw, votes = build_level_data(all_trees, args.n_levels)
    for k in range(args.n_levels):
        print(f"  L{k}: {len(level_raw[k])} unique raw concepts")

    os.makedirs(args.save_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Process level by level (coarse → fine)
    # -----------------------------------------------------------------------
    filtered_levels = []
    parent_lists    = []   # parent_lists[k] = list of parent texts for level k concepts
                           # (None for k=0)

    for k in range(args.n_levels):
        filtered = filter_level(
            level_idx        = k,
            concepts_raw     = level_raw[k],
            classes          = classes,
            class_sim_cutoff = args.class_sim_cutoff,
            other_sim_cutoff = args.other_sim_cutoff,
            max_len          = args.max_len,
            print_prob       = args.print_prob,
            device           = args.device,
        )

        if k == 0:
            parent_lists.append(None)
        else:
            parents = resolve_parents(
                filtered_k   = filtered,
                votes_k      = votes[k],
                filtered_prev= filtered_levels[k - 1],
            )
            parent_lists.append(parents)

        filtered_levels.append(filtered)

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    concept_paths = []
    parent_paths  = []

    for k, concepts in enumerate(filtered_levels):
        c_path = os.path.join(args.save_dir, f"hcbm_{args.dataset}_L{k}.txt")
        with open(c_path, "w") as f:
            f.write("\n".join(concepts))
        concept_paths.append(c_path)
        print(f"\n  L{k}: saved {len(concepts)} concepts  →  {c_path}")

        if parent_lists[k] is not None:
            p_path = os.path.join(args.save_dir, f"hcbm_{args.dataset}_parent_L{k}.txt")
            with open(p_path, "w") as f:
                f.write("\n".join(parent_lists[k]))
            parent_paths.append(p_path)
            print(f"  L{k}: saved parent links          →  {p_path}")

    # -----------------------------------------------------------------------
    # Print sizes and training command
    # -----------------------------------------------------------------------
    print("\n=== Summary ===")
    for k in range(args.n_levels):
        print(f"  L{k}: {len(filtered_levels[k])} concepts"
              + (f"  (parent file: {parent_paths[k-1]})" if k > 0 else "  (no parents — coarse gate)"))

    concept_sets_arg = ",".join(concept_paths)
    parent_sets_arg  = ",".join(parent_paths)
    print(
        f"\nReady to train. Run:\n\n"
        f"  python new_model/train_hcbm.py \\\n"
        f"      --dataset {args.dataset} \\\n"
        f"      --n_levels {args.n_levels} \\\n"
        f"      --concept_sets {concept_sets_arg} \\\n"
        f"      --parent_sets  {parent_sets_arg}\n"
    )


if __name__ == "__main__":
    main()
