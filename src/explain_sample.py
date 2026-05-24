"""
explain_sample.py — Single-sample hierarchical explanation for HCBM.

Picks a random image from the validation set, runs it through the model,
and prints a full per-concept tree explanation showing:

  • Predicted class  vs  True class  (correct / wrong)
  • L0 concept activations (coarse, ungated)
  • Tree paths: each L0 root → its L1 children → their L2 children
    with the per-concept gated activation score at each node
  • Top contributing concepts in the final classifier weight layer

Usage:
  python new_model/explain_sample.py --load_dir saved_models/cifar10_hcbm
  python new_model/explain_sample.py --load_dir saved_models/cub_hcbm --seed 42
  python new_model/explain_sample.py --load_dir saved_models/cub_hcbm --index 17
  python new_model/explain_sample.py --load_dir saved_models/cub_hcbm --only_wrong
"""

import os
import sys
import json
import random
import argparse
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils
import clip as clip_module
from hcbm import load_hcbm


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Single-sample HCBM explanation")
parser.add_argument("--load_dir",       type=str, required=True,
                    help="Path to a saved HCBM directory (contains args.txt, W_c_*.pt …)")
parser.add_argument("--dataset",        type=str, default=None,
                    help="Dataset name; inferred from args.txt if omitted")
parser.add_argument("--device",         type=str, default="cuda")
parser.add_argument("--seed",           type=int, default=None,
                    help="Random seed for reproducibility")
parser.add_argument("--index",          type=int, default=None,
                    help="Use this specific validation-set index instead of a random one")
parser.add_argument("--only_wrong",     action="store_true",
                    help="Keep re-sampling until a mis-classified image is found")
parser.add_argument("--top_k",          type=int, default=5,
                    help="Number of top concepts shown per tree node (default: 5)")


# ---------------------------------------------------------------------------
# Tree helpers (shared with evaluate_hcbm.py)
# ---------------------------------------------------------------------------

def _build_children(model):
    """
    Returns children[k][parent_idx] = [child_idx, ...]  for each level k < n_levels-1.
    """
    n_levels = model.n_levels
    children = []
    for k in range(n_levels - 1):
        d = defaultdict(list)
        pidx_next = model.parent_idx[k + 1]
        if pidx_next is not None:
            for child_i, par_i in enumerate(pidx_next.cpu().tolist()):
                d[par_i].append(child_i)
        children.append(d)
    return children


def _print_tree(acts_per_level, concept_lists, children, n_levels, top_k):
    """
    Print the full concept tree for a single image.
    acts_per_level[k] is a 1-D tensor of gated activations at level k.
    """
    acts0   = acts_per_level[0]
    n_c0    = len(concept_lists[0])
    topk0_v, topk0_i = torch.topk(acts0, k=min(top_k, n_c0))

    print("  L0 (coarse, ungated):")
    for v, i in zip(topk0_v.tolist(), topk0_i.tolist()):
        print(f"    {concept_lists[0][i]:<45s}  {v:+.3f}")

    if n_levels == 1:
        return

    print(f"\n  Hierarchy paths (top-{top_k} L0 roots → children):")
    for root_v, root_i in zip(topk0_v.tolist(), topk0_i.tolist()):
        _recurse(acts_per_level, concept_lists, children, n_levels,
                 level=0, node_i=root_i, score=root_v,
                 indent=4, top_k=top_k)


def _recurse(acts_per_level, concept_lists, children, n_levels,
             level, node_i, score, indent, top_k):
    txt    = concept_lists[level][node_i]
    prefix = "└── " if level > 0 else ""
    print(f"{'':>{indent}}{prefix}L{level}: '{txt}'  ({score:+.3f})")

    if level >= n_levels - 1:
        return

    child_ids = children[level].get(node_i, [])
    if not child_ids:
        return

    acts_next   = acts_per_level[level + 1]
    child_pairs = sorted(
        [(ci, acts_next[ci].item()) for ci in child_ids],
        key=lambda x: -x[1]
    )
    for ci, cv in child_pairs[:top_k]:
        _recurse(acts_per_level, concept_lists, children, n_levels,
                 level + 1, ci, cv, indent + 4, top_k)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    # ---- Load model ---------------------------------------------------
    model = load_hcbm(args.load_dir, args.device)
    model.eval()

    with open(os.path.join(args.load_dir, "args.txt")) as f:
        saved_args = json.load(f)

    dataset  = args.dataset or saved_args["dataset"]
    backbone = saved_args["backbone"]
    n_levels = model.n_levels

    has_parent_idx = any(
        model.parent_idx[k] is not None for k in range(1, n_levels)
    )

    # ---- Load validation dataset -------------------------------------
    if backbone.startswith("clip_"):
        _, preprocess = clip_module.load(backbone[5:], device=args.device)
    else:
        _, preprocess = data_utils.get_target_model(backbone, args.device)

    val_data = data_utils.get_data(dataset + "_val", preprocess)

    cls_file = data_utils.LABEL_FILES[dataset]
    with open(cls_file) as f:
        class_names = [c for c in f.read().split("\n") if c.strip()]

    n_val = len(val_data)

    # ---- Pick sample -------------------------------------------------
    if args.index is not None:
        idx = args.index % n_val
        image, label = val_data[idx]
    else:
        attempts = 0
        while True:
            idx   = random.randint(0, n_val - 1)
            image, label = val_data[idx]
            attempts += 1

            with torch.no_grad():
                inp    = image.unsqueeze(0).to(args.device)
                logits, gated_acts = model(inp)
                pred   = logits.argmax(dim=1).item()

            correct = (pred == label)
            if not args.only_wrong or not correct:
                break
            if attempts > 500:
                print("WARNING: could not find a mis-classified sample in 500 attempts.")
                break

    # ---- Forward pass on chosen sample -------------------------------
    with torch.no_grad():
        inp   = image.unsqueeze(0).to(args.device)
        logits, gated_acts = model(inp)

    pred  = logits.argmax(dim=1).item()
    true  = label if isinstance(label, int) else label.item()

    # Top-5 class probabilities
    probs      = torch.softmax(logits[0], dim=0).cpu()
    top5_v, top5_i = torch.topk(probs, k=min(5, len(class_names)))

    # Squeeze batch dimension from gated activations
    acts = [gated_acts[k][0].cpu() for k in range(n_levels)]

    # ---- Print explanation -------------------------------------------
    pred_correct = "✓ CORRECT" if pred == true else "✗ WRONG"
    print("=" * 60)
    print(f"  Sample index  : {idx}")
    print(f"  True class    : {class_names[true]}")
    print(f"  Predicted     : {class_names[pred]}  [{pred_correct}]")
    print(f"  Model         : {n_levels}-level HCBM  "
          f"({'per-concept gating' if has_parent_idx else 'mean fallback'})")
    print("=" * 60)

    print("\nTop-5 predicted classes:")
    for v, i in zip(top5_v.tolist(), top5_i.tolist()):
        marker = "  <-- predicted" if i == pred else ""
        marker += "  <-- true" if i == true else ""
        print(f"  {class_names[i]:<30s}  p={v:.3f}{marker}")

    print("\nConcept activations (hierarchical tree):")
    children = _build_children(model) if n_levels > 1 else []
    _print_tree(acts, model.concept_lists, children, n_levels, args.top_k)

    # ---- Final-layer weights for predicted class ---------------------
    W_g = model.final.weight.detach().cpu()   # (n_classes, sum_k n_ck)
    all_concept_names = []
    level_offsets     = []
    offset = 0
    for k in range(n_levels):
        level_offsets.append(offset)
        all_concept_names.extend([f"L{k}:{c}" for c in model.concept_lists[k]])
        offset += len(model.concept_lists[k])

    print(f"\nTop concept weights for predicted class '{class_names[pred]}':")
    weights = W_g[pred]                           # (total_concepts,)
    scores  = weights * torch.cat(acts)           # weight × activation
    top_w_v, top_w_i = torch.topk(scores, k=min(args.top_k, len(all_concept_names)))
    for v, i in zip(top_w_v.tolist(), top_w_i.tolist()):
        print(f"  {all_concept_names[i]:<55s}  w×a={v:+.3f}  "
              f"(w={weights[i]:+.3f}, a={torch.cat(acts)[i]:+.3f})")

    print()


if __name__ == "__main__":
    main()
