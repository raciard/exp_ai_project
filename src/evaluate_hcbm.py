"""
evaluate_hcbm.py — Evaluate a trained Hierarchical LF-CBM (HCBM).

Produces hierarchical tree-path explanations that trace each active fine
concept back to its parent and grandparent concepts:

  Ferrari (top predicted class):
    Coarse (L0):
      "has four wheels"  (0.73)
      "rigid metal body" (0.61)
    Tree paths through all levels:
      "has four wheels" (0.73)
        └── L1: "low chassis stance"     (gated=0.58)
      "rigid metal body" (0.61)
        └── L1: "aerodynamic body"        (gated=0.62)
              └── L2: "scuderia red paint"  (gated=0.71)
              └── L2: "prancing horse badge" (gated=0.41)

Usage:
  python new_model/evaluate_hcbm.py --load_dir saved_models/cub_hcbm
"""

import os
import sys
import json
import torch
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils
import clip as clip_module
from hcbm import load_hcbm
from torch.utils.data import DataLoader


parser = argparse.ArgumentParser(description="Evaluate a Hierarchical LF-CBM")
parser.add_argument("--load_dir",          type=str, required=True)
parser.add_argument("--dataset",           type=str, default=None)
parser.add_argument("--device",            type=str, default="cuda")
parser.add_argument("--batch_size",        type=int, default=64)
parser.add_argument("--top_k_concepts",    type=int, default=8,
                    help="Number of top concepts to display per level per class")
parser.add_argument("--n_classes_display", type=int, default=20,
                    help="Number of classes to show in per-class concept report")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_parent_maps(model):
    """
    Returns parent_map: list of lists.
      parent_map[k][i] = (parent_level, parent_concept_idx)  for concept i at level k
    For k=0 (coarse), entries are None.
    """
    n_levels = model.n_levels
    parent_map = [None] * n_levels
    parent_map[0] = [None] * len(model.concept_lists[0])

    for k in range(1, n_levels):
        pidx = model.parent_idx[k]
        if pidx is not None:
            parent_map[k] = [
                (k - 1, pidx[i].item())
                for i in range(len(model.concept_lists[k]))
            ]
        else:
            parent_map[k] = [None] * len(model.concept_lists[k])

    return parent_map


def _format_tree_explanations(
    class_name, level_mean_acts, concept_lists, parent_map, n_levels, top_k
):
    """
    Build a human-readable tree explanation for one class.
    Shows the full ancestor chain for every top-k concept at the deepest level,
    or for every top-k L0 concept with their top descendants.
    """
    lines = [f"  Class: {class_name}"]

    # -- L0 concepts (roots of the hierarchy) --------------------------
    acts0     = level_mean_acts[0]
    n_c0      = len(concept_lists[0])
    topk0_v, topk0_i = torch.topk(acts0, k=min(top_k, n_c0))
    lines.append(f"    L0 (ungated coarse):")
    for v, i in zip(topk0_v.tolist(), topk0_i.tolist()):
        lines.append(f"      '{concept_lists[0][i]:40s}' score={v:+.3f}")

    if n_levels == 1:
        return "\n".join(lines)

    # -- Build reverse parent map: L(k-1) concept -> list of L(k) children ---
    # children[k-1][parent_idx] = [(child_idx, child_text), ...]
    children = []
    for k in range(n_levels - 1):
        d = defaultdict(list)
        pm_k1 = parent_map[k + 1]
        for child_i, pm_entry in enumerate(pm_k1):
            if pm_entry is not None:
                _, par_i = pm_entry
                d[par_i].append(child_i)
        children.append(d)

    # -- Print tree rooted at each top-k L0 concept --------------------
    lines.append(f"    Hierarchy paths (top-{top_k} L0 roots):")
    for root_v, root_i in zip(topk0_v.tolist(), topk0_i.tolist()):
        _print_tree_node(
            lines, concept_lists, children, level_mean_acts,
            level=0, node_idx=root_i, node_score=root_v,
            indent=6, max_per_node=top_k, max_levels=n_levels
        )

    return "\n".join(lines)


def _print_tree_node(
    lines, concept_lists, children, level_mean_acts,
    level, node_idx, node_score, indent, max_per_node, max_levels
):
    txt = concept_lists[level][node_idx]
    lines.append(f"{'':>{indent}}{'└── ' if level > 0 else ''}L{level}: '{txt}' ({node_score:+.3f})")

    if level >= max_levels - 1:
        return

    # children of this node at level+1
    child_indices = children[level].get(node_idx, [])
    if not child_indices:
        return

    acts_next = level_mean_acts[level + 1]
    child_scores = [(idx, acts_next[idx].item()) for idx in child_indices]
    child_scores.sort(key=lambda x: -x[1])
    for child_i, child_v in child_scores[:max_per_node]:
        _print_tree_node(
            lines, concept_lists, children, level_mean_acts,
            level + 1, child_i, child_v,
            indent + 4, max_per_node, max_levels
        )


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(args):
    # ---- Load model ---------------------------------------------------
    model = load_hcbm(args.load_dir, args.device)
    model.eval()

    with open(os.path.join(args.load_dir, "args.txt")) as f:
        saved_args = json.load(f)

    dataset   = args.dataset or saved_args["dataset"]
    backbone  = saved_args["backbone"]
    n_levels  = model.n_levels

    has_parent_idx = any(
        model.parent_idx[k] is not None for k in range(1, n_levels)
    )

    print(f"Loaded HCBM ({n_levels} levels)")
    for k in range(n_levels):
        has_p = (model.parent_idx[k] is not None) if k > 0 else False
        print(f"  L{k}: {len(model.concept_lists[k])} concepts "
              + ("[per-concept gating]" if has_p else "[ungated / mean fallback]"))

    if not has_parent_idx:
        print("  NOTE: no parent_idx saved — tree-path display unavailable.")

    # ---- Load validation data ----------------------------------------
    if backbone.startswith("clip_"):
        _, preprocess = clip_module.load(backbone[5:], device=args.device)
    else:
        _, preprocess = data_utils.get_target_model(backbone, args.device)

    val_data   = data_utils.get_data(dataset + "_val", preprocess)
    val_loader = DataLoader(val_data, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    cls_file = data_utils.LABEL_FILES[dataset]
    with open(cls_file) as f:
        class_names = [c for c in f.read().split("\n") if c.strip()]

    n_classes = len(class_names)

    # ---- Inference loop ----------------------------------------------
    correct = 0
    total   = 0
    level_sums   = [torch.zeros(n_classes, len(model.concept_lists[k]))
                    for k in range(n_levels)]
    class_counts = torch.zeros(n_classes)

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(args.device)
            logits, gated_acts = model(images)

            preds   = logits.argmax(dim=1).cpu()
            correct += (preds == labels).sum().item()
            total   += len(labels)

            for k in range(n_levels):
                acts_cpu = gated_acts[k].cpu()
                for cls_idx in range(n_classes):
                    mask = labels == cls_idx
                    if mask.any():
                        level_sums[k][cls_idx] += acts_cpu[mask].sum(dim=0)
            class_counts += torch.bincount(labels, minlength=n_classes).float()

    acc = 100.0 * correct / total
    print(f"\n=== Validation accuracy: {acc:.2f}% ===")

    # ---- Per-class gate quality report --------------------------------
    if has_parent_idx:
        # Report mean sigmoid(parent_act) per level as a proxy for gate openness
        print("\n  Mean sigmoid(parent activation) per level (gating strength):")
        for k in range(1, n_levels):
            pidx = model.parent_idx[k]
            if pidx is None:
                continue
            total_gate = 0.0
            cnt = 0
            for cls_idx in range(n_classes):
                c = class_counts[cls_idx].item()
                if c == 0:
                    continue
                prev_acts = level_sums[k - 1][cls_idx] / c   # (n_ck-1,)
                parent_acts = prev_acts[pidx.cpu()]           # (n_ck,)
                total_gate += torch.sigmoid(parent_acts).mean().item()
                cnt += 1
            if cnt:
                print(f"    L{k}: mean gate = {total_gate / cnt:.3f}")

    # ---- Per-class hierarchical explanation --------------------------
    top_k  = args.top_k_concepts
    n_show = min(args.n_classes_display, n_classes)
    print(f"\n=== Hierarchical explanations (top-{top_k}, first {n_show} classes) ===")

    parent_map = _build_parent_maps(model)

    for cls_idx in range(n_show):
        cls_name = class_names[cls_idx]
        cnt = max(class_counts[cls_idx].item(), 1)
        level_mean_acts = [level_sums[k][cls_idx] / cnt for k in range(n_levels)]

        if has_parent_idx:
            explanation = _format_tree_explanations(
                cls_name, level_mean_acts, model.concept_lists,
                parent_map, n_levels, top_k
            )
            print(explanation)
        else:
            # Fallback: flat per-level listing
            print(f"\n  Class: {cls_name}")
            for k in range(n_levels):
                acts_k   = level_mean_acts[k]
                n_c      = len(model.concept_lists[k])
                topk_v, topk_i = torch.topk(acts_k, k=min(top_k, n_c))
                items = [
                    f"'{model.concept_lists[k][i]}' ({topk_v[j]:.2f})"
                    for j, i in enumerate(topk_i.tolist())
                ]
                print(f"    L{k}: {', '.join(items)}")

    # ---- Final-layer weight analysis ---------------------------------
    print("\n=== Final classifier: top concept weights per class ===")
    W_g          = model.final.weight.detach().cpu()   # (n_classes, sum_k n_ck)
    all_concepts = []
    for k in range(n_levels):
        all_concepts.extend([f"L{k}:{c}" for c in model.concept_lists[k]])

    k_w = min(12, len(all_concepts))
    for cls_idx in range(n_show):
        cls_name = class_names[cls_idx]
        topk_v, topk_i = torch.topk(W_g[cls_idx].abs(), k=k_w)
        parts = [
            f"{all_concepts[i]} ({W_g[cls_idx][i]:.3f})"
            for i in topk_i.tolist()
        ]
        print(f"  {cls_name}: {', '.join(parts)}")

    # ---- Save summary ------------------------------------------------
    summary = {
        "val_accuracy"        : acc,
        "n_levels"            : n_levels,
        "n_concepts_per_level": [len(cl) for cl in model.concept_lists],
        "has_parent_idx"      : has_parent_idx,
    }
    out_path = os.path.join(args.load_dir, "eval_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {out_path}")


if __name__ == "__main__":
    args = parser.parse_args()
    evaluate(args)
