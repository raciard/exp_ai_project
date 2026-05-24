"""
train_hcbm.py — Label-free Hierarchical CBM training.

Architecture
------------
All concept levels project INDEPENDENTLY from the same backbone features.
Each finer concept is gated by the activation of its SPECIFIC NAMED PARENT
in the level above (not by the mean of the whole level):

  Backbone ──► features ──► W_c_0  ──► concepts_0  (coarse, L0 — ungated)
                        ├── W_c_1  ──► concepts_1  (medium, L1 — gated per-concept by parent in L0)
                        └── W_c_2  ──► concepts_2  (fine,   L2 — gated per-concept by parent in L1)

Gating:
  gated[1][i] = raw[1][i] * sigmoid(gated[0][parent_idx[1][i]])
  gated[2][i] = raw[2][i] * sigmoid(gated[1][parent_idx[2][i]])

Parent-concept files are produced by process_concepts_hcbm.py.

Usage example (3 levels, CUB):
  python new_model/train_hcbm.py \
      --dataset cub \
      --concept_sets data/concept_sets/hcbm_cub_L0.txt,data/concept_sets/hcbm_cub_L1.txt,data/concept_sets/hcbm_cub_L2.txt \
      --parent_sets  data/concept_sets/hcbm_cub_parent_L1.txt,data/concept_sets/hcbm_cub_parent_L2.txt \
      --n_levels 3 \
      --save_dir saved_models/cub_hcbm
"""

import torch
import os
import sys
import random
import argparse
import datetime
import json

# Allow importing from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils
import data_utils
import similarity
from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
from torch.utils.data import DataLoader, TensorDataset
from hcbm import HCBM_model, save_hcbm

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Train a Label-free Hierarchical CBM")

parser.add_argument("--dataset", type=str, default="cifar10")
parser.add_argument(
    "--concept_sets", type=str, default=None,
    help="Comma-separated paths to concept set files, one per level (e.g., "
         "data/concept_sets/cifar10_filtered.txt,data/concept_sets/cifar10_coarse.txt). "
         "If only one path is given it is reused for every level."
)
parser.add_argument("--n_levels", type=int, default=2,
                    help="Number of concept bottleneck levels (default: 2)")
parser.add_argument("--backbone", type=str, default="clip_RN50",
                    help="Pretrained backbone (same options as train_cbm.py)")
parser.add_argument("--clip_name", type=str, default="ViT-B/16",
                    help="CLIP model used for concept alignment")

parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--batch_size", type=int, default=512,
                    help="Batch size for saving backbone / CLIP activations")
parser.add_argument("--saga_batch_size", type=int, default=256,
                    help="Batch size for the final-layer glm_saga solver")
parser.add_argument("--proj_batch_size", type=int, default=50000,
                    help="Batch size used when training projection layers")

parser.add_argument("--feature_layer", type=str, default="layer4",
                    help="Backbone layer from which features are extracted")
parser.add_argument("--activation_dir", type=str, default="saved_activations",
                    help="Directory for cached backbone / CLIP activations")
parser.add_argument("--save_dir", type=str, default="saved_models",
                    help="Root directory; model saved under <save_dir>/<dataset>_hcbm/")

parser.add_argument("--clip_cutoff", type=float, default=0.25,
                    help="Top-5 CLIP similarity threshold; concepts below are dropped")
parser.add_argument("--proj_steps", type=int, default=1000,
                    help="Gradient-descent steps per projection layer")
parser.add_argument("--interpretability_cutoff", type=float, default=0.45,
                    help="Per-concept CLIP similarity threshold after projection training")
parser.add_argument("--lam", type=float, default=0.0007,
                    help="Regularisation strength λ for the final glm_saga layer")
parser.add_argument("--alpha", type=float, default=0.99,
                    help="ElasticNet mixing parameter for the final layer. "
                         "1.0 = pure L1 (Lasso / sparsity), 0.0 = pure L2 (Ridge), "
                         "0 < alpha < 1 = ElasticNet blend (default: 0.99)")
parser.add_argument("--step_size", type=float, default=0.1,
                    help="Learning-rate for the glm_saga solver (default: 0.1)")
parser.add_argument("--n_iters", type=int, default=1000,
                    help="Solver iterations for the final layer")
parser.add_argument(
    "--parent_sets", type=str, default=None,
    help="Comma-separated paths to parent concept text files, one per level>=1 "
         "(e.g. hcbm_cub_parent_L1.txt,hcbm_cub_parent_L2.txt). "
         "Each file has one parent-concept text per line, aligned with its --concept_sets file. "
         "When provided, gating is per-concept (concept i is gated by its named parent). "
         "When omitted, falls back to mean-level gating."
)
parser.add_argument("--mode", type=str, default="multiplicative",
                    choices=["multiplicative", "masking"],
                    help="Hierarchical gating mode: 'multiplicative' (sigmoid gate) "
                         "or 'masking' (hard threshold gate)")
parser.add_argument("--threshold", type=float, default=0.0,
                    help="Activation threshold θ used only in masking mode")
parser.add_argument("--print", action="store_true",
                    help="Print names of dropped concepts at each stage")
parser.add_argument(
    "--taxonomy_json", type=str, default=None,
    help="Path to taxonomy JSON (e.g. data/concept_sets/gpt3_init/hcbm_cub_tree.json). "
         "When provided, a static semantic mask is built and applied to the final "
         "linear layer so that class c can only use concepts from its own hierarchy."
)


# ---------------------------------------------------------------------------
# Semantic mask helper
# ---------------------------------------------------------------------------

def _build_semantic_mask(taxonomy_json_path, classes, concept_lists, n_concepts=None):
    """
    Build a float mask of shape [num_classes, n_concepts].

    mask[c, j] = 1.0  if concept j is part of class c's taxonomy hierarchy
    mask[c, j] = 0.0  otherwise

    Parameters
    ----------
    taxonomy_json_path : str
    classes            : list[str]   class names in label order
    concept_lists      : list[list[str]]  final concept lists per level
    n_concepts         : int, optional
        Explicit column count for the mask.  Must equal W_g.shape[1].
        Defaults to sum(len(cl) for cl in concept_lists).
        Pass this explicitly to guarantee the mask shape matches W_g.
    """
    with open(taxonomy_json_path) as f:
        taxonomy = json.load(f)

    # Build the flat, ordered list of all concepts (same order as the
    # concatenated bottleneck vector passed to the final linear layer).
    all_concepts = [c for level_concepts in concept_lists for c in level_concepts]
    concept_to_idx = {c: i for i, c in enumerate(all_concepts)}

    n_from_lists = len(all_concepts)
    if n_concepts is None:
        n_concepts = n_from_lists
    elif n_concepts != n_from_lists:
        print(
            f"  [semantic mask] WARNING: concept_lists total ({n_from_lists}) "
            f"!= W_g columns ({n_concepts}). "
            f"Mask built with {n_concepts} columns; "
            f"{abs(n_concepts - n_from_lists)} concept(s) will be unmatched."
        )

    n_classes = len(classes)
    mask = torch.zeros(n_classes, n_concepts)

    missing = []
    for cls_idx, class_name in enumerate(classes):
        if class_name not in taxonomy:
            missing.append(class_name)
            # Fallback: allow all concepts for unseen classes
            mask[cls_idx] = 1.0
            continue

        tree = taxonomy[class_name]
        class_concepts = set()

        # L0: plain list of strings
        for c in tree.get("L0", []):
            class_concepts.add(c)

        # L1, L2, … : list of {"text": ..., "parent": ...}
        for k in range(1, 20):
            key = f"L{k}"
            if key not in tree:
                break
            for item in tree[key]:
                class_concepts.add(item["text"])

        for c in class_concepts:
            if c in concept_to_idx:
                mask[cls_idx, concept_to_idx[c]] = 1.0

    if missing:
        print(f"  [semantic mask] WARNING: {len(missing)} classes not found in "
              f"taxonomy — using full mask for them: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    return mask


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _train_projection(
    train_features, val_features,
    clip_train, clip_val,
    n_concepts, device, proj_steps, proj_batch_size
):
    """
    Learn a linear projection from *train_features* (shape N×d_in) to
    *n_concepts* dimensions, guided by *clip_train* (shape N×n_concepts).

    Returns the best projection layer (weights selected by val loss).
    """
    similarity_fn = similarity.cos_similarity_cubed_single

    proj_layer = torch.nn.Linear(
        in_features=train_features.shape[1],
        out_features=n_concepts,
        bias=False
    ).to(device)
    opt = torch.optim.Adam(proj_layer.parameters(), lr=1e-3)

    indices = list(range(len(train_features)))
    best_val_loss = float("inf")
    best_weights  = proj_layer.weight.clone()
    best_step     = 0
    proj_batch_size = min(proj_batch_size, len(train_features))

    for i in range(proj_steps):
        batch = torch.LongTensor(random.sample(indices, k=proj_batch_size))
        outs  = proj_layer(train_features[batch].to(device).detach())
        loss  = -similarity_fn(clip_train[batch].to(device).detach(), outs)
        loss  = torch.mean(loss)
        loss.backward()
        opt.step()

        if i % 50 == 0 or i == proj_steps - 1:
            with torch.no_grad():
                val_out  = proj_layer(val_features.to(device).detach())
                val_loss = torch.mean(-similarity_fn(clip_val.to(device).detach(), val_out))

            if i == 0:
                best_val_loss = val_loss
                best_step     = i
                best_weights  = proj_layer.weight.clone()
                print(f"  Step {i:4d} | train sim {-loss.cpu():.4f} | val sim {-val_loss.cpu():.4f}")
            elif val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step     = i
                best_weights  = proj_layer.weight.clone()
            else:
                break  # early stopping

        opt.zero_grad()




    proj_layer.load_state_dict({"weight": best_weights})
    print(f"  Best step {best_step} | val sim {-best_val_loss.cpu():.4f}")
    return proj_layer


def _filter_concepts(concepts, proj_layer, val_features, val_clip_features,
                     clip_cutoff, interpretability_cutoff,
                     highest_scores, verbose, device):
    """
    Two-stage concept filtering (same logic as train_cbm.py):
      1. Remove concepts whose mean top-5 CLIP image-similarity is low.
      2. Remove concepts whose learned projection similarity is low.

    Returns (kept_concepts, interpretable_mask).
    """
    similarity_fn = similarity.cos_similarity_cubed_single

    # Stage 1 already applied (highest_scores passed in)
    clip_mask = highest_scores > clip_cutoff
    if verbose:
        for i, c in enumerate(concepts):
            if not clip_mask[i]:
                print(f"  [CLIP filter] dropping '{c}' (top5={highest_scores[i]:.3f})")
    concepts = [concepts[i] for i in range(len(concepts)) if clip_mask[i]]

    # Stage 2 – interpretability via projection similarity
    with torch.no_grad():
        outs = proj_layer(val_features.to(device).detach())
        sim  = similarity_fn(val_clip_features.to(device).detach(), outs)
        interp_mask = sim > interpretability_cutoff

    if verbose:
        for i, c in enumerate(concepts):
            if not interp_mask[i]:
                print(f"  [Interp filter] dropping '{c}' (sim={sim[i]:.3f})")
    concepts = [concepts[i] for i in range(len(concepts)) if interp_mask[i]]

    return concepts, interp_mask


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_hcbm_and_save(args):
    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Resolve concept sets -----------------------------------------
    if args.concept_sets is None:
        # Default: use the standard filtered set for every level
        default = f"data/concept_sets/{args.dataset}_filtered.txt"
        concept_set_paths = [default] * args.n_levels
    else:
        parts = [p.strip() for p in args.concept_sets.split(",")]
        if len(parts) == 1:
            concept_set_paths = parts * args.n_levels
        else:
            concept_set_paths = parts
            if len(concept_set_paths) != args.n_levels:
                raise ValueError(
                    f"--concept_sets has {len(concept_set_paths)} entries but "
                    f"--n_levels is {args.n_levels}"
                )

    d_train = args.dataset + "_train"
    d_val   = args.dataset + "_val"

    # ---- Class names (for final classifier) ---------------------------
    cls_file = data_utils.LABEL_FILES[args.dataset]
    with open(cls_file) as f:
        classes = f.read().split("\n")

    # ---- Save backbone + CLIP image activations once ------------------
    # We save activations using the FIRST concept set to seed the backbone
    # cache; the CLIP text features for each level are saved separately.
    print("\n=== Saving backbone and CLIP image activations ===")
    for d_probe in [d_train, d_val]:
        utils.save_activations(
            clip_name    = args.clip_name,
            target_name  = args.backbone,
            target_layers= [args.feature_layer],
            d_probe      = d_probe,
            concept_set  = concept_set_paths[0],
            batch_size   = args.batch_size,
            device       = args.device,
            pool_mode    = "avg",
            save_dir     = args.activation_dir,
        )

    target_save_name, clip_save_name, _ = utils.get_save_names(
        args.clip_name, args.backbone, args.feature_layer,
        d_train, concept_set_paths[0], "avg", args.activation_dir
    )
    val_target_save_name, val_clip_save_name, _ = utils.get_save_names(
        args.clip_name, args.backbone, args.feature_layer,
        d_val, concept_set_paths[0], "avg", args.activation_dir
    )

    with torch.no_grad():
        backbone_train = torch.load(target_save_name,     map_location="cpu").float()
        backbone_val   = torch.load(val_target_save_name, map_location="cpu").float()
        clip_img_train = torch.load(clip_save_name,       map_location="cpu").float()
        clip_img_train /= torch.norm(clip_img_train, dim=1, keepdim=True)
        clip_img_val   = torch.load(val_clip_save_name,   map_location="cpu").float()
        clip_img_val   /= torch.norm(clip_img_val,   dim=1, keepdim=True)

    # ---- Level-by-level concept projection training -------------------
    # KEY: every level projects from backbone features, not from the previous
    # level's concept space.  Gating is applied AFTER all levels are trained.
    # ---- Pre-load parent concept text files --------------------------
    # parent_for[k] = {concept_text: parent_text} for level k
    # Built from --parent_sets files (one file per level>=1, aligned with concept_sets)
    parent_for = [None] * args.n_levels   # parent_for[0] = None (L0 has no parents)
    if args.parent_sets is not None:
        parent_set_paths = [p.strip() for p in args.parent_sets.split(",")]
        if len(parent_set_paths) != args.n_levels - 1:
            raise ValueError(
                f"--parent_sets has {len(parent_set_paths)} entries but "
                f"n_levels-1 = {args.n_levels - 1} (need one file per level >= 1)"
            )
        for k, ppath in enumerate(parent_set_paths, start=1):
            with open(concept_set_paths[k]) as cf, open(ppath) as pf:
                concepts_k = [c for c in cf.read().split("\n") if c.strip()]
                parents_k  = [p for p in pf.read().split("\n") if p.strip()]
            if len(concepts_k) != len(parents_k):
                raise ValueError(
                    f"Concept file and parent file for level {k} have different lengths: "
                    f"{len(concepts_k)} vs {len(parents_k)}"
                )
            parent_for[k] = dict(zip(concepts_k, parents_k))
        print(f"  Parent files loaded for levels {list(range(1, args.n_levels))}")
    else:
        print("  No --parent_sets provided; will use mean-level gating (fallback)")

    W_c_list        = []
    proj_means_list = []
    proj_stds_list  = []
    concept_lists   = []
    parent_idx_list = [None] * args.n_levels   # filled after each level is finalized
    raw_acts_train  = []   # un-gated, normalised concept activations per level
    raw_acts_val    = []

    for level in range(args.n_levels):
        concept_set_path = concept_set_paths[level]
        print(f"\n=== Training concept projection – Level {level} ===")
        print(f"    concept set : {concept_set_path}")
        print(f"    input dim   : {backbone_train.shape[1]}")

        # Load textual concepts for this level
        with open(concept_set_path) as f:
            concepts = [c for c in f.read().split("\n") if c.strip()]

        # Save / load CLIP text features for this level's concept set
        _, _, text_save_name = utils.get_save_names(
            args.clip_name, args.backbone, args.feature_layer,
            d_train, concept_set_path, "avg", args.activation_dir
        )
        # Load / regenerate CLIP text features for this level's concept set.
        # If a stale cached file exists with a different concept count, delete it first.
        import clip as clip_module
        if os.path.exists(text_save_name):
            probe = torch.load(text_save_name, map_location="cpu")
            if probe.shape[0] != len(concepts):
                print(f"    [cache] stale text features ({probe.shape[0]} vs {len(concepts)} concepts) — regenerating")
                os.remove(text_save_name)
            del probe

        if not os.path.exists(text_save_name):
            clip_model, _ = clip_module.load(args.clip_name, device=args.device)
            text_tokens   = clip_module.tokenize(
                [f"{w}" for w in concepts]
            ).to(args.device)
            utils.save_clip_text_features(clip_model, text_tokens, text_save_name)
            del clip_model

        with torch.no_grad():
            text_features = torch.load(text_save_name, map_location="cpu").float()
            text_features /= torch.norm(text_features, dim=1, keepdim=True)

        # CLIP concept similarity scores for train / val
        clip_train_level = clip_img_train @ text_features.T   # (N_train, n_concepts)
        clip_val_level   = clip_img_val   @ text_features.T   # (N_val,   n_concepts)

        # Top-5 mean CLIP activation per concept
        highest = torch.mean(torch.topk(clip_train_level, dim=0, k=5)[0], dim=0)

        # Filter by CLIP cutoff before projection training
        clip_mask  = highest > args.clip_cutoff
        if args.print:
            for i, c in enumerate(concepts):
                if not clip_mask[i]:
                    print(f"  [CLIP filter] dropping '{c}' (top5={highest[i]:.3f})")
        concepts_pre = [concepts[i] for i in range(len(concepts)) if clip_mask[i]]

        clip_train_filtered = clip_train_level[:, clip_mask]
        clip_val_filtered   = clip_val_level[:,   clip_mask]

        print(f"    concepts after clip_cutoff filter : {len(concepts_pre)}")

        # Train projection layer  (always from backbone features)
        proj_layer = _train_projection(
            train_features  = backbone_train,
            val_features    = backbone_val,
            clip_train      = clip_train_filtered,
            clip_val        = clip_val_filtered,
            n_concepts      = len(concepts_pre),
            device          = args.device,
            proj_steps      = args.proj_steps,
            proj_batch_size = args.proj_batch_size,
        )

        # Interpretability filter (stage 2)
        with torch.no_grad():
            val_outs = proj_layer(backbone_val.to(args.device).detach())
            sim      = similarity.cos_similarity_cubed_single(
                clip_val_filtered.to(args.device).detach(), val_outs
            )
            interp_mask = sim > args.interpretability_cutoff

        if args.print:
            for i, c in enumerate(concepts_pre):
                if not interp_mask[i]:
                    print(f"  [Interp filter] dropping '{c}' (sim={sim[i]:.3f})")

        concepts_final = [concepts_pre[i] for i in range(len(concepts_pre)) if interp_mask[i]]
        print(f"    concepts after interpretability filter : {len(concepts_final)}")

        if len(concepts_final) == 0:
            raise RuntimeError(
                f"No concepts survived at level {level}. "
                "Try lowering --clip_cutoff or --interpretability_cutoff."
            )

        # Keep only interpretable weights
        W_c = proj_layer.weight[interp_mask].detach().cpu()
        proj_layer_final = torch.nn.Linear(W_c.shape[1], W_c.shape[0], bias=False)
        proj_layer_final.load_state_dict({"weight": W_c})

        # Compute raw (un-gated) normalised activations from backbone
        with torch.no_grad():
            train_acts = proj_layer_final(backbone_train.detach())
            val_acts   = proj_layer_final(backbone_val.detach())

            mean = train_acts.mean(dim=0, keepdim=True)
            std  = train_acts.std(dim=0,  keepdim=True)
            std[std < 1e-8] = 1.0

            train_acts_norm = (train_acts - mean) / std
            val_acts_norm   = (val_acts   - mean) / std

        W_c_list.append(W_c)
        proj_means_list.append(mean)
        proj_stds_list.append(std)
        concept_lists.append(concepts_final)
        raw_acts_train.append(train_acts_norm)
        raw_acts_val.append(val_acts_norm)

        # Resolve parent indices for this level (uses the now-finalised
        # concept_lists[level-1] and the parent_for[level] text map).
        if level > 0 and parent_for[level] is not None:
            prev_idx = {c: i for i, c in enumerate(concept_lists[level - 1])}
            pidx = torch.LongTensor([
                prev_idx.get(parent_for[level].get(c, ""), 0)
                for c in concepts_final
            ])
            parent_idx_list[level] = pidx
            n_unique_parents = pidx.unique().numel()
            print(f"    parent_idx resolved: {len(concepts_final)} concepts "
                  f"-> {n_unique_parents} unique parents in L{level-1}")

        del text_features, clip_train_level, clip_val_level
        del clip_train_filtered, clip_val_filtered

    # ---- Apply hierarchical gating cascade ---------------------------
    # Per-concept gating when parent_idx is available; else mean-level fallback.
    print("\n=== Applying hierarchical gating ===")
    print(f"    mode      : {args.mode}")
    use_per_concept = any(p is not None for p in parent_idx_list[1:])
    print(f"    gating    : {'per-concept (parent_idx)' if use_per_concept else 'mean-level (fallback)'}")

    gated_train = [raw_acts_train[0].clone()]
    gated_val   = [raw_acts_val[0].clone()]

    for k in range(1, args.n_levels):
        tr_raw = raw_acts_train[k].clone()
        v_raw  = raw_acts_val[k].clone()

        if parent_idx_list[k] is not None:
            # Per-concept: concept i gets its specific parent's gated activation
            parent_tr = gated_train[k - 1][:, parent_idx_list[k]]  # (N, n_ck)
            parent_v  = gated_val[k - 1][:,   parent_idx_list[k]]
            gate_tr   = torch.sigmoid(parent_tr)
            gate_v    = torch.sigmoid(parent_v)
        else:
            # Mean-level fallback
            agg_tr  = gated_train[k - 1].mean(dim=1, keepdim=True)
            agg_v   = gated_val[k - 1].mean(dim=1,   keepdim=True)
            gate_tr = torch.sigmoid(agg_tr)
            gate_v  = torch.sigmoid(agg_v)

        gated_train.append(tr_raw * gate_tr)
        gated_val.append(  v_raw  * gate_v)

        mean_gate_tr = gate_tr.mean().item()
        print(f"    L{k}: {len(concept_lists[k])} concepts | mean gate: {mean_gate_tr:.3f}")

    print(f"    L0: {len(concept_lists[0])} concepts (ungated)")

    # Concatenate all gated activations → input to final classifier
    train_feats = torch.cat(gated_train, dim=1)   # (N_train, sum_k n_ck)
    val_feats   = torch.cat(gated_val,   dim=1)   # (N_val,   sum_k n_ck)
    print(f"    Final bottleneck dim: {train_feats.shape[1]}")

    # ---- Final sparse classifier (glm_saga) ---------------------------
    print("\n=== Training final classifier (glm_saga) ===")

    train_targets = data_utils.get_targets_only(d_train)
    val_targets   = data_utils.get_targets_only(d_val)

    train_y = torch.LongTensor(train_targets)
    val_y   = torch.LongTensor(val_targets)

    indexed_train_ds = IndexedTensorDataset(train_feats, train_y)
    val_ds           = TensorDataset(val_feats, val_y)

    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, shuffle=True)
    val_loader           = DataLoader(val_ds,           batch_size=args.saga_batch_size, shuffle=False)

    n_concepts_last = train_feats.shape[1]
    n_classes       = len(classes)

    # Linear classifier head (zero-initialised, same as original CBM)
    linear = torch.nn.Linear(n_concepts_last, n_classes).to(args.device)
    linear.weight.data.zero_()
    linear.bias.data.zero_()

    STEP_SIZE = args.step_size
    ALPHA     = args.alpha
    metadata  = {"max_reg": {"nongrouped": args.lam}}

    output_proj = glm_saga(
        linear, indexed_train_loader,
        STEP_SIZE, args.n_iters, ALPHA,
        epsilon=1, k=1,
        val_loader=val_loader, do_zero=False,
        metadata=metadata,
        n_ex=len(train_feats), n_classes=n_classes,
    )

    W_g = output_proj["path"][0]["weight"]
    b_g = output_proj["path"][0]["bias"]

    # ---- Build semantic mask (optional) ------------------------------
    semantic_mask = None
    if args.taxonomy_json:
        print("\n=== Building static semantic mask ===")
        n_concepts_for_mask = int(W_g.shape[1])
        semantic_mask = _build_semantic_mask(
            args.taxonomy_json, classes, concept_lists,
            n_concepts=n_concepts_for_mask,
        )
        n_active = int(semantic_mask.sum().item())
        n_total  = semantic_mask.numel()
        print(f"  Mask density : {n_active} / {n_total} = {n_active / n_total:.3f}")
        print(f"  Shape        : {list(semantic_mask.shape)}  [n_classes x n_concepts]")
    else:
        print("\n  --taxonomy_json not provided: semantic mask disabled")

    # ---- Build and save model ----------------------------------------
    print("\n=== Saving HCBM ===")
    model_save_dir = os.path.join(args.save_dir, f"{args.dataset}_hcbm")

    # Build the model object for validation
    model = HCBM_model(
        backbone_name   = args.backbone,
        W_c_list        = W_c_list,
        W_g             = W_g,
        b_g             = b_g,
        proj_means      = proj_means_list,
        proj_stds       = proj_stds_list,
        device          = args.device,
        parent_idx_list = parent_idx_list,
        mode            = args.mode,
        threshold       = args.threshold,
        semantic_mask   = semantic_mask,
    )
    model.concept_lists = concept_lists

    args_dict = vars(args)
    args_dict["concept_set_paths"] = concept_set_paths
    args_dict["mode"]              = args.mode
    args_dict["threshold"]         = args.threshold
    args_dict["taxonomy_json"]     = args.taxonomy_json
    args_dict["alpha"]             = args.alpha
    args_dict["step_size"]         = args.step_size
    args_dict["timestamp"]         = str(datetime.datetime.now())

    save_hcbm(model, model_save_dir, args_dict, concept_lists)

    # ---- Quick accuracy report (uses pre-gated cached activations) ----
    print("\n=== Validation accuracy ===")
    correct = 0
    total   = 0

    with torch.no_grad():
        for x_b, y_b in DataLoader(val_ds, batch_size=256):
            # Use model.classify() so the semantic mask is applied consistently
            # with the actual forward pass (model.final() would bypass it).
            logits = model.classify(x_b.to(args.device))
            preds  = logits.argmax(dim=1).cpu()
            correct += (preds == y_b).sum().item()
            total   += len(y_b)
    acc = 100.0 * correct / total
    print(f"  Validation accuracy : {acc:.2f}%")

    metrics = {
        "val_accuracy"        : acc,
        "n_concepts_per_level": [len(cl) for cl in concept_lists],
        "semantic_mask"       : (
            {
                "enabled"     : True,
                "density"     : float(semantic_mask.sum()) / semantic_mask.numel(),
                "shape"       : list(semantic_mask.shape),
            }
            if semantic_mask is not None
            else {"enabled": False}
        ),
    }
    for key in ("lam", "lr", "alpha", "time"):
        metrics[key] = float(output_proj["path"][0][key])
    metrics["saga_metrics"] = output_proj["path"][0]["metrics"]
    W_g_tensor = W_g if isinstance(W_g, torch.Tensor) else torch.tensor(W_g)
    nnz   = (W_g_tensor.abs() > 1e-5).sum().item()
    total = W_g_tensor.numel()
    metrics["sparsity"] = {
        "Non-zero weights"    : nnz,
        "Total weights"       : total,
        "Percentage non-zero" : nnz / total,
    }
    with open(os.path.join(model_save_dir, "metrics.txt"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to: {model_save_dir}")
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parser.parse_args()
    train_hcbm_and_save(args)
