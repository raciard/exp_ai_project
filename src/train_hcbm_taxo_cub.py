"""
train_hcbm_taxo_cub.py — Train a Taxonomic Hierarchical LF-CBM for CUB-200.

Architecture
------------
All concept levels project INDEPENDENTLY from the same backbone features.
Each finer concept is gated by its specific parent in the level above.

  Backbone ──► features ──► W_c_0  ──► L0_acts  (family-level, ungated)
                        └── W_c_1  ──► L1_raw   ──► × sigmoid(L0[parent]) ──► L1_acts

Two classifiers are trained on the concept bottleneck:

  head_family  : glm_saga(L0_acts,           family_labels)  →  70 CUB families
  head_species : glm_saga([L0 ‖ L1]_acts,   species_labels) →  200 CUB species

Family labels are derived automatically from the species names:
  "Ruby throated Hummingbird" → family "Hummingbird"
  (last token of each CUB-200 class name)

Usage example (2 levels, CUB, ViT-B/16 backbone):
  python src/train_hcbm_taxo_cub.py \\
      --n_levels 2 \\
      --concept_sets data/concept_sets/hcbm_cub_L0.txt,data/concept_sets/hcbm_cub_L1.txt \\
      --parent_sets  data/concept_sets/hcbm_cub_parent_L1.txt \\
      --backbone clip_ViT-B/16 \\
      --save_dir saved_models/cub_taxo_hcbm
"""

import os
import sys
import json
import random
import argparse
import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import utils
import data_utils
import similarity
from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
from torch.utils.data import DataLoader, TensorDataset

import clip as clip_module
from hcbm_taxo_cub import HCBM_TaxoCUB, save_hcbm_taxo

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Train a Taxonomic LF-CBM for CUB (dual-head: family + species)"
)

parser.add_argument("--n_levels", type=int, default=2,
                    help="Number of concept bottleneck levels (default: 2)")
parser.add_argument(
    "--concept_sets", type=str, default=None,
    help="Comma-separated concept-set file paths, one per level. "
         "Default: hcbm_cub_L0.txt,hcbm_cub_L1.txt"
)
parser.add_argument(
    "--parent_sets", type=str, default=None,
    help="Comma-separated parent-concept file paths, one per level >= 1. "
         "Each line maps the concept at the same line of --concept_sets to its L0 parent."
)
parser.add_argument("--backbone", type=str, default="clip_ViT-B/16")
parser.add_argument("--clip_name", type=str, default="ViT-B/16")
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--saga_batch_size", type=int, default=256)
parser.add_argument("--proj_batch_size", type=int, default=50000)
parser.add_argument("--feature_layer", type=str, default="layer4")
parser.add_argument("--activation_dir", type=str, default="saved_activations")
parser.add_argument("--save_dir", type=str, default="saved_models/cub_taxo_hcbm")
parser.add_argument("--clip_cutoff", type=float, default=0.25)
parser.add_argument("--proj_steps", type=int, default=1000)
parser.add_argument("--interpretability_cutoff", type=float, default=0.45)
# Regularisation — separate lambdas allow tuning each head independently
parser.add_argument("--lam_species", type=float, default=0.0007,
                    help="glm_saga λ for the species head")
parser.add_argument("--lam_family",  type=float, default=0.0007,
                    help="glm_saga λ for the family head")
parser.add_argument("--alpha", type=float, default=0.99)
parser.add_argument("--step_size", type=float, default=0.1)
parser.add_argument("--n_iters", type=int, default=1000)
parser.add_argument("--head_training", type=str, default="glm_saga",
                    choices=["glm_saga", "hierarchical"],
                    help="How to train the final family/species heads")
parser.add_argument("--hier_lr", type=float, default=1e-2,
                    help="Learning rate for hierarchical joint head training")
parser.add_argument("--hier_epochs", type=int, default=300,
                    help="Epochs for hierarchical joint head training")
parser.add_argument("--hier_patience", type=int, default=30,
                    help="Early stopping patience for hierarchical joint head training")
parser.add_argument("--hier_family_weight", type=float, default=1.0,
                    help="Weight of the family cross-entropy term")
parser.add_argument("--hier_species_weight", type=float, default=1.0,
                    help="Weight of the species cross-entropy term")
parser.add_argument("--hier_consistency_weight", type=float, default=1.0,
                    help="Weight of the hierarchical consistency term")
parser.add_argument("--hier_consistency", type=str, default="js",
                    choices=["js", "mse"],
                    help="Consistency penalty between family head and aggregated species head")
parser.add_argument("--mode", type=str, default="multiplicative",
                    choices=["multiplicative"])
parser.add_argument("--threshold", type=float, default=0.0)
parser.add_argument("--print", action="store_true")
# Taxonomy file (auto-generated by data/cub_taxonomy.py)
parser.add_argument("--family_labels_file", type=str,
                    default="data/cub_family_labels.txt",
                    help="Integer family label per species, aligned with cub_classes.txt")
parser.add_argument("--families_file", type=str,
                    default="data/cub_families.txt",
                    help="Family names file (one per line, sorted)")


# ---------------------------------------------------------------------------
# Training helpers (identical to train_hcbm.py)
# ---------------------------------------------------------------------------

def _train_projection(train_features, val_features,
                      clip_train, clip_val,
                      n_concepts, device, proj_steps, proj_batch_size):
    similarity_fn = similarity.cos_similarity_cubed_single

    proj_layer = torch.nn.Linear(
        in_features=train_features.shape[1],
        out_features=n_concepts,
        bias=False,
    ).to(device)
    opt = torch.optim.Adam(proj_layer.parameters(), lr=1e-3)

    indices          = list(range(len(train_features)))
    best_val_loss    = float("inf")
    best_weights     = proj_layer.weight.clone()
    best_step        = 0
    proj_batch_size  = min(proj_batch_size, len(train_features))

    for i in range(proj_steps):
        batch = torch.LongTensor(random.sample(indices, k=proj_batch_size))
        outs  = proj_layer(train_features[batch].to(device).detach())
        loss  = torch.mean(-similarity_fn(clip_train[batch].to(device).detach(), outs))
        loss.backward()
        opt.step()
        opt.zero_grad()

        if i % 50 == 0 or i == proj_steps - 1:
            with torch.no_grad():
                val_out  = proj_layer(val_features.to(device).detach())
                val_loss = torch.mean(
                    -similarity_fn(clip_val.to(device).detach(), val_out)
                )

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

    proj_layer.load_state_dict({"weight": best_weights})
    print(f"  Best step {best_step} | val sim {-best_val_loss.cpu():.4f}")
    return proj_layer


def _filter_concepts(concepts, proj_layer, val_features, val_clip_features,
                     clip_cutoff, interpretability_cutoff,
                     highest_scores, verbose, device):
    similarity_fn = similarity.cos_similarity_cubed_single

    clip_mask = highest_scores > clip_cutoff
    if verbose:
        for i, c in enumerate(concepts):
            if not clip_mask[i]:
                print(f"  [CLIP filter] dropping '{c}' (top5={highest_scores[i]:.3f})")
    concepts = [concepts[i] for i in range(len(concepts)) if clip_mask[i]]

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


def _elastic_net_penalty(weight, lam, alpha):
    l1 = lam * alpha * weight.norm(p=1)
    l2 = 0.5 * lam * (1 - alpha) * (weight ** 2).sum()
    return l1 + l2


def _aggregate_species_probs(species_probs, species_to_family, n_families):
    family_probs = species_probs.new_zeros(species_probs.size(0), n_families)
    family_index = species_to_family.unsqueeze(0).expand(species_probs.size(0), -1)
    family_probs.scatter_add_(1, family_index, species_probs)
    return family_probs


def _hierarchical_consistency_loss(family_probs, family_from_species_probs, mode, eps=1e-8):
    if mode == "mse":
        return F.mse_loss(family_probs, family_from_species_probs)

    family_probs = family_probs.clamp_min(eps)
    family_from_species_probs = family_from_species_probs.clamp_min(eps)
    mid = 0.5 * (family_probs + family_from_species_probs)
    js_family = (family_probs * (family_probs.log() - mid.log())).sum(dim=1).mean()
    js_species = (
        family_from_species_probs * (family_from_species_probs.log() - mid.log())
    ).sum(dim=1).mean()
    return 0.5 * (js_family + js_species)


def _evaluate_joint_heads(family_linear, species_linear, loader, species_to_family, n_families,
                          lam_family, lam_species, alpha, consistency_mode,
                          family_weight, species_weight, consistency_weight, device):
    family_linear.eval()
    species_linear.eval()

    total_loss = 0.0
    total_family_ce = 0.0
    total_species_ce = 0.0
    total_consistency = 0.0
    total_examples = 0
    correct_family = 0
    correct_species = 0

    with torch.no_grad():
        for L0_batch, all_batch, y_family, y_species in loader:
            L0_batch = L0_batch.to(device)
            all_batch = all_batch.to(device)
            y_family = y_family.to(device)
            y_species = y_species.to(device)

            logits_family = family_linear(L0_batch)
            logits_species = species_linear(all_batch)

            loss_family = F.cross_entropy(logits_family, y_family)
            loss_species = F.cross_entropy(logits_species, y_species)
            probs_family = F.softmax(logits_family, dim=1)
            probs_species = F.softmax(logits_species, dim=1)
            probs_species_family = _aggregate_species_probs(
                probs_species, species_to_family, n_families
            )
            loss_consistency = _hierarchical_consistency_loss(
                probs_family, probs_species_family, consistency_mode
            )

            loss = (
                family_weight * loss_family
                + species_weight * loss_species
                + consistency_weight * loss_consistency
                + _elastic_net_penalty(family_linear.weight, lam_family, alpha)
                + _elastic_net_penalty(species_linear.weight, lam_species, alpha)
            )

            batch_size = y_species.size(0)
            total_examples += batch_size
            total_loss += loss.item() * batch_size
            total_family_ce += loss_family.item() * batch_size
            total_species_ce += loss_species.item() * batch_size
            total_consistency += loss_consistency.item() * batch_size
            correct_family += (logits_family.argmax(dim=1) == y_family).sum().item()
            correct_species += (logits_species.argmax(dim=1) == y_species).sum().item()

    return {
        "loss": total_loss / total_examples,
        "family_ce": total_family_ce / total_examples,
        "species_ce": total_species_ce / total_examples,
        "consistency": total_consistency / total_examples,
        "family_acc": 100.0 * correct_family / total_examples,
        "species_acc": 100.0 * correct_species / total_examples,
    }


def _train_joint_hierarchical_heads(L0_train, all_train, train_targets_family, train_targets_species,
                                    L0_val, all_val, val_targets_family, val_targets_species,
                                    species_to_family_label, n_families, args):
    device = args.device
    species_to_family = torch.LongTensor(species_to_family_label).to(device)

    family_linear = torch.nn.Linear(L0_train.shape[1], n_families).to(device)
    species_linear = torch.nn.Linear(all_train.shape[1], len(species_to_family_label)).to(device)
    family_linear.weight.data.zero_()
    family_linear.bias.data.zero_()
    species_linear.weight.data.zero_()
    species_linear.bias.data.zero_()

    train_ds = TensorDataset(L0_train, all_train, train_targets_family, train_targets_species)
    val_ds = TensorDataset(L0_val, all_val, val_targets_family, val_targets_species)
    train_loader = DataLoader(train_ds, batch_size=args.saga_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, shuffle=False)

    optimizer = torch.optim.Adam(
        list(family_linear.parameters()) + list(species_linear.parameters()),
        lr=args.hier_lr,
    )

    best_state = None
    best_val_loss = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0

    print("\n=== Training hierarchical joint heads ===")
    print(f"    consistency mode : {args.hier_consistency}")
    print(
        f"    loss weights     : family={args.hier_family_weight}, "
        f"species={args.hier_species_weight}, consistency={args.hier_consistency_weight}"
    )

    for epoch in range(args.hier_epochs):
        family_linear.train()
        species_linear.train()
        for L0_batch, all_batch, y_family, y_species in train_loader:
            L0_batch = L0_batch.to(device)
            all_batch = all_batch.to(device)
            y_family = y_family.to(device)
            y_species = y_species.to(device)

            logits_family = family_linear(L0_batch)
            logits_species = species_linear(all_batch)
            loss_family = F.cross_entropy(logits_family, y_family)
            loss_species = F.cross_entropy(logits_species, y_species)

            probs_family = F.softmax(logits_family, dim=1)
            probs_species = F.softmax(logits_species, dim=1)
            probs_species_family = _aggregate_species_probs(
                probs_species, species_to_family, n_families
            )
            loss_consistency = _hierarchical_consistency_loss(
                probs_family, probs_species_family, args.hier_consistency
            )

            loss = (
                args.hier_family_weight * loss_family
                + args.hier_species_weight * loss_species
                + args.hier_consistency_weight * loss_consistency
                + _elastic_net_penalty(family_linear.weight, args.lam_family, args.alpha)
                + _elastic_net_penalty(species_linear.weight, args.lam_species, args.alpha)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_metrics = _evaluate_joint_heads(
            family_linear, species_linear, train_loader,
            species_to_family, n_families,
            args.lam_family, args.lam_species, args.alpha,
            args.hier_consistency,
            args.hier_family_weight, args.hier_species_weight, args.hier_consistency_weight,
            device,
        )
        val_metrics = _evaluate_joint_heads(
            family_linear, species_linear, val_loader,
            species_to_family, n_families,
            args.lam_family, args.lam_species, args.alpha,
            args.hier_consistency,
            args.hier_family_weight, args.hier_species_weight, args.hier_consistency_weight,
            device,
        )

        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"  Epoch {epoch + 1:4d} | train loss {train_metrics['loss']:.4f} "
                f"| val loss {val_metrics['loss']:.4f} | fam acc {val_metrics['family_acc']:.2f}% "
                f"| sp acc {val_metrics['species_acc']:.2f}%"
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                "W_g_family": family_linear.weight.detach().cpu().clone(),
                "b_g_family": family_linear.bias.detach().cpu().clone(),
                "W_g_species": species_linear.weight.detach().cpu().clone(),
                "b_g_species": species_linear.bias.detach().cpu().clone(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.hier_patience:
                print(f"  Early stopping at epoch {epoch + 1} (best epoch {best_epoch + 1})")
                break

    family_linear.load_state_dict({
        "weight": best_state["W_g_family"].to(device),
        "bias": best_state["b_g_family"].to(device),
    })
    species_linear.load_state_dict({
        "weight": best_state["W_g_species"].to(device),
        "bias": best_state["b_g_species"].to(device),
    })

    return {
        "W_g_family": best_state["W_g_family"],
        "b_g_family": best_state["b_g_family"],
        "W_g_species": best_state["W_g_species"],
        "b_g_species": best_state["b_g_species"],
        "best_epoch": best_epoch + 1,
        "train_metrics": best_state["train_metrics"],
        "val_metrics": best_state["val_metrics"],
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_taxo_cub_and_save(args):
    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Resolve concept sets ----------------------------------------
    if args.concept_sets is None:
        default_sets = [
            f"data/concept_sets/hcbm_cub_L{k}.txt"
            for k in range(args.n_levels)
        ]
        concept_set_paths = default_sets
    else:
        parts = [p.strip() for p in args.concept_sets.split(",")]
        if len(parts) == 1:
            concept_set_paths = parts * args.n_levels
        else:
            concept_set_paths = parts
        if len(concept_set_paths) != args.n_levels:
            raise ValueError(
                f"--concept_sets has {len(concept_set_paths)} entries "
                f"but --n_levels is {args.n_levels}"
            )

    d_train = "cub_train"
    d_val   = "cub_val"

    # ---- Species class names -----------------------------------------
    with open(data_utils.LABEL_FILES["cub"]) as f:
        species_names = [s.strip() for s in f.read().splitlines() if s.strip()]
    n_species = len(species_names)

    # ---- Family labels -----------------------------------------------
    families_file = args.families_file
    family_labels_file = args.family_labels_file
    with open(families_file) as f:
        family_names = [s.strip() for s in f.read().splitlines() if s.strip()]
    with open(family_labels_file) as f:
        # One integer per species, aligned with species_names
        species_to_family_label = [
            int(line.strip()) for line in f if line.strip()
        ]
    n_families = len(family_names)
    print(f"Taxonomy: {n_species} species → {n_families} families")

    # ---- Save backbone + CLIP image activations ----------------------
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

    # ---- Pre-load parent concept text files --------------------------
    parent_for = [None] * args.n_levels
    if args.parent_sets is not None:
        parent_set_paths = [p.strip() for p in args.parent_sets.split(",")]
        if len(parent_set_paths) != args.n_levels - 1:
            raise ValueError(
                f"--parent_sets has {len(parent_set_paths)} entries but "
                f"n_levels-1 = {args.n_levels - 1}"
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

    # ---- Level-by-level concept projection training ------------------
    W_c_list        = []
    proj_means_list = []
    proj_stds_list  = []
    concept_lists   = []
    parent_idx_list = [None] * args.n_levels
    raw_acts_train  = []
    raw_acts_val    = []

    for level in range(args.n_levels):
        concept_set_path = concept_set_paths[level]
        print(f"\n=== Training concept projection — Level {level} "
              f"({'family-level' if level == 0 else 'species-level'}) ===")
        print(f"    concept set : {concept_set_path}")
        print(f"    input dim   : {backbone_train.shape[1]}")

        with open(concept_set_path) as f:
            concepts = [c for c in f.read().split("\n") if c.strip()]

        _, _, text_save_name = utils.get_save_names(
            args.clip_name, args.backbone, args.feature_layer,
            d_train, concept_set_path, "avg", args.activation_dir
        )
        if os.path.exists(text_save_name):
            probe = torch.load(text_save_name, map_location="cpu")
            if probe.shape[0] != len(concepts):
                print(f"    [cache] stale text features — regenerating")
                os.remove(text_save_name)
            del probe

        if not os.path.exists(text_save_name):
            clip_model, _ = clip_module.load(args.clip_name, device=args.device)
            text_tokens   = clip_module.tokenize(concepts).to(args.device)
            utils.save_clip_text_features(clip_model, text_tokens, text_save_name)
            del clip_model

        with torch.no_grad():
            text_features = torch.load(text_save_name, map_location="cpu").float()
            text_features /= torch.norm(text_features, dim=1, keepdim=True)

        clip_train_level = clip_img_train @ text_features.T
        clip_val_level   = clip_img_val   @ text_features.T

        highest   = torch.mean(torch.topk(clip_train_level, dim=0, k=5)[0], dim=0)
        clip_mask = highest > args.clip_cutoff
        if args.print:
            for i, c in enumerate(concepts):
                if not clip_mask[i]:
                    print(f"  [CLIP filter] dropping '{c}' (top5={highest[i]:.3f})")
        concepts_pre        = [concepts[i] for i in range(len(concepts)) if clip_mask[i]]
        clip_train_filtered = clip_train_level[:, clip_mask]
        clip_val_filtered   = clip_val_level[:,   clip_mask]
        print(f"    concepts after clip_cutoff filter : {len(concepts_pre)}")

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

        W_c = proj_layer.weight[interp_mask].detach().cpu()
        proj_layer_final = torch.nn.Linear(W_c.shape[1], W_c.shape[0], bias=False)
        proj_layer_final.load_state_dict({"weight": W_c})

        with torch.no_grad():
            train_acts = proj_layer_final(backbone_train.detach())
            val_acts   = proj_layer_final(backbone_val.detach())
            mean  = train_acts.mean(dim=0, keepdim=True)
            std   = train_acts.std(dim=0,  keepdim=True)
            std[std < 1e-8] = 1.0
            train_acts_norm = (train_acts - mean) / std
            val_acts_norm   = (val_acts   - mean) / std

        W_c_list.append(W_c)
        proj_means_list.append(mean)
        proj_stds_list.append(std)
        concept_lists.append(concepts_final)
        raw_acts_train.append(train_acts_norm)
        raw_acts_val.append(val_acts_norm)

        if level > 0 and parent_for[level] is not None:
            prev_idx = {c: i for i, c in enumerate(concept_lists[level - 1])}
            pidx = torch.LongTensor([
                prev_idx.get(parent_for[level].get(c, ""), 0)
                for c in concepts_final
            ])
            parent_idx_list[level] = pidx
            print(f"    parent_idx resolved: {len(concepts_final)} concepts "
                  f"→ {pidx.unique().numel()} unique parents in L{level-1}")

        del text_features, clip_train_level, clip_val_level
        del clip_train_filtered, clip_val_filtered

    # ---- Apply hierarchical gating -----------------------------------
    print("\n=== Applying hierarchical gating ===")
    gated_train = [raw_acts_train[0].clone()]
    gated_val   = [raw_acts_val[0].clone()]

    for k in range(1, args.n_levels):
        tr_raw = raw_acts_train[k].clone()
        v_raw  = raw_acts_val[k].clone()

        if parent_idx_list[k] is not None:
            parent_tr = gated_train[k - 1][:, parent_idx_list[k]]
            parent_v  = gated_val[k - 1][:,   parent_idx_list[k]]
            gate_tr   = torch.sigmoid(parent_tr)
            gate_v    = torch.sigmoid(parent_v)
        else:
            agg_tr  = gated_train[k - 1].mean(dim=1, keepdim=True)
            agg_v   = gated_val[k - 1].mean(dim=1,   keepdim=True)
            gate_tr = torch.sigmoid(agg_tr)
            gate_v  = torch.sigmoid(agg_v)

        gated_train.append(tr_raw * gate_tr)
        gated_val.append(  v_raw  * gate_v)
        print(f"    L{k}: {len(concept_lists[k])} concepts | mean gate: {gate_tr.mean().item():.3f}")

    print(f"    L0: {len(concept_lists[0])} concepts (ungated — used for family head)")

    # Activations for each head
    L0_train  = gated_train[0]                          # (N_train, n_L0)
    L0_val    = gated_val[0]                             # (N_val,   n_L0)
    all_train = torch.cat(gated_train, dim=1)            # (N_train, sum_k n_ck)
    all_val   = torch.cat(gated_val,   dim=1)            # (N_val,   sum_k n_ck)
    print(f"    L0 dim (family head input)  : {L0_train.shape[1]}")
    print(f"    All dims (species head input): {all_train.shape[1]}")

    # ---- Load targets ------------------------------------------------
    train_targets_species = torch.LongTensor(data_utils.get_targets_only(d_train))
    val_targets_species   = torch.LongTensor(data_utils.get_targets_only(d_val))

    # Family labels: map each species label → family label
    family_label_map = torch.LongTensor(species_to_family_label)
    train_targets_family = family_label_map[train_targets_species]
    val_targets_family   = family_label_map[val_targets_species]

    if args.head_training == "hierarchical":
        joint_output = _train_joint_hierarchical_heads(
            L0_train, all_train, train_targets_family, train_targets_species,
            L0_val, all_val, val_targets_family, val_targets_species,
            species_to_family_label, n_families, args,
        )
        W_g_family = joint_output["W_g_family"]
        b_g_family = joint_output["b_g_family"]
        W_g_species = joint_output["W_g_species"]
        b_g_species = joint_output["b_g_species"]
        fam_acc = joint_output["val_metrics"]["family_acc"]
        sp_acc = joint_output["val_metrics"]["species_acc"]
        head_metrics = {
            "mode": "hierarchical",
            "best_epoch": joint_output["best_epoch"],
            "train": joint_output["train_metrics"],
            "val": joint_output["val_metrics"],
        }
        print(f"  Family head val accuracy : {fam_acc:.2f}%  (over {n_families} families)")
        print(f"  Species head val accuracy : {sp_acc:.2f}%  (over {n_species} species)")
    else:
        # ---- Train FAMILY head (L0 only) ---------------------------------
        print("\n=== Training family head (L0 concepts → family) ===")

        family_linear = torch.nn.Linear(L0_train.shape[1], n_families).to(args.device)
        family_linear.weight.data.zero_()
        family_linear.bias.data.zero_()

        fam_train_ds   = IndexedTensorDataset(L0_train, train_targets_family)
        fam_val_ds     = TensorDataset(L0_val, val_targets_family)
        fam_train_dl   = DataLoader(fam_train_ds, batch_size=args.saga_batch_size, shuffle=True)
        fam_val_dl     = DataLoader(fam_val_ds,   batch_size=args.saga_batch_size, shuffle=False)

        fam_output = glm_saga(
            family_linear, fam_train_dl,
            args.step_size, args.n_iters, args.alpha,
            epsilon=1, k=1,
            val_loader=fam_val_dl, do_zero=False,
            metadata={"max_reg": {"nongrouped": args.lam_family}},
            n_ex=len(L0_train), n_classes=n_families,
        )
        W_g_family = fam_output["path"][0]["weight"]
        b_g_family = fam_output["path"][0]["bias"]

        with torch.no_grad():
            fam_preds  = (family_linear(L0_val.to(args.device))).argmax(dim=1).cpu()
            fam_acc    = (fam_preds == val_targets_family).float().mean().item() * 100
        print(f"  Family head val accuracy : {fam_acc:.2f}%  (over {n_families} families)")

        # ---- Train SPECIES head (all levels) -----------------------------
        print("\n=== Training species head (all concepts → species) ===")

        species_linear = torch.nn.Linear(all_train.shape[1], n_species).to(args.device)
        species_linear.weight.data.zero_()
        species_linear.bias.data.zero_()

        sp_train_ds  = IndexedTensorDataset(all_train, train_targets_species)
        sp_val_ds    = TensorDataset(all_val,  val_targets_species)
        sp_train_dl  = DataLoader(sp_train_ds, batch_size=args.saga_batch_size, shuffle=True)
        sp_val_dl    = DataLoader(sp_val_ds,   batch_size=args.saga_batch_size, shuffle=False)

        sp_output = glm_saga(
            species_linear, sp_train_dl,
            args.step_size, args.n_iters, args.alpha,
            epsilon=1, k=1,
            val_loader=sp_val_dl, do_zero=False,
            metadata={"max_reg": {"nongrouped": args.lam_species}},
            n_ex=len(all_train), n_classes=n_species,
        )
        W_g_species = sp_output["path"][0]["weight"]
        b_g_species = sp_output["path"][0]["bias"]

        with torch.no_grad():
            sp_preds = (species_linear(all_val.to(args.device))).argmax(dim=1).cpu()
            sp_acc   = (sp_preds == val_targets_species).float().mean().item() * 100
        print(f"  Species head val accuracy : {sp_acc:.2f}%  (over {n_species} species)")
        head_metrics = {
            "mode": "glm_saga",
            "family": {
                key: float(fam_output["path"][0][key]) for key in ("lam", "lr", "alpha", "time")
            },
            "species": {
                key: float(sp_output["path"][0][key]) for key in ("lam", "lr", "alpha", "time")
            },
        }

    # ---- Build and save model ----------------------------------------
    print("\n=== Saving HCBM_TaxoCUB ===")

    model = HCBM_TaxoCUB(
        backbone_name   = args.backbone,
        W_c_list        = W_c_list,
        W_g_species     = W_g_species,
        b_g_species     = b_g_species,
        W_g_family      = W_g_family,
        b_g_family      = b_g_family,
        proj_means      = proj_means_list,
        proj_stds       = proj_stds_list,
        device          = args.device,
        parent_idx_list = parent_idx_list,
        mode            = args.mode,
        threshold       = args.threshold,
    )
    model.concept_lists = concept_lists

    args_dict = vars(args).copy()
    args_dict["concept_set_paths"] = concept_set_paths
    args_dict["timestamp"]         = str(datetime.datetime.now())

    save_hcbm_taxo(model, args.save_dir, args_dict, concept_lists, family_names)

    # ---- Metrics report ----------------------------------------------
    metrics = {
        "val_accuracy_species" : sp_acc,
        "val_accuracy_family"  : fam_acc,
        "n_concepts_per_level" : [len(cl) for cl in concept_lists],
        "n_species"            : n_species,
        "n_families"           : n_families,
        "head_training"        : args.head_training,
        "head_metrics"         : head_metrics,
    }
    if args.head_training == "glm_saga":
        for key in ("lam", "lr", "alpha", "time"):
            metrics[f"species_{key}"] = head_metrics["species"][key]
            metrics[f"family_{key}"]  = head_metrics["family"][key]

    def _sparsity(W):
        Wt = W if isinstance(W, torch.Tensor) else torch.tensor(W)
        nnz   = (Wt.abs() > 1e-5).sum().item()
        total = Wt.numel()
        return {"non_zero": nnz, "total": total, "pct_nonzero": nnz / total}

    metrics["sparsity_species"] = _sparsity(W_g_species)
    metrics["sparsity_family"]  = _sparsity(W_g_family)

    with open(os.path.join(args.save_dir, "metrics.txt"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  Val accuracy — species : {sp_acc:.2f}%")
    print(f"  Val accuracy — family  : {fam_acc:.2f}%")
    print(f"\nModel saved to: {args.save_dir}")
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parser.parse_args()
    train_taxo_cub_and_save(args)
