"""
hcbm_taxo_cub.py — Hierarchical LF-CBM with taxonomic dual-head prediction for CUB.

Architecture
------------
This model is CUB-specific.  Concept levels follow the taxonomic order of birds:

  L0 concepts  —  broad, family/order-level visual properties
                  (e.g. "has webbed feet", "is a seabird", "long legs")
  L1 concepts  —  species-level discriminative visual properties
                  (gated by their specific L0 parent concept)

Two prediction heads are learned on top of the concept bottleneck:

  head_family  : Linear(n_L0,               n_families)
                 Uses ONLY L0 activations → predicts bird family/genus
                 (70 families derived from the CUB-200 class names)

  head_species : Linear(n_L0 + n_L1 + …,   n_species)
                 Uses ALL concept levels concatenated → predicts the
                 fine-grained CUB-200 species

Gating (same as HCBM):
  L0 activations are ungated.
  L1_i = raw_L1_i  ×  sigmoid(L0[parent_idx_L1[i]])

Forward output:
  logits_species : (B, 200)
  logits_family  : (B, 70)
  gated_acts     : list[Tensor]  — one per concept level
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class HCBM_TaxoCUB(nn.Module):
    """
    CUB Taxonomic HCBM: dual-head hierarchical concept bottleneck model.

    Parameters
    ----------
    backbone_name : str
        Backbone identifier (passed to ``data_utils.get_target_model``).
    W_c_list : list[Tensor]
        Projection weights per level, each of shape (n_concepts_k, backbone_dim).
        All levels project from backbone features (not from previous concepts).
    W_g_species : Tensor  (n_species, n_all_concepts)
        Species-head weights.  n_all_concepts = sum_k n_concepts_k.
    b_g_species : Tensor  (n_species,)
    W_g_family  : Tensor  (n_families, n_concepts_0)
        Family-head weights.  Uses ONLY L0 concept activations.
    b_g_family  : Tensor  (n_families,)
    proj_means : list[Tensor]  (1, n_concepts_k) per level
    proj_stds  : list[Tensor]  (1, n_concepts_k) per level
    parent_idx_list : list[LongTensor | None]
        parent_idx_list[0] = None  (L0 has no parents)
        parent_idx_list[k] = LongTensor (n_concepts_k,) → index into level k-1
    device : str
    mode : {"multiplicative"}  — gating mode (only multiplicative supported)
    threshold : float          — used only in masking mode (reserved)
    """

    def __init__(
        self,
        backbone_name: str,
        W_c_list: list,
        W_g_species: torch.Tensor,
        b_g_species: torch.Tensor,
        W_g_family:  torch.Tensor,
        b_g_family:  torch.Tensor,
        proj_means:  list,
        proj_stds:   list,
        device: str = "cuda",
        parent_idx_list: list = None,
        mode: str = "multiplicative",
        threshold: float = 0.0,
    ):
        super().__init__()

        model, _ = data_utils.get_target_model(backbone_name, device)
        if "clip" in backbone_name:
            self.backbone = model
        elif "cub" in backbone_name:
            self.backbone = lambda x: model.features(x)
        else:
            self.backbone = nn.Sequential(*list(model.children())[:-1])

        self.n_levels  = len(W_c_list)
        self.mode      = mode
        self.threshold = threshold

        # Per-concept parent indices (same as HCBM_model)
        if parent_idx_list is None:
            self.parent_idx = [None] * self.n_levels
        else:
            self.parent_idx = [
                (p.to(device) if p is not None else None)
                for p in parent_idx_list
            ]

        # One projection layer per concept level (backbone_dim → n_concepts_k)
        self.proj_layers = nn.ModuleList()
        for W_c in W_c_list:
            layer = nn.Linear(W_c.shape[1], W_c.shape[0], bias=False).to(device)
            layer.load_state_dict({"weight": W_c})
            self.proj_layers.append(layer)

        # Per-level normalisation stats (frozen)
        self.proj_means = [m.to(device) for m in proj_means]
        self.proj_stds  = [s.to(device) for s in proj_stds]

        # Species head: all concept levels concatenated → n_species
        self.head_species = nn.Linear(W_g_species.shape[1], W_g_species.shape[0]).to(device)
        self.head_species.load_state_dict({"weight": W_g_species, "bias": b_g_species})

        # Family head: L0 concepts ONLY → n_families
        self.head_family = nn.Linear(W_g_family.shape[1], W_g_family.shape[0]).to(device)
        self.head_family.load_state_dict({"weight": W_g_family, "bias": b_g_family})

        # Human-readable concept lists per level — populated after training
        self.concept_lists = None  # list[list[str]]

    # ------------------------------------------------------------------
    def _compute_gated_acts(self, feats: torch.Tensor) -> list:
        """
        Compute hierarchically-gated concept activations for all levels.

        Parameters
        ----------
        feats : Tensor (B, backbone_dim) — already flattened backbone features

        Returns
        -------
        gated_acts : list[Tensor]
            gated_acts[0] : (B, n_L0) — ungated
            gated_acts[k] : (B, n_Lk) — gated by parent activations at level k-1
        """
        gated_acts = []

        for k, proj_layer in enumerate(self.proj_layers):
            raw  = proj_layer(feats)                               # (B, n_ck)
            norm = (raw - self.proj_means[k]) / self.proj_stds[k]

            if k > 0 and self.parent_idx[k] is not None:
                # Per-concept gating
                parent_acts = gated_acts[k - 1][:, self.parent_idx[k]]  # (B, n_ck)
                norm = norm * torch.sigmoid(parent_acts)
            elif k > 0:
                # Fallback: mean-level gate
                agg  = gated_acts[k - 1].mean(dim=1, keepdim=True)
                norm = norm * torch.sigmoid(agg)

            gated_acts.append(norm)

        return gated_acts

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor (B, C, H, W)  — raw images

        Returns
        -------
        logits_species : Tensor (B, n_species)   — fine-grained species logits
        logits_family  : Tensor (B, n_families)  — coarse family/genus logits
        gated_acts     : list[Tensor]             — per-level concept activations
        """
        feats = self.backbone(x)
        feats = torch.flatten(feats, 1)          # (B, backbone_dim)

        gated_acts = self._compute_gated_acts(feats)

        # Family prediction uses ONLY L0 concept activations
        logits_family = self.head_family(gated_acts[0])

        # Species prediction uses ALL concept levels concatenated
        all_acts      = torch.cat(gated_acts, dim=1)   # (B, sum_k n_ck)
        logits_species = self.head_species(all_acts)

        return logits_species, logits_family, gated_acts

    # ------------------------------------------------------------------
    def classify_species(self, all_acts: torch.Tensor) -> torch.Tensor:
        """Apply the species head to pre-concatenated concept activations."""
        return self.head_species(all_acts)

    def classify_family(self, acts_L0: torch.Tensor) -> torch.Tensor:
        """Apply the family head to L0 concept activations."""
        return self.head_family(acts_L0)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_hcbm_taxo(model: HCBM_TaxoCUB, save_dir: str, args_dict: dict,
                   concept_lists: list, family_names: list) -> None:
    """
    Save all HCBM_TaxoCUB artefacts to *save_dir*.

    Files written
    -------------
    args.txt
    n_levels.txt
    W_c_<k>.pt, proj_mean_<k>.pt, proj_std_<k>.pt, parent_idx_<k>.pt
    concepts_<k>.txt
    W_g_species.pt, b_g_species.pt
    W_g_family.pt,  b_g_family.pt
    family_names.txt
    """
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "args.txt"), "w") as f:
        json.dump(args_dict, f, indent=2)

    with open(os.path.join(save_dir, "n_levels.txt"), "w") as f:
        f.write(str(model.n_levels))

    for k in range(model.n_levels):
        torch.save(model.proj_layers[k].weight.detach().cpu(),
                   os.path.join(save_dir, f"W_c_{k}.pt"))
        torch.save(model.proj_means[k].cpu(),
                   os.path.join(save_dir, f"proj_mean_{k}.pt"))
        torch.save(model.proj_stds[k].cpu(),
                   os.path.join(save_dir, f"proj_std_{k}.pt"))
        with open(os.path.join(save_dir, f"concepts_{k}.txt"), "w") as f:
            f.write("\n".join(concept_lists[k]))
        if model.parent_idx[k] is not None:
            torch.save(model.parent_idx[k].cpu(),
                       os.path.join(save_dir, f"parent_idx_{k}.pt"))

    torch.save(model.head_species.weight.detach().cpu(),
               os.path.join(save_dir, "W_g_species.pt"))
    torch.save(model.head_species.bias.detach().cpu(),
               os.path.join(save_dir, "b_g_species.pt"))

    torch.save(model.head_family.weight.detach().cpu(),
               os.path.join(save_dir, "W_g_family.pt"))
    torch.save(model.head_family.bias.detach().cpu(),
               os.path.join(save_dir, "b_g_family.pt"))

    with open(os.path.join(save_dir, "family_names.txt"), "w") as f:
        f.write("\n".join(family_names))


def load_hcbm_taxo(load_dir: str, device: str) -> HCBM_TaxoCUB:
    """Load and return an HCBM_TaxoCUB from *load_dir*."""
    with open(os.path.join(load_dir, "args.txt")) as f:
        saved_args = json.load(f)

    with open(os.path.join(load_dir, "n_levels.txt")) as f:
        n_levels = int(f.read().strip())

    W_c_list, proj_means, proj_stds, concept_lists, parent_idx_list = [], [], [], [], []
    for k in range(n_levels):
        W_c_list.append(torch.load(os.path.join(load_dir, f"W_c_{k}.pt"),
                                   map_location=device))
        proj_means.append(torch.load(os.path.join(load_dir, f"proj_mean_{k}.pt"),
                                     map_location=device))
        proj_stds.append(torch.load(os.path.join(load_dir, f"proj_std_{k}.pt"),
                                    map_location=device))
        with open(os.path.join(load_dir, f"concepts_{k}.txt")) as f:
            concept_lists.append(f.read().split("\n"))
        pidx_path = os.path.join(load_dir, f"parent_idx_{k}.pt")
        parent_idx_list.append(
            torch.load(pidx_path, map_location=device)
            if os.path.exists(pidx_path) else None
        )

    W_g_species = torch.load(os.path.join(load_dir, "W_g_species.pt"), map_location=device)
    b_g_species = torch.load(os.path.join(load_dir, "b_g_species.pt"), map_location=device)
    W_g_family  = torch.load(os.path.join(load_dir, "W_g_family.pt"),  map_location=device)
    b_g_family  = torch.load(os.path.join(load_dir, "b_g_family.pt"),  map_location=device)

    with open(os.path.join(load_dir, "family_names.txt")) as f:
        family_names = f.read().split("\n")

    model = HCBM_TaxoCUB(
        backbone_name   = saved_args["backbone"],
        W_c_list        = W_c_list,
        W_g_species     = W_g_species,
        b_g_species     = b_g_species,
        W_g_family      = W_g_family,
        b_g_family      = b_g_family,
        proj_means      = proj_means,
        proj_stds       = proj_stds,
        device          = device,
        parent_idx_list = parent_idx_list,
        mode            = saved_args.get("mode", "multiplicative"),
        threshold       = saved_args.get("threshold", 0.0),
    )
    model.concept_lists = concept_lists
    return model, family_names
