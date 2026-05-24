"""
Hierarchical LF-CBM (HCBM)
===========================

Architecture
------------
All concept levels branch **independently** from the same backbone features.
Each finer concept is gated by the activation of its **specific named parent**
in the level above, not by an aggregate of the whole level:

    Image ──► Backbone ──► features  (d,)
                               │
                    ┌──────────┼──────────┐
                    │          │          │
                   W_c_0     W_c_1     W_c_2   (all map from backbone_dim d)
                    │          │          │
                  acts_0    acts_1_raw acts_2_raw
                    │          │          │
                  (no gate) ×gate_1   ×gate_2
                               ↑          ↑
                   parent_idx[1] maps each L1   parent_idx[2] maps each L2
                   concept to its L0 parent:    concept to its L1 parent:
                   gate_1_i = σ(acts_0[parent_idx[1][i]])
                   gate_2_i = σ(gated_1[parent_idx[2][i]])
                    │          │          │
                    └──────────┴──────────┘
                                │
                     [acts_0 ‖ acts_1 ‖ acts_2]  (concatenated)
                                │
                               W_g
                                │
                             logits

Parent-concept gating (the tractor/Ferrari example)
---------------------------------------------------
Consider L1 concept "low stance" with parent L0 concept "has wheels".
For an image that doesn't have wheels (e.g. a fish):
  acts_0["has wheels"] ≈ -1  →  sigmoid(−1) ≈ 0.27
  acts_1["low stance"] is multiplied by 0.27 → effectively suppressed

Conversely, L2 concept "prancing horse badge" (parent: L1 "aerodynamic body")
is suppressed when viewing a tractor because "aerodynamic body" is low,
even though "has wheels" (another L0 concept) is high.

Key properties
--------------
* Each concept's gate is determined solely by its immediate parent concept.
* parent_idx[k] : LongTensor of shape (n_concepts_k,) with indices into
  level k-1 concepts. Built by process_concepts_hcbm.py.
* At inference time only weight matrices + parent_idx are needed.
"""

import os
import json
import torch
import torch.nn.functional as F
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_utils


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class HCBM_model(torch.nn.Module):
    """
    Hierarchical LF-CBM with multiplicative or masking hierarchical gating.

    Parameters
    ----------
    backbone_name : str
        Backbone identifier (same as ``data_utils.get_target_model``).
    W_c_list : list[Tensor]
        Projection weight for each level, shape (n_concepts_k, backbone_dim).
        **All levels map from backbone features**, not from previous concepts.
    W_g : Tensor  (n_classes, sum_k n_concepts_k)
        Final sparse linear classifier weights.
    b_g : Tensor  (n_classes,)
        Classifier bias.
    proj_means : list[Tensor]  (1, n_concepts_k) per level
    proj_stds  : list[Tensor]  (1, n_concepts_k) per level
    parent_idx_list : list[LongTensor | None]
        parent_idx_list[0] = None  (L0 has no parents)
        parent_idx_list[k] = LongTensor of shape (n_concepts_k,) with indices
            into level k-1 concept activations.  Built by process_concepts_hcbm.py.
        If None or not provided, falls back to mean-level gating (legacy).
    mode : {"multiplicative"}
        Reserved; currently only multiplicative (sigmoid) gating is used.
    """

    def __init__(self, backbone_name, W_c_list, W_g, b_g,
                 proj_means, proj_stds, device="cuda",
                 parent_idx_list=None, mode="multiplicative", threshold=0.0,
                 semantic_mask=None):
        super().__init__()

        model, _ = data_utils.get_target_model(backbone_name, device)
        if "clip" in backbone_name:
            self.backbone = model
        elif "cub" in backbone_name:
            self.backbone = lambda x: model.features(x)
        else:
            self.backbone = torch.nn.Sequential(*list(model.children())[:-1])

        self.n_levels  = len(W_c_list)
        self.mode      = mode
        self.threshold = threshold

        # Per-concept parent indices: parent_idx[k] is a LongTensor of shape
        # (n_concepts_k,) with indices into level k-1 activations.
        # parent_idx[0] is None (L0 has no parents).
        if parent_idx_list is None:
            self.parent_idx = [None] * self.n_levels
        else:
            self.parent_idx = [
                (p.to(device) if p is not None else None)
                for p in parent_idx_list
            ]

        # One linear layer per concept level (no bias – mirrors original CBM)
        self.proj_layers = torch.nn.ModuleList()
        for W_c in W_c_list:
            layer = torch.nn.Linear(W_c.shape[1], W_c.shape[0], bias=False).to(device)
            layer.load_state_dict({"weight": W_c})
            self.proj_layers.append(layer)

        # Per-level normalisation stats (non-trainable)
        self.proj_means = [m.to(device) for m in proj_means]
        self.proj_stds  = [s.to(device) for s in proj_stds]

        # Final sparse classifier on concatenated concept activations
        self.final = torch.nn.Linear(W_g.shape[1], W_g.shape[0]).to(device)
        self.final.load_state_dict({"weight": W_g, "bias": b_g})

        # Static semantic mask: shape (n_classes, n_concepts).
        # When set, the forward pass computes logits as
        #   F.linear(acts, W_g * mask, bias)
        # so that class c can only receive signal from its own hierarchy concepts.
        if semantic_mask is not None:
            expected = (W_g.shape[0], W_g.shape[1])
            actual   = tuple(semantic_mask.shape)
            if actual != expected:
                import warnings
                warnings.warn(
                    f"semantic_mask shape {actual} does not match W_g shape {expected} "
                    f"(difference of {actual[1] - expected[1]} concept columns). "
                    "The mask has been discarded — retrain with --taxonomy_json to rebuild it.",
                    UserWarning,
                    stacklevel=2,
                )
                self.semantic_mask = None
            else:
                self.register_buffer("semantic_mask", semantic_mask.float().to(device))
        else:
            self.semantic_mask = None

        # Human-readable concept lists per level — set after training
        self.concept_lists = None  # list[list[str]]

    # ------------------------------------------------------------------
    def forward(self, x):
        """
        Parameters
        ----------
        x : Tensor  (B, C, H, W)  — raw images

        Returns
        -------
        logits       : Tensor  (B, n_classes)
        gated_acts   : list[Tensor]  length n_levels
            Hierarchically-gated concept activations at each level,
            shapes [(B, n_concepts_0), (B, n_concepts_1), ...].
            Level 0 is ungated.
            Level k: gated_acts[k][b,i] = norm[b,i] * sigmoid(gated_acts[k-1][b, parent_idx[k][i]])
        """
        feats = self.backbone(x)
        feats = torch.flatten(feats, 1)  # (B, d)

        gated_acts = []

        for k, proj_layer in enumerate(self.proj_layers):
            raw  = proj_layer(feats)                          # (B, n_ck)
            norm = (raw - self.proj_means[k]) / self.proj_stds[k]

            if k > 0 and self.parent_idx[k] is not None:
                # Per-concept gating: each concept i gets the activation of
                # its specific parent concept at level k-1.
                parent_acts = gated_acts[k - 1][:, self.parent_idx[k]]  # (B, n_ck)
                norm = norm * torch.sigmoid(parent_acts)
            elif k > 0:
                # Fallback (legacy, no parent index): mean-level gate
                agg  = gated_acts[k - 1].mean(dim=1, keepdim=True)
                norm = norm * torch.sigmoid(agg)

            gated_acts.append(norm)

        all_acts = torch.cat(gated_acts, dim=1)  # (B, sum_k n_ck)

        return self.classify(all_acts), gated_acts

    # ------------------------------------------------------------------
    def classify(self, all_acts):
        """
        Apply the final linear classifier to pre-computed (concatenated)
        concept activations, respecting the semantic mask when active.

        Use this instead of ``self.final(all_acts)`` whenever you want the
        masked weights — e.g. in evaluation loops that work on cached
        activations and therefore bypass ``forward()``.
        """
        if self.semantic_mask is not None:
            masked_W = self.final.weight * self.semantic_mask
            return F.linear(all_acts, masked_W, self.final.bias)
        return self.final(all_acts)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_hcbm(model, save_dir, args_dict, concept_lists):
    """
    Save all HCBM artefacts to *save_dir*.

    Files written
    -------------
    args.txt
    n_levels.txt
    W_c_<k>.pt, proj_mean_<k>.pt, proj_std_<k>.pt   for k = 0…n_levels-1
    concepts_<k>.txt                                  for k = 0…n_levels-1
    W_g.pt, b_g.pt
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

    torch.save(model.final.weight.detach().cpu(), os.path.join(save_dir, "W_g.pt"))
    torch.save(model.final.bias.detach().cpu(),   os.path.join(save_dir, "b_g.pt"))

    if model.semantic_mask is not None:
        torch.save(model.semantic_mask.cpu(), os.path.join(save_dir, "semantic_mask.pt"))


def load_hcbm(load_dir, device):
    """Load and return an HCBM_model from *load_dir*."""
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
        if os.path.exists(pidx_path):
            parent_idx_list.append(torch.load(pidx_path, map_location=device))
        else:
            parent_idx_list.append(None)

    W_g = torch.load(os.path.join(load_dir, "W_g.pt"), map_location=device)
    b_g = torch.load(os.path.join(load_dir, "b_g.pt"), map_location=device)

    mask_path = os.path.join(load_dir, "semantic_mask.pt")
    semantic_mask = (
        torch.load(mask_path, map_location=device)
        if os.path.exists(mask_path) else None
    )

    model = HCBM_model(
        backbone_name   = saved_args["backbone"],
        W_c_list        = W_c_list,
        W_g             = W_g,
        b_g             = b_g,
        proj_means      = proj_means,
        proj_stds       = proj_stds,
        device          = device,
        parent_idx_list = parent_idx_list,
        mode            = saved_args.get("mode", "multiplicative"),
        threshold       = saved_args.get("threshold", 0.0),
        semantic_mask   = semantic_mask,
    )
    model.concept_lists = concept_lists
    return model
