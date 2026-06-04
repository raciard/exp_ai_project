"""
cub_taxonomy.py — Derive bird family/genus groupings from CUB-200 class names.

Approach
--------
The last word of each CUB-200 species name is used as the family label.
Example:
  "Black footed Albatross"  →  family "Albatross"
  "Groove billed Ani"       →  family "Ani"
  "Crested Auklet"          →  family "Auklet"

Generated files (written to the same directory as this script):
  cub_families.txt           — one family name per line, sorted alphabetically
  cub_species_to_family.json — {species_name: {"family": str, "family_idx": int}}
  cub_family_labels.txt      — one integer family_index per species,
                               aligned line-by-line with cub_classes.txt

Usage
-----
  python data/cub_taxonomy.py
"""

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))

CUB_CLASSES_FILE = os.path.join(_HERE, "cub_classes.txt")
OUT_FAMILIES     = os.path.join(_HERE, "cub_families.txt")
OUT_MAP          = os.path.join(_HERE, "cub_species_to_family.json")
OUT_LABELS       = os.path.join(_HERE, "cub_family_labels.txt")


def extract_family(species_name: str) -> str:
    """Return the family label for a CUB-200 species name.

    Strategy: last token of the common name.
      "Ruby throated Hummingbird" → "Hummingbird"
      "Geococcyx"                 → "Geococcyx"   (roadrunner, already a genus)
      "Sayornis"                  → "Sayornis"    (phoebe, already a genus)
    """
    return species_name.strip().split()[-1]


def build_taxonomy(species_list: list[str]) -> dict:
    """Return a dict mapping each species name to its family name and index."""
    families = sorted({extract_family(s) for s in species_list})
    family_to_idx = {fam: i for i, fam in enumerate(families)}
    return {
        s: {"family": extract_family(s), "family_idx": family_to_idx[extract_family(s)]}
        for s in species_list
    }


def main():
    with open(CUB_CLASSES_FILE) as f:
        species = [s.strip() for s in f.read().splitlines() if s.strip()]

    taxonomy = build_taxonomy(species)

    families = sorted({v["family"] for v in taxonomy.values()})
    family_to_idx = {fam: i for i, fam in enumerate(families)}

    # ---- cub_families.txt -------------------------------------------
    with open(OUT_FAMILIES, "w") as f:
        f.write("\n".join(families))
    print(f"Wrote {len(families)} families → {OUT_FAMILIES}")

    # ---- cub_species_to_family.json ---------------------------------
    with open(OUT_MAP, "w") as f:
        json.dump(taxonomy, f, indent=2)
    print(f"Wrote species→family map → {OUT_MAP}")

    # ---- cub_family_labels.txt (integer label per species) ----------
    labels = [taxonomy[s]["family_idx"] for s in species]
    with open(OUT_LABELS, "w") as f:
        f.write("\n".join(str(l) for l in labels))
    print(f"Wrote {len(labels)} family labels → {OUT_LABELS}")

    # ---- Summary ----------------------------------------------------
    print(f"\nTotal species : {len(species)}")
    print(f"Total families: {len(families)}\n")
    print(f"{'Family':<30}  members")
    print("-" * 50)
    for fam in families:
        members = [s for s in species if extract_family(s) == fam]
        print(f"  {fam:<28}  {len(members):>3}  {', '.join(members[:3])}{'...' if len(members) > 3 else ''}")


if __name__ == "__main__":
    main()
