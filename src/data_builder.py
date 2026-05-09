"""
data_builder.py — Construction du dataset SFT au format JSONL.
Source : tp-rl2.ipynb

Le format cible enseigne au modèle QUAND chercher sur le web :
  { "prompt": "...", "completion": "<THOUGHT>...<ACTION>google_search: '...'</ACTION>" }
"""
import json
import logging
from pathlib import Path
from typing import List, Dict

from src.utils import get_logger

logger = get_logger(__name__)

# ── Dataset par défaut ────────────────────────────────────────────────────────
DEFAULT_DATASET: List[Dict[str, str]] = [
    # Cas 1 : Besoin de recherche (infos temps-réel)
    {
        "prompt": "Qui a gagné le match de foot hier ?",
        "completion": (
            "<THOUGHT>Je n'ai pas accès aux résultats en temps réel.</THOUGHT>"
            "<ACTION>google_search: 'résultat foot hier'</ACTION>"
        ),
    },
    {
        "prompt": "Quelle est la météo à Cotonou ?",
        "completion": (
            "<THOUGHT>Ma base de connaissance est ancienne.</THOUGHT>"
            "<ACTION>google_search: 'météo Cotonou aujourd\\'hui'</ACTION>"
        ),
    },
    {
        "prompt": "Quel est le cours actuel du Bitcoin ?",
        "completion": (
            "<THOUGHT>Les prix changent en permanence, je dois vérifier.</THOUGHT>"
            "<ACTION>google_search: 'prix Bitcoin maintenant'</ACTION>"
        ),
    },
    # Cas 2 : Connaissance statique — pas besoin de recherche
    {
        "prompt": "Quelle est la capitale du Bénin ?",
        "completion": "La capitale officielle du Bénin est Porto-Novo.",
    },
    {
        "prompt": "Explique la loi de Newton.",
        "completion": (
            "La première loi de Newton (inertie) stipule qu'un corps au repos "
            "reste au repos et qu'un corps en mouvement reste en mouvement uniforme "
            "rectiligne, sauf si une force extérieure agit sur lui."
        ),
    },
    {
        "prompt": "Qu'est-ce que la photosynthèse ?",
        "completion": (
            "La photosynthèse est le processus par lequel les plantes convertissent "
            "la lumière solaire, le CO₂ et l'eau en glucose et en oxygène, "
            "grâce à la chlorophylle."
        ),
    },
]


def build_dataset(
    entries: List[Dict[str, str]] | None = None,
    output_path: str = "data/sft_google_data.jsonl",
) -> str:
    """
    Construit et sauvegarde un dataset SFT au format JSONL.

    Args:
        entries: Liste de dicts ``{prompt, completion}``. Si None, utilise le dataset par défaut.
        output_path: Chemin de sortie du fichier JSONL.

    Returns:
        Chemin absolu du fichier créé.
    """
    entries = entries or DEFAULT_DATASET
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in entries:
            json.dump(entry, f, ensure_ascii=False)
            f.write("\n")

    logger.info("✅ Dataset SFT créé → %s (%d exemples)", output_path, len(entries))
    return str(Path(output_path).resolve())


def preview_dataset(path: str = "data/sft_google_data.jsonl", n: int = 3) -> None:
    """Affiche les n premiers exemples du dataset formatés."""
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            entry = json.loads(line)
            print(f"\n{'─'*50}")
            print(f"### Instruction:\n{entry['prompt']}")
            print(f"\n### Response:\n{entry['completion']}")
    print(f"\n{'─'*50}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Construit le dataset SFT")
    parser.add_argument("--output", default="data/sft_google_data.jsonl")
    parser.add_argument("--preview", action="store_true", help="Affiche les 3 premiers exemples")
    args = parser.parse_args()

    path = build_dataset(output_path=args.output)
    if args.preview:
        preview_dataset(path)
