"""
rl_value_iteration.py — Itération de la valeur (Bellman) sur données météo simulées.
Source : tp-rl3.ipynb

Problème : Chaque matin, faut-il SORTIR ou RESTER selon la météo ?
États : {PLUIE, SOLEIL}. L'agent apprend la politique optimale via RL tabulaire.
"""
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
STATES = ["pluie", "soleil"]
ACTIONS = ["sortir", "rester"]

# Récompenses [action_sortir, action_rester] pour chaque état
DEFAULT_REWARDS = np.array([
    [-20.0, 0.0],  # État PLUIE  : sortir sous la pluie punit, rester est neutre
    [ 10.0, 0.0],  # État SOLEIL : sortir au soleil récompense, rester est neutre
])

DEFAULT_GAMMA = 0.9
DEFAULT_ITERATIONS = 100


def build_transition_matrix(csv_path: str, col: str = "meteo") -> np.ndarray:
    """
    Calcule la matrice de transition P[s, s'] depuis un fichier CSV météo.

    Args:
        csv_path: Chemin du CSV avec une colonne météo (valeurs : 'pluie' / 'soleil').
        col: Nom de la colonne météo.

    Returns:
        Matrice numpy (2, 2) — lignes = état actuel, colonnes = état suivant.
        Ordre alphabétique : [pluie, soleil].
    """
    if not Path(csv_path).exists():
        logger.warning("Fichier introuvable : %s — Simulation d'une matrice 50/50.", csv_path)
        return np.array([[0.5, 0.5], [0.5, 0.5]])

    df = pd.read_csv(csv_path)
    df[col] = df[col].str.strip().str.lower()
    transitions = pd.crosstab(df[col], df[col].shift(-1), normalize="index")
    logger.info("Matrice de transition :\n%s", transitions)
    return transitions.values  # Shape (2, 2)


def value_iteration(
    P: np.ndarray,
    rewards: np.ndarray = DEFAULT_REWARDS,
    gamma: float = DEFAULT_GAMMA,
    n_iter: int = DEFAULT_ITERATIONS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Algorithme d'itération de la valeur (Bellman).

    V*(s) = max_a [ R(s, a) + γ · Σ P(s'|s) · V*(s') ]

    Args:
        P: Matrice de transition (n_states × n_states).
        rewards: Matrice des récompenses (n_states × n_actions).
        gamma: Facteur d'actualisation (0 = myope, 1 = prévoyant).
        n_iter: Nombre d'itérations.

    Returns:
        Tuple (V, policy) où V est le vecteur de valeur et policy le vecteur de politique.
    """
    n_states = P.shape[0]
    V = np.zeros(n_states)

    for _ in range(n_iter):
        V_new = np.zeros(n_states)
        for s in range(n_states):
            # Valeur de chaque action
            q_values = [
                rewards[s, a] + gamma * np.dot(P[s], V)
                for a in range(len(ACTIONS))
            ]
            V_new[s] = max(q_values)
        V = V_new

    # Politique greedy finale
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        q_values = [rewards[s, a] + gamma * np.dot(P[s], V) for a in range(len(ACTIONS))]
        policy[s] = int(np.argmax(q_values))

    return V, policy


def print_results(V: np.ndarray, policy: np.ndarray) -> None:
    """Affiche les valeurs d'état et la politique optimale."""
    print("\n" + "═" * 45)
    print("  RÉSULTATS DE L'ITÉRATION DE LA VALEUR")
    print("═" * 45)
    for i, state in enumerate(STATES):
        action = ACTIONS[policy[i]]
        print(f"  {state.upper():8} | Valeur : {V[i]:7.2f} | Action optimale : {action}")
    print("═" * 45)


def run(
    csv_path: str = "data/meteo_2025_simulee.csv",
    gamma: float = DEFAULT_GAMMA,
    n_iter: int = DEFAULT_ITERATIONS,
) -> Dict[str, float]:
    """
    Point d'entrée principal.

    Args:
        csv_path: Chemin du CSV météo.
        gamma: Facteur d'actualisation.
        n_iter: Nombre d'itérations Bellman.

    Returns:
        Dict {state: valeur_optimale}.
    """
    P = build_transition_matrix(csv_path)
    V, policy = value_iteration(P, gamma=gamma, n_iter=n_iter)
    print_results(V, policy)
    return {state: float(V[i]) for i, state in enumerate(STATES)}


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Value Iteration sur données météo")
    parser.add_argument("--csv", default="data/meteo_2025_simulee.csv")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--iter", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args()

    run(csv_path=args.csv, gamma=args.gamma, n_iter=args.iter)
