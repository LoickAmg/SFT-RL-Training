"""
reward_model.py — Reward Model via LM Studio (API locale OpenAI-compatible).
Source : tp-rl1.ipynb + SFT_Training___Scoring.ipynb

Si LM Studio n'est pas lancé, bascule automatiquement sur un scorer heuristique de secours.
"""
import logging
import re
from typing import List, Optional
import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY  = "lm-studio"
LM_STUDIO_MODEL    = "local-model"


# ══════════════════════════════════════════════════════════════════════════════
# Scorer via LM Studio
# ══════════════════════════════════════════════════════════════════════════════

class LMStudioScorer:
    """
    Utilise un modèle local chargé dans LM Studio comme Reward Model.

    Args:
        base_url: URL de l'API LM Studio.
        api_key: Clé API (ignorée par LM Studio, mais requise par openai SDK).
        model: Nom du modèle (ignoré par LM Studio, qui utilise le modèle chargé).
    """

    def __init__(
        self,
        base_url: str = LM_STUDIO_BASE_URL,
        api_key: str = LM_STUDIO_API_KEY,
        model: str = LM_STUDIO_MODEL,
    ):
        try:
            from openai import OpenAI
            self._client = OpenAI(base_url=base_url, api_key=api_key)
            self._model = model
            self._available = self._check_availability()
        except ImportError:
            logger.warning("openai SDK non installé. Utilisation du scorer heuristique.")
            self._available = False

    def _check_availability(self) -> bool:
        """Vérifie si LM Studio est accessible."""
        try:
            self._client.models.list()
            logger.info("✅ LM Studio disponible sur %s", LM_STUDIO_BASE_URL)
            return True
        except Exception as e:
            logger.warning("⚠️  LM Studio non accessible : %s — Fallback heuristique activé.", e)
            return False

    def score(self, question: str, response: str) -> float:
        """
        Note la pertinence d'une réponse via LM Studio.

        Args:
            question: Question posée.
            response: Réponse à évaluer.

        Returns:
            Score entre 0.0 et 10.0.
        """
        if not self._available:
            return HeuristicScorer.score(question, response)

        prompt = (
            f"Tu es un examinateur expert.\n"
            f"Question : {question}\n"
            f"Réponse à noter : {response}\n"
            f"Donne une note de 0 à 10 sur la pertinence de la réponse. "
            f"Réponds UNIQUEMENT avec le chiffre."
        )
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            raw = completion.choices[0].message.content.strip()
            return float(re.search(r"\d+\.?\d*", raw).group())
        except Exception as e:
            logger.error("Erreur scoring LM Studio : %s — Fallback.", e)
            return HeuristicScorer.score(question, response)

    def score_llm_output(self, text: str) -> str:
        """Interface simplifiée : note un texte libre."""
        prompt = f"Note la pertinence de cette réponse de 0 à 10 : {text}"
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[LM Studio indisponible : {e}]"


# ══════════════════════════════════════════════════════════════════════════════
# Scorer heuristique (fallback sans serveur local)
# ══════════════════════════════════════════════════════════════════════════════

class HeuristicScorer:
    """Scorer de secours basé sur des heuristiques simples."""

    @staticmethod
    def score(question: str, response: str) -> float:
        """
        Score heuristique : pénalise les réponses courtes ou hors-sujet.

        Returns:
            Score entre 0.0 et 10.0.
        """
        words = response.strip().split()
        length_score = min(len(words) / 20, 1.0) * 5  # Max 5 pts pour la longueur
        # Bonus si la réponse contient des mots-clés de la question
        q_words = set(question.lower().split())
        r_words = set(response.lower().split())
        overlap = len(q_words & r_words) / max(len(q_words), 1)
        relevance_score = overlap * 5  # Max 5 pts pour la pertinence
        return round(length_score + relevance_score, 2)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline de scoring complet
# ══════════════════════════════════════════════════════════════════════════════

def score_dataframe(
    df: pd.DataFrame,
    question_col: str = "question",
    response_col: str = "reponse",
    score_col: str = "reward",
    scorer: Optional[LMStudioScorer] = None,
) -> pd.DataFrame:
    """
    Applique le scoring sur tout un DataFrame.

    Args:
        df: DataFrame avec colonnes question + réponse.
        question_col: Nom de la colonne question.
        response_col: Nom de la colonne réponse.
        score_col: Nom de la colonne de score en sortie.
        scorer: Instance LMStudioScorer (créée automatiquement si None).

    Returns:
        DataFrame avec la colonne score ajoutée.
    """
    scorer = scorer or LMStudioScorer()
    df = df.copy()
    df[score_col] = df.apply(
        lambda x: scorer.score(x[question_col], x[response_col]), axis=1
    )
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    DATA = {
        "question": [
            "Quelle est la capitale de la France ?",
            "Comment fonctionne la photosynthèse ?",
        ],
        "reponse": [
            "C'est Paris.",
            "C'est quand les plantes mangent de la lumière.",
        ],
    }
    df = pd.DataFrame(DATA)
    scorer = LMStudioScorer()
    result = score_dataframe(df, scorer=scorer)
    print(result.to_string(index=False))
