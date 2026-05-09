"""
sft_trainer.py — Fine-tuning supervisé (SFT) via TRL SFTTrainer.
Source : SFT_Training___Scoring.ipynb

Modèle par défaut : distilgpt2 (léger, idéal CPU/T4).
Pour de vrais résultats, remplace par "microsoft/phi-2" ou "TinyLlama/TinyLlama-1.1B-Chat-v1.0".
"""
import logging
from pathlib import Path
from typing import Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

from src.utils import get_device, get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = "distilgpt2"
DEFAULT_DATA   = "data/sft_google_data.jsonl"
DEFAULT_OUTPUT = "models/sft_results"
DEFAULT_SAVED  = "models/mon_modele_sft"


def format_instruction(sample: dict) -> str:
    """
    Convertit un exemple {prompt, completion} au format Alpaca.

    Args:
        sample: Dict avec les clés ``prompt`` et ``completion``.

    Returns:
        Chaîne formatée ``### Instruction:\\n...\\n\\n### Response:\\n...``.
    """
    return f"### Instruction:\n{sample['prompt']}\n\n### Response:\n{sample['completion']}"


class SFTFineTuner:
    """
    Encapsule le cycle complet SFT : chargement des données → entraînement → sauvegarde.

    Args:
        model_id: Identifiant HuggingFace du modèle de base.
        data_path: Chemin du fichier JSONL.
        output_dir: Dossier pour les checkpoints intermédiaires.
        saved_model_dir: Dossier pour le modèle final.
        device: Device cible (auto-détecté si None).
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        data_path: str = DEFAULT_DATA,
        output_dir: str = DEFAULT_OUTPUT,
        saved_model_dir: str = DEFAULT_SAVED,
        device: Optional[torch.device] = None,
    ):
        self.model_id = model_id
        self.data_path = data_path
        self.output_dir = output_dir
        self.saved_model_dir = saved_model_dir
        self.device = device or get_device()

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(saved_model_dir).mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """Charge le dataset JSONL et affiche un exemple formaté."""
        logger.info("Chargement du dataset : %s", self.data_path)
        dataset = load_dataset("json", data_files=self.data_path, split="train")
        logger.info("Exemple formaté :\n%s", format_instruction(dataset[0]))
        return dataset

    def train(
        self,
        num_epochs: int = 3,
        batch_size: int = 4,
        grad_accum: int = 2,
        learning_rate: float = 2e-4,
        max_seq_length: int = 512,
    ) -> None:
        """
        Lance l'entraînement SFT complet.

        Args:
            num_epochs: Nombre de passes sur le dataset.
            batch_size: Batch size par device.
            grad_accum: Steps d'accumulation du gradient.
            learning_rate: Taux d'apprentissage.
            max_seq_length: Longueur max des séquences.
        """
        dataset = self.load_data()

        logger.info("Chargement du modèle de base : %s", self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.model_id)

        training_args = TrainingArguments(
            output_dir=self.output_dir,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate,
            logging_steps=10,
            num_train_epochs=num_epochs,
            save_steps=100,
            # Désactive bf16 pour compatibilité CPU/T4
            bf16=False,
            fp16=torch.cuda.is_available(),
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            dataset_text_field="prompt",
            max_seq_length=max_seq_length,
            tokenizer=tokenizer,
            args=training_args,
        )

        logger.info("═══ Début de l'entraînement SFT ═══")
        trainer.train()
        trainer.save_model(self.saved_model_dir)
        logger.info("✅ Modèle sauvegardé → %s", self.saved_model_dir)

    def test(self, prompt: str = "Quelle est la météo à Paris ?", max_new_tokens: int = 80) -> str:
        """
        Teste le modèle fine-tuné sur un prompt.

        Args:
            prompt: Question de test.
            max_new_tokens: Nombre de tokens à générer.

        Returns:
            Texte généré par le modèle fine-tuné.
        """
        logger.info("Chargement du modèle fine-tuné : %s", self.saved_model_dir)
        tokenizer = AutoTokenizer.from_pretrained(self.saved_model_dir)
        model = AutoModelForCausalLM.from_pretrained(self.saved_model_dir)
        model.eval()

        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\n--- Réponse du modèle SFT ---\n{result}")
        return result


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tuning SFT")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--test-only", action="store_true", help="Saute l'entraînement, teste directement")
    args = parser.parse_args()

    tuner = SFTFineTuner(model_id=args.model, data_path=args.data)
    if not args.test_only:
        tuner.train(num_epochs=args.epochs)
    tuner.test()
