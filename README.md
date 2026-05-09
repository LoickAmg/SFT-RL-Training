# 🎯 SFT & RL Training

Pipeline d'alignement d'un LLM local : construction de dataset SFT, fine-tuning supervisé, reward model via LM Studio, et Value Iteration (Bellman) sur données météo.

**Modèle SFT :** distilgpt2 (swap facile → TinyLlama / Phi-2)  
**Reward Model :** LM Studio (fallback heuristique si offline)  
**RL :** Value Iteration tabulaire (états météo)

---

## 📁 Structure

```
SFT-RL-Training/
├── src/
│   ├── data_builder.py       # Génère le dataset JSONL format Alpaca
│   ├── sft_trainer.py        # Fine-tuning supervisé (TRL SFTTrainer)
│   ├── reward_model.py       # Scoring via LM Studio + fallback heuristique
│   ├── rl_value_iteration.py # Bellman — politique optimale météo
│   └── utils.py
├── notebooks/                # TPs originaux (référence)
├── data/                     # JSONL dataset + CSV météo (non versionné)
├── models/                   # Modèles fine-tunés (non versionné)
└── requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_USERNAME/SFT-RL-Training.git
cd SFT-RL-Training
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Étape 1 — Construire le dataset
python -m src.data_builder --output data/sft_google_data.jsonl --preview

# Étape 2 — Fine-tuning SFT (distilgpt2, 3 epochs)
python -m src.sft_trainer --model distilgpt2 --epochs 3

# Étape 3 — Tester le reward model (LM Studio requis, ou fallback auto)
python -m src.reward_model

# Étape 4 — Value Iteration sur données météo
python -m src.rl_value_iteration --csv data/meteo_2025_simulee.csv --gamma 0.9
```

---

## 💡 LM Studio (optionnel)

Pour activer le scoring LLM-as-judge :
1. Lance LM Studio et charge un modèle (ex: Mistral-7B-Instruct)
2. Démarre le serveur local sur `http://localhost:1234`
3. Lance `python -m src.reward_model`

Sans LM Studio, le scorer heuristique prend le relais automatiquement.

---

## 🔗 Liens

- Part of the **ARK-Brain** ecosystem
- Dataset format : [Alpaca](https://github.com/tatsu-lab/stanford_alpaca)
