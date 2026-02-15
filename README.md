# Data Mining — Modèles de Machine Learning

Implémentation de 6 algorithmes de machine learning en Python :

- Régression Linéaire Simple
- Régression Linéaire Multiple
- Régression Polynomiale
- K-Means (k=4)
- K-NN (k=4)
- SVM (Support Vector Machine)

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Exécution

```bash
source venv/bin/activate
python main.py
```

Les visualisations sont générées dans le dossier `visualizations/`.

Pour générer le rapport PDF :

```bash
python generate_pdf.py
```

## Tests

```bash
source venv/bin/activate
python -m pytest tests/ -v
```
