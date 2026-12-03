<div align="center">

# 🧬 Prédiction du Niveau de Cancer
### Pipeline Machine Learning de bout en bout : de l'EDA à l'évaluation des modèles

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-189AB4?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/JupyterLab-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Git](https://img.shields.io/badge/Git-GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

*Projet Data Science encadré par **Dr Khouloud Chelbi** · Travail en équipe · Master Big Data & Data Science Engineering*

</div>

---

## 🎯 En bref

Ce projet construit un modèle de **classification** capable de **prédire le niveau de cancer** d'un patient à partir de données médicales.

Il suit la démarche d'un vrai projet de data science en entreprise :

> **EDA → Préparation des données → Modélisation → Évaluation → Recommandations**

Le dépôt est organisé comme un projet professionnel : code réutilisable dans `utils/`, notebooks séquentiels, environnement reproductible, versionnage Git et collaboration en équipe.

---

## 💡 Pourquoi ce projet est pertinent

| Enjeu | Ce que le projet démontre |
|---|---|
| **Santé : un domaine à fort impact** | Le **Recall** sur les cas critiques est prioritaire : manquer un cas grave coûte plus cher qu'une fausse alerte |
| **Rigueur méthodologique** | Split train/test 80/20, validation croisée 5 folds, optimisation des hyperparamètres |
| **Qualité de code** | Fonctions modulaires dans `utils/` (preprocessing, models, visualization) |
| **Reproductibilité** | Environnement `conda`, `requirements.txt`, notebooks exécutables dans l'ordre |
| **Travail d'équipe** | Organisation Git/GitHub, dossiers structurés, livrables par semaine |

---

## 🔄 Pipeline

```
 ┌──────────┐   ┌────────────────┐   ┌───────────────┐   ┌──────────────┐
 │ 1. EDA   │ → │ 2. Préparation │ → │ 3. Modélisation│ → │ 4. Évaluation│
 └──────────┘   └────────────────┘   └───────────────┘   └──────────────┘
```

### 🔍 Phase 1 · Analyse exploratoire (EDA)
- Chargement et inspection des données
- Statistiques descriptives
- Visualisations : distributions, matrice de corrélation
- Détection des valeurs manquantes et des outliers

### 🧹 Phase 2 · Préparation des données
- Nettoyage et imputation
- Encodage des variables catégorielles
- Normalisation / standardisation
- Split **train / test (80 / 20)**

### 🤖 Phase 3 · Modélisation

| Niveau | Modèle | Rôle |
|---|---|---|
| Baseline | **Régression Logistique** | Point de référence |
| Amélioré | **Random Forest** | Capture les relations non linéaires |
| Avancé *(optionnel)* | **XGBoost** | Gradient boosting haute performance |

Avec **optimisation des hyperparamètres** et **validation croisée (5 folds)**.

### 📊 Phase 4 · Évaluation
- Métriques : **Accuracy, Precision, Recall, F1-Score, AUC-ROC**
- Visualisations : matrice de confusion, courbe ROC
- Interprétation des résultats et recommandations

---

## 📈 Objectifs de performance

| Métrique | Définition | Objectif |
|---|---|---|
| **Accuracy** | (TP+TN) / (TP+TN+FP+FN) | **> 85 %** |
| **Recall** (cas critiques) | TP / (TP+FN) | **> 90 %** |
| **AUC-ROC** | Aire sous la courbe ROC | **> 0.85** |
| **Precision** | TP / (TP+FP) | Qualité des prédictions positives |
| **F1-Score** | 2·(P·R) / (P+R) | Équilibre Precision / Recall |

### 🏆 Résultats obtenus

> 📌 *À compléter avec vos résultats réels après l'exécution de `04_evaluation.ipynb`.*

| Modèle | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Régression Logistique | – | – | – | – | – |
| Random Forest | – | – | – | – | – |
| XGBoost | – | – | – | – | – |

*(Ajoutez ici la matrice de confusion et la courbe ROC du dossier `results/`.)*

---

## 📁 Structure du dépôt

```
-Projet-Machine-/
├── data/                 # Cancer_Prediction_Dataset.csv
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_evaluation.ipynb
├── utils/
│   ├── preprocessing.py  # chargement et nettoyage
│   ├── models.py         # entraînement et évaluation
│   └── visualization.py  # graphiques réutilisables
├── evaluation/
├── results/              # figures, métriques, modèles
├── course/
├── README.md
└── requirements.txt
```

---

## 🚀 Installation rapide

**Prérequis :** Python 3.10+ et Git.

```bash
# 1. Cloner le dépôt
git clone https://github.com/kabangesylvain-ui/-Projet-Machine-.git
cd -Projet-Machine-

# 2. Créer et activer l'environnement
conda create -n cancer_prediction python=3.10
conda activate cancer_prediction

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Ajouter le kernel Jupyter et lancer JupyterLab
python -m ipykernel install --user --name=cancer_prediction --display-name="Cancer Prediction"
jupyter lab
```

---

## ▶️ Utilisation

Exécutez les notebooks **dans l'ordre** : `01_EDA` → `02_data_preparation` → `03_modeling` → `04_evaluation`.

```python
import sys
sys.path.append('../')

from utils.preprocessing import load_data, clean_data
from utils.visualization import plot_correlation_matrix
from utils.models import train_model, evaluate_model

# Données
df = load_data('../data/Cancer_Prediction_Dataset.csv')
df_clean = clean_data(df)
plot_correlation_matrix(df_clean)

# Modèle
model = train_model(X_train, y_train, model_type='random_forest')
metrics = evaluate_model(model, X_test, y_test)
```

---

## 🛠️ Stack technique

| Catégorie | Outils |
|---|---|
| Langage | Python 3.10+ |
| Données | pandas, numpy |
| Machine Learning | scikit-learn, XGBoost |
| Visualisation | matplotlib, seaborn |
| Environnement | JupyterLab, conda |
| Versionnage | Git / GitHub |

---

## 🗓️ Planning (3–4 semaines)

| Semaine | Activités | Livrables |
|---|---|---|
| 1 | Setup, EDA | Notebook 01, rapport EDA |
| 2 | Préprocessing | Notebook 02, données nettoyées |
| 3 | Modélisation | Notebook 03, modèles entraînés |
| 4 | Évaluation, rapport | Notebook 04, présentation finale |

---

## 🧰 Dépannage

<details>
<summary><b>ModuleNotFoundError</b></summary>

```python
import sys, os
sys.path.append(os.path.abspath('..'))
```
</details>

<details>
<summary><b>Erreur de chargement des données</b></summary>

Vérifiez que le fichier existe bien dans `data/` (`ls data/`) et que le chemin est correct.
</details>

<details>
<summary><b>Problèmes de mémoire</b></summary>

```python
df_sample = df.sample(frac=0.5, random_state=42)
```
</details>

<details>
<summary><b>Graphiques qui n'apparaissent pas</b></summary>

Ajoutez `%matplotlib inline` dans le notebook.
</details>

---

## 👤 Auteur

**Sylvain KABANGE MBUYA**
*Data Scientist · AI Engineer · Développeur Full Stack*
Étudiant en Master 2 Big Data & Data Science Engineering, Horizon School of Digital Technologies (Tunisie)

Spécialisé en **RAG / LLM (LangChain, FAISS, fine-tuning Mistral 7B)**, **MLOps (Docker, MLflow, FastAPI)** et **Machine / Deep Learning (PyTorch, XGBoost, YOLOv8)**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Sylvain_KABANGE_MBUYA-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/kabange-mbuya-sylvain-a662983b2)
[![Portfolio](https://img.shields.io/badge/Portfolio-kabangesylvain--ui.github.io-181717?style=for-the-badge&logo=githubpages&logoColor=white)](https://kabangesylvain-ui.github.io/portfolio)
[![Email](https://img.shields.io/badge/Email-kabangembuya99@gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:kabangembuya99@gmail.com)

📍 Sousse, Tunisie · 🎓 À la recherche d'un **stage PFE 2027**

---

<div align="center">

⭐ *Si ce projet vous plaît, n'hésitez pas à lui donner une étoile.*

</div>
