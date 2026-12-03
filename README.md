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

Ce projet construit un modèle de **classification** capable de **prédire le niveau de cancer** d'un patient à partir de données médicales (1 000 patients, 9 variables : âge, genre, obésité, tabagisme, risque génétique…).

Il suit la démarche d'un vrai projet de data science en entreprise :

> **EDA → Préparation des données → Modélisation → Évaluation → Recommandations**

### 🏅 Résultats clés

| | Baseline (Régression Logistique) | **Amélioré (Random Forest)** |
|---|---|---|
| **Accuracy** | 81,0 % | **87,0 %** |
| **AUC-ROC** | 0,875 | **0,956** |

Le Random Forest gagne **+6 points d'accuracy** et **+0,08 d'AUC** par rapport à la baseline, et dépasse les objectifs fixés (accuracy > 85 %, AUC > 0,85).

<p align="center">
  <img src="data/visualisation.png" alt="Comparaison Baseline vs Amélioré" width="90%">
</p>

---

## 📑 Sommaire

1. [Pourquoi ce projet est pertinent](#-pourquoi-ce-projet-est-pertinent)
2. [Pipeline](#-pipeline)
3. [Résultats](#-résultats)
4. [Galerie des visualisations](#️-galerie-des-visualisations)
5. [Limites et pistes d'amélioration](#-limites-et-pistes-damélioration)
6. [Structure du dépôt](#-structure-du-dépôt)
7. [Installation](#-installation-rapide)
8. [Utilisation](#️-utilisation)
9. [Stack technique](#️-stack-technique)
10. [Auteur](#-auteur)

---

## 💡 Pourquoi ce projet est pertinent

| Enjeu | Ce que le projet démontre |
|---|---|
| **Santé : un domaine à fort impact** | Le **Recall** sur les cas critiques est prioritaire : manquer un cas grave coûte plus cher qu'une fausse alerte |
| **Rigueur méthodologique** | Split train/test 80/20, validation croisée 5 folds, courbe d'apprentissage, comparaison ROC |
| **Esprit critique** | Détection du sur-apprentissage, diagnostic des erreurs par classe, pistes d'amélioration chiffrées |
| **Qualité de code** | Fonctions modulaires dans `utils/` (preprocessing, models, visualization) |
| **Reproductibilité** | Environnement `conda`, `requirements.txt`, notebooks exécutables dans l'ordre |
| **Travail d'équipe** | Organisation Git/GitHub, dossiers structurés, livrables par semaine |

---

## 🔄 Pipeline

```
 ┌──────────┐   ┌────────────────┐   ┌────────────────┐   ┌──────────────┐
 │ 1. EDA   │ → │ 2. Préparation │ → │ 3. Modélisation │ → │ 4. Évaluation│
 └──────────┘   └────────────────┘   └────────────────┘   └──────────────┘
```

### 🔍 Phase 1 · Analyse exploratoire (EDA)
- Chargement et inspection des données (1 000 lignes × 9 colonnes)
- Statistiques descriptives
- Visualisations : distributions, densités, matrice de corrélation
- Détection des valeurs manquantes et des incohérences de libellés

### 🧹 Phase 2 · Préparation des données
- Nettoyage et imputation
- Encodage des variables catégorielles
- Normalisation / standardisation
- Split **train / test (80 / 20)** : 800 échantillons d'entraînement, 200 de test

### 🤖 Phase 3 · Modélisation

| Niveau | Modèle | Rôle |
|---|---|---|
| Baseline | **Régression Logistique** | Point de référence |
| Amélioré | **Random Forest** | Capture les relations non linéaires |
| Avancé *(optionnel)* | **XGBoost** | Gradient boosting haute performance |

Avec **optimisation des hyperparamètres** et **validation croisée (5 folds)**.

### 📊 Phase 4 · Évaluation
- Métriques : **Accuracy, Precision, Recall, F1-Score, AUC-ROC**
- Visualisations : matrice de confusion, courbe ROC, courbe d'apprentissage
- Interprétation des résultats et recommandations

---

## 🏆 Résultats

### Comparaison Baseline vs Modèle amélioré

| Métrique | Baseline | Amélioré (Random Forest) | Gain |
|---|---|---|---|
| **Accuracy** | 0.810 | **0.870** | +6.0 pts |
| **Precision** | 0.819 | **0.871** | +5.2 pts |
| **Recall** | 0.810 | **0.870** | +6.0 pts |
| **F1-Score** | 0.811 | **0.870** | +5.9 pts |
| **AUC-ROC** | 0.875 | **0.956** | +8.1 pts |

### Objectifs de performance

| Métrique | Objectif | Statut |
|---|---|---|
| **Accuracy** | > 85 % | ✅ Atteint : 87,0 % |
| **AUC-ROC** | > 0.85 | ✅ Atteint : 0,956 |
| **Recall** (cas critiques) | > 90 % | 🔄 87,0 % en global, en cours d'amélioration (voir [pistes](#-limites-et-pistes-damélioration)) |

**Lecture des résultats :**
- Le Random Forest **surpasse la baseline sur toutes les métriques**.
- Precision, Recall et F1 sont **très proches** : le modèle est équilibré.
- Une AUC de **0,956** montre une très bonne capacité de séparation des classes, quel que soit le seuil de décision.

---

## 🖼️ Galerie des visualisations

Toutes les figures se trouvent dans le dossier [`data/`](data/).

### 🔍 Analyse exploratoire (EDA)

#### 1. Aperçu du jeu de données : `analyse.png`
<p align="center"><img src="data/analyse.png" alt="Analyse descriptive des données" width="85%"></p>

**Explication :** première inspection du dataset : **1 000 patients et 9 colonnes** (PatientID, prénom, nom, date de naissance, genre, obésité, tabagisme, risque génétique, niveau de cancer prédit). L'aperçu révèle déjà des problèmes de qualité à traiter : **valeurs manquantes** (NaN), **libellés de genre incohérents** (« Homme », « Male », « Femme ») et variables textuelles à encoder.

#### 2. Distribution des variables numériques : `variable.png`
<p align="center"><img src="data/variable.png" alt="Distribution des variables numériques" width="85%"></p>

**Explication :** histogrammes de toutes les variables numériques (identifiant, date de naissance, genre, tabagisme, risque génétique, niveau de cancer, âge). Les âges et dates de naissance sont **répartis de façon quasi uniforme**, le tabagisme est **bien équilibré** entre fumeurs et non-fumeurs, et le niveau de cancer compte **trois niveaux** de tailles comparables.

#### 3. Distribution du genre avec densité : `densite.png`
<p align="center"><img src="data/densite.png" alt="Distribution du genre avec densité" width="85%"></p>

**Explication :** histogramme et courbe de densité de la variable `gender` après encodage. On y voit **7 modalités** au lieu de 2 ou 3, signe de **libellés non harmonisés** dans les données brutes (par exemple « Homme » et « Male » comptés séparément). Cette observation guide le nettoyage des catégories.

#### 4. Tabagisme par genre : `distribution.png`
<p align="center"><img src="data/distribution.png" alt="Distribution du tabagisme par genre" width="85%"></p>

**Explication :** nombre de fumeurs et de non-fumeurs selon les modalités de genre. Les effectifs sont **comparables entre les groupes**, donc le tabagisme n'est pas concentré dans un seul profil et l'échantillon est bien équilibré sur cette variable.

#### 5. Matrice de corrélation : `matrice.png`
<p align="center"><img src="data/matrice.png" alt="Matrice de corrélation" width="85%"></p>

**Explication :** corrélations entre l'identifiant, le genre, le tabagisme et le niveau de cancer. Toutes les corrélations sont **très faibles** (la plus forte : −0,094 entre tabagisme et niveau de cancer), ce qui indique qu'il n'y a **pas de relation linéaire simple** avec la cible. Cela justifie le recours à des modèles **non linéaires** comme le Random Forest.

#### 6. Répartition des classes (3 niveaux) : `classe.png`
<p align="center"><img src="data/classe.png" alt="Distribution des classes Train/Test" width="85%"></p>

**Explication :** répartition des niveaux **High / Low / Medium** entre les jeux d'entraînement et de test, et proportion globale **80 % train (800 échantillons) / 20 % test (200 échantillons)**. Les trois niveaux sont **équilibrés** et présents dans les deux jeux, ce qui garantit une évaluation fiable.

#### 7. Analyse du type de problème : `train.png`
<p align="center"><img src="data/train.png" alt="Distribution des classes du jeu d'entraînement" width="85%"></p>

**Explication :** détection automatique du type de problème : **classification binaire (2 classes)**. Le jeu d'entraînement contient **389 échantillons de classe 0 (48,6 %)** et **411 de classe 1 (51,4 %)** : les classes sont **quasi équilibrées**, donc pas besoin de rééquilibrage lourd.

### 🤖 Modélisation et évaluation

#### 8. Modèle baseline : `baseline.png`
<p align="center"><img src="data/baseline.png" alt="Matrice de confusion de la baseline" width="85%"></p>

**Explication :** matrice de confusion de la **Régression Logistique** (baseline), brute à gauche et normalisée à droite. Sur 200 patients de test : **86 vrais négatifs, 76 vrais positifs, 26 faux positifs, 12 faux négatifs**. Le rappel est de **86,4 % pour la classe 1** mais de seulement **76,8 % pour la classe 0** : la baseline détecte moins bien la classe 0. Le diagnostic propose trois solutions : `class_weight='balanced'`, **SMOTE**, ou un **ajustement du seuil de décision**.

#### 9. Diagnostic d'un premier essai : `classification.png`
<p align="center"><img src="data/classification.png" alt="Diagnostic d'un premier modèle" width="85%"></p>

**Explication :** rappel et précision par classe d'un **premier essai de modèle**, autour de **52 %** pour les deux classes, soit un niveau proche du hasard. Le diagnostic conclut à un modèle faible et recommande de **tester d'autres algorithmes (Random Forest, XGBoost)**, de faire du **feature engineering** et d'ajuster les hyperparamètres avec **GridSearch**. Ces pistes ont mené aux modèles finaux ci-dessous (81 % puis 87 %).

#### 10. Courbe d'apprentissage : `courbe.png`
<p align="center"><img src="data/courbe.png" alt="Courbe d'apprentissage" width="85%"></p>

**Explication :** évolution du score en fonction de la taille de l'ensemble d'entraînement. Le score d'entraînement reste à **1,00** tandis que le score de validation monte jusqu'à **0,86** : l'écart final est de **0,14**, signe d'un **possible sur-apprentissage**. La courbe de validation continue de monter, donc **plus de données ou une régularisation** (profondeur max, taille minimale des feuilles) devraient réduire l'écart.

#### 11. Courbes ROC : `roc.png`
<p align="center"><img src="data/roc.png" alt="Comparaison des courbes ROC" width="85%"></p>

**Explication :** comparaison des courbes ROC. Le **Random Forest (AUC = 0,956)** domine nettement la **Régression Logistique (AUC = 0,875)** sur presque tous les seuils, la diagonale grise représentant le hasard (AUC = 0,5). Les deux modèles dépassent l'objectif de 0,85.

#### 12. Comparaison finale : `visualisation.png`
<p align="center"><img src="data/visualisation.png" alt="Comparaison Baseline vs Amélioré" width="90%"></p>

**Explication :** à gauche, **comparaison des 4 métriques** : le Random Forest (vert) gagne environ **6 points** partout par rapport à la baseline (bleu). À droite, **matrices de confusion superposées** (en proportion) : la diagonale, qui correspond aux bonnes prédictions, domine pour les deux modèles.

---

## 🔬 Limites et pistes d'amélioration

| Constat | Piste |
|---|---|
| **Sur-apprentissage possible** (entraînement 1,00 contre validation 0,86) | Régulariser le Random Forest (`max_depth`, `min_samples_leaf`), collecter plus de données |
| **Classe 0 moins bien détectée** par la baseline (rappel 76,8 %) | `class_weight='balanced'`, SMOTE, ajustement du seuil de décision |
| **Recall cible de 90 %** non encore atteint sur les cas critiques | Optimisation du seuil orientée Recall, test de XGBoost |
| **Libellés de genre non harmonisés** (Homme/Male/Femme) | Normaliser les catégories avant l'encodage |

---

## 📁 Structure du dépôt

```
-Pr-diction-du-Niveau-de-Cancer/
├── data/                 # Dataset + figures (EDA, modèles, évaluation)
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
├── results/              # métriques, modèles
├── course/
├── README.md
└── requirements.txt
```

---

## 🚀 Installation rapide

**Prérequis :** Python 3.10+ et Git.

```bash
# 1. Cloner le dépôt
git clone https://github.com/kabangesylvain-ui/-Pr-diction-du-Niveau-de-Cancer.git
cd -Pr-diction-du-Niveau-de-Cancer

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
