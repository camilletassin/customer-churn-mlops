# customer-churn-mlops



\# customer-churn-mlops



Prédiction du désabonnement client (dataset Telco Customer Churn, Kaggle) avec un workflow MLOps : GitHub, Optuna et MLflow.

Binôme : Camille Tassin (Random Forest) et Mathis Tornier (Logistic Regression).



\## Contenu

\- data/ : dataset Telco Customer Churn

\- data\_prep.py : prétraitement commun (split 60/20/20 stratifié, random\_state=42, StandardScaler)

\- 00\_eda.ipynb : analyse exploratoire

\- 01\_optuna\_random\_forest.ipynb : optimisation du Random Forest (30 trials)

\- 02\_optuna\_logistic\_regression.ipynb : optimisation de la Logistic Regression (30 trials)

\- 03\_evaluation\_finale.ipynb : évaluation du meilleur modèle sur le test + Model Registry



\## Installation

conda create -n mlflow-env python=3.12

conda activate mlflow-env

pip install -r requirements.txt



\## Configuration du serveur MLflow

Lancer le serveur depuis le dossier du projet (laisser le terminal ouvert) :

mlflow ui

Interface : http://127.0.0.1:5000

Dans les notebooks :

mlflow.set\_tracking\_uri("http://127.0.0.1:5000")

mlflow.set\_experiment("Telco\_Customer\_Churn\_Optuna")



\## Reproduire le meilleur modèle

1\. Lancer mlflow ui

2\. Exécuter 01\_optuna\_random\_forest.ipynb (study\_RandomForest, seed=42)

3\. Exécuter 03\_evaluation\_finale.ipynb : récupère les meilleurs hyperparamètres dans MLflow, réentraîne sur train + validation, évalue sur le test et enregistre le modèle dans le Model Registry



\## Résultats

Meilleur modèle : Random Forest (n\_estimators=163, max\_depth=13, min\_samples\_split=13, min\_samples\_leaf=9, max\_features=sqrt, class\_weight=balanced)

\- F1 validation : 0,629 (Logistic Regression : 0,622)

\- Test : accuracy 0,763, precision 0,535, recall 0,821, F1 0,648, ROC-AUC 0,85

\- Model Registry : telco\_churn\_random\_forest (version 1)

