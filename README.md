\# DataProphet API



\## Présentation



DataProphet est une API REST développée avec FastAPI.

Elle permet de prédire l'année de plantation estimée d'un arbre

à partir de ses caractéristiques botaniques et géographiques.



\## Technologies utilisées



\- Python

\- FastAPI

\- Pydantic

\- Pandas

\- Scikit-learn

\- Joblib



\## Installation



Créer l'environnement Conda :



&#x20;   conda env create -f environment.yml



Activer l'environnement :



&#x20;   conda activate dataprophet



\## Lancement de l'API



&#x20;   python -m uvicorn main:app --host 127.0.0.1 --port 8000



\## Documentation interactive



Ouvrir dans un navigateur :



http://127.0.0.1:8000/docs



\## Endpoints



\- GET /health : vérifie que l'API fonctionne.

\- POST /api/predict : réalise une prédiction.



\## Fichiers du projet



\- main.py : application FastAPI.

\- schemas.py : schémas et validations Pydantic.

\- model.joblib : pipeline de Machine Learning entraîné.

\- environment.yml : dépendances du projet.

