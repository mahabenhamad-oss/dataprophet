
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuration MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("dataprophet-regression")

# 1. Charger les données
df = pd.read_pickle("data.pkl")

print("Dimensions initiales :", df.shape)

# 2. Définir la variable cible
target = "anneedeplantation"

df = df.dropna(subset=[target])

# 3. Séparer les variables explicatives et la cible
X = df.drop(columns=[target])
y = df[target]

print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)

# 4. Identifier les variables numériques et catégorielles
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("Variables numériques :", numeric_features)
print("Variables catégorielles :", categorical_features)

# 5. Prétraitement des variables numériques
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Prétraitement des variables catégorielles
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Regrouper les prétraitements
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 8. Définir les hyperparamètres du deuxième modèle
n_estimators = 200
max_depth = 20
random_state = 42

# 9. Construire le pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    ))
])

# 10. Séparer les données en entraînement et test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Taille entraînement :", X_train.shape)
print("Taille test :", X_test.shape)

# 11. Enregistrer le deuxième entraînement dans MLflow
with mlflow.start_run(run_name="random-forest-2"):

    # Enregistrer les paramètres
    mlflow.log_params({
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "random_state": random_state
    })

    # Entraîner le modèle
    pipeline.fit(X_train, y_train)

    print("Entraînement terminé !")

    # Évaluer le modèle
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("MAE :", mae)
    print("RMSE :", rmse)
    print("R² :", r2)

    # Enregistrer les métriques
    mlflow.log_metrics({
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    # Enregistrer le modèle entraîné comme Artifact
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )
