import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = os.path.join("data", "ecommerce_shipping.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "delivery_model.joblib")


def train_model() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Arquivo '{DATA_PATH}' não encontrado. Execute 'python src/prepare_data.py' primeiro."
        )

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["delayed"])
    y = df["delayed"]

    categorical_features = ["warehouse_block", "mode_of_shipment", "product_importance", "gender"]
    numeric_features = [
        "customer_care_calls",
        "customer_rating",
        "cost_of_the_product",
        "prior_purchases",
        "discount_offered",
        "weight_in_gms",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=10,
                    random_state=42,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=== Avaliação do Modelo no Conjunto de Teste ===")
    print(f"Acurácia: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=["No Prazo (0)", "Atraso (1)"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Modelo salvo com sucesso em '{MODEL_PATH}'.")


if __name__ == "__main__":
    train_model()
