import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from data_prep import load_data, build_preprocessor, split

MODEL_PATH = "models/rf_pipeline.joblib"

def train():
    print("Loading dataset...")
    df = load_data("data/loan_default.csv")  # YOUR file path

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = split(df, target="Default")

    print("Building preprocessing + model pipeline...")
    preprocessor = build_preprocessor()
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", model)
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Evaluation
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))

    print("Saving model...")
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
