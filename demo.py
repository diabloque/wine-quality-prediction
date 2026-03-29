import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODEL_PATH = Path("model.pkl")
SCALER_PATH = Path("scaler2.pkl")
DATA_PATH = Path("winequality-red.csv")


def quality_band(score: int) -> str:
    if score <= 5:
        return "low"
    if score == 6:
        return "medium"
    return "high"


def train_from_csv(csv_path: Path):
    data = pd.read_csv(csv_path)
    features = data.drop(columns=["quality"])
    labels = data["quality"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = SVC()
    model.fit(x_train_scaled, y_train)

    predictions = model.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, predictions)
    return model, scaler, x_test, y_test, predictions, accuracy


def load_artifacts():
    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    with SCALER_PATH.open("rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler


def save_artifacts(model, scaler):
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)
    with SCALER_PATH.open("wb") as scaler_file:
        pickle.dump(scaler, scaler_file)


def main():
    parser = argparse.ArgumentParser(
        description="Run a quick wine-quality demo prediction."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="How many sample predictions to print (default: 5).",
    )
    parser.add_argument(
        "--load-artifacts",
        action="store_true",
        help="Load model.pkl and scaler2.pkl instead of training from CSV.",
    )
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save model.pkl and scaler2.pkl after training.",
    )
    args = parser.parse_args()

    if args.load_artifacts:
        if not MODEL_PATH.exists() or not SCALER_PATH.exists():
            raise FileNotFoundError(
                "Could not find model.pkl and scaler2.pkl. Run without "
                "--load-artifacts, or train once with --save-artifacts."
            )

        model, scaler = load_artifacts()
        data = pd.read_csv(DATA_PATH)
        features = data.drop(columns=["quality"])
        labels = data["quality"]

        x_train, x_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=1
        )
        x_test_scaled = scaler.transform(x_test)
        predictions = model.predict(x_test_scaled)
        accuracy = accuracy_score(y_test, predictions)
    else:
        model, scaler, x_test, y_test, predictions, accuracy = train_from_csv(DATA_PATH)
        if args.save_artifacts:
            save_artifacts(model, scaler)

    sample_count = max(1, min(args.samples, len(x_test)))
    sample_rows = x_test.head(sample_count).copy()
    sample_rows["actual_quality"] = y_test.head(sample_count).values
    sample_rows["predicted_quality"] = predictions[:sample_count]
    sample_rows["actual_band"] = sample_rows["actual_quality"].apply(quality_band)
    sample_rows["predicted_band"] = sample_rows["predicted_quality"].apply(quality_band)

    print("Wine Quality Demo")
    print("-" * 40)
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Showing {sample_count} sample predictions:")
    print("-" * 40)
    print(
        sample_rows[
            ["actual_quality", "predicted_quality", "actual_band", "predicted_band"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
