
import joblib
from pathlib import Path

artifact_dir = Path("artifacts/model_training")

files = [
    "linear_regression.joblib",
    "random_forest.joblib",
    "xgboost.joblib",
    "lightgbm.joblib",
]

for filename in files:
    path = artifact_dir / filename

    print(f"\n{'=' * 50}")
    print(f"FILE: {filename}")

    if not path.exists():
        print("File not found!")
        continue

    artifact = joblib.load(path)

    print("Object type:", type(artifact))

    if isinstance(artifact, dict):
        print("Dictionary keys:", artifact.keys())

        for key, value in artifact.items():
            print(f"  {key}: {type(value)}")
    else:
        print("Object has predict:", hasattr(artifact, "predict"))
