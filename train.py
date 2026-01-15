import mlflow
import mlflow.sklearn
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

# 1. Prepare Data
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# 2. Read parameters from command line (or use defaults)
n_estimators = int(sys.argv[1]) if len(sys.argv) > 1 else 10
max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 5

# 3. Start MLflow Run
# This block automatically closes the run when finished
with mlflow.start_run():

    # Train Model
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # --- LOGGING ---

    # A. Log Parameters (What configuration did we use?)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    # B. Log Metrics (How well did it perform?)
    mlflow.log_metric("accuracy", accuracy)

    # C. Log Artifacts (The actual model file)
    mlflow.sklearn.log_model(clf, "random-forest-model")

    print(f"Run ID: {mlflow.active_run().info.run_id}")
    print(f"  Params: n_estimators={n_estimators}, max_depth={max_depth}")
    print(f"  Metric: accuracy={accuracy}")


# python train.py 10 5
# mlflow ui 
# pip install mlflow scikit-learn
