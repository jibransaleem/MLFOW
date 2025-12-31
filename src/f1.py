from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import cross_val_score
import optuna

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target
mlflow.set_tracking_uri("http://localhost:5000")
# Convert to DataFrame to log as artifact if needed
X_df = pd.DataFrame(X, columns=iris.feature_names)
y_df = pd.DataFrame(y, columns=["target"])

mlflow.set_experiment("ml3")

with mlflow.start_run():
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize classifier
    def objective(trial):
    # Start a run for each trial
        with mlflow.start_run(nested=True):  # nested=True for multiple runs inside one experiment
        # Suggest hyperparameters
            n_estimators = trial.suggest_categorical("n_estimators", [100, 120, 130, 140])
            criterion = trial.suggest_categorical("criterion", ['gini', 'entropy', 'log_loss'])
            max_depth = trial.suggest_categorical("max_depth", [2, 3, 4, None])
        
        # Log parameters
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("criterion", criterion)
            mlflow.log_param("max_depth", max_depth)
        
        # Train and evaluate
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                criterion=criterion,
                max_depth=max_depth,
                random_state=42
            )
            score = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
        
        # Log metric
            mlflow.log_metric("accuracy", score)
            
            # Optional: log model itself for this trial
            mlflow.sklearn.log_model(model, "model")
            
            return score

# Create and optimize study
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=12)     
    # Train model
    parms= study.best_trial.params
    clf=RandomForestClassifier(**parms)
    clf.fit(X_train, y_train)

    # Predict
    y_pred = clf.predict(X_test)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred, average='macro'))
    mlflow.log_metric("precision", precision_score(y_test, y_pred, average='macro'))

    # Log model
    mlflow.sklearn.log_model(clf, "model")

    # Optionally log train data as artifact
    X_df.to_csv("X_train.csv", index=False)
    y_df.to_csv("y_train.csv", index=False)
    mlflow.log_artifact("X_train.csv")
    mlflow.log_artifact("y_train.csv")

    # Tags
    mlflow.set_tag("author", "jibran")
