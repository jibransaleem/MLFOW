import pandas as pd
import joblib
import argparse
from sklearn.neighbors import KNeighborsClassifier
import mlflow
from mlflow import MlflowClient
mlflow.set_tracking_uri("http://127.0.0.1:5000")   # or your remote server

# Get the run_id of preprocessing stage

# mlflow.set_tracking_uri("http://localhost:5000")  
parser = argparse.ArgumentParser()
parser.add_argument("--run_id", type=str, required=True)
args_ = parser.parse_args()
pre_run_id = args_.run_id
uri = f"runs:/{pre_run_id}"

client = MlflowClient()
mlflow.set_experiment("Two_stage_pipeline")

class CustomModel(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.model = KNeighborsClassifier()

    def train(self, uri):
        # Load preprocessed data
        x_train = pd.read_csv(mlflow.artifacts.download_artifacts(f"{uri}/scaled_xtrain.csv"))
        y_train = pd.read_csv(mlflow.artifacts.download_artifacts(f"{uri}/y_train.csv"))
        y_train = y_train.iloc[:, 0]  # flatten to 1D

        # Fit model
        self.model.fit(x_train, y_train)

    def predict(self, model_input, uri):
        # Load scaler
        scaler_art = mlflow.artifacts.download_artifacts(f"{uri}/scale.pk")
        scaler_obj = joblib.load(scaler_art)

        # Transform input and predict
        xt = scaler_obj.transform(model_input)
        predicts = self.model.predict(xt)
        return pd.DataFrame({"pred": predicts})

# Train and log model
model = CustomModel()
model.train(uri)

with mlflow.start_run():
    mlflow.pyfunc.log_model(
        python_model=model,
        artifact_path="custom_model"
    )
