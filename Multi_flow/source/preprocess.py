import numpy as np
import pandas as pd
import joblib
from util import MyLogger
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
import mlflow

# Set experiment
mlflow.set_experiment("Two_stage_pipeline")

mlflow.set_tracking_uri("http://localhost:5000")  
# mlflow.set_tracking_uri("http://127.0.0.1:5000/\")   # or your remote server

# Logger
ob = MyLogger(file_name="preprocess", logger_name="Preprocessor") 
logger = ob.custom_logger()

def load_data():
    logger.info("Data loading process is starting")
    path = r"C:/Users/Z.S computers/Desktop/ab/Multi_flow/data/exp.csv"
    try:
        df = pd.read_csv(path)
        logger.info("Data loaded successfully")
        return df
    except Exception as e:
        logger.error(f"Data loading failed: {e}")
        raise

def preprocess():
    df = load_data()
    logger.info("Data loaded to preprocess successfully")

    parent_dir = r"C:/Users/Z.S computers/Desktop/ab/Multi_flow/data"
    serialize_path = r"C:/Users/Z.S computers/Desktop/ab/Multi_flow/serialize_objects"

    x, y = df.iloc[:, :-1], df.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=12
    )
    logger.info(f"Data split into train/test with ratio=0.2")

    # Scale features
    scaler = StandardScaler()
    scaler.fit(x_train)

    scaled_xtrain = pd.DataFrame(scaler.transform(x_train), columns=x_train.columns)
    scaled_xtest = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)

    # Save CSVs
    scaled_xtrain.to_csv(os.path.join(parent_dir, "scaled_xtrain.csv"), index=False)
    scaled_xtest.to_csv(os.path.join(parent_dir, "scaled_xtest.csv"), index=False)
    y_train.to_csv(os.path.join(parent_dir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(parent_dir, "y_test.csv"), index=False)

    # Save scaler
    os.makedirs(serialize_path, exist_ok=True)
    scaler_path = os.path.join(serialize_path, "scale.pk")
    joblib.dump(scaler, scaler_path)

    logger.info("All preprocessing artifacts saved successfully")
    return parent_dir, scaler_path

# Execute and log (no nested run, no if __name__)
with mlflow.start_run():
    parent_dir, scaler_path = preprocess()
    
    mlflow.log_artifact(os.path.join(parent_dir, "scaled_xtrain.csv"))
    mlflow.log_artifact(os.path.join(parent_dir, "scaled_xtest.csv"))
    mlflow.log_artifact(os.path.join(parent_dir, "y_train.csv"))
    mlflow.log_artifact(os.path.join(parent_dir, "y_test.csv"))
    mlflow.log_artifact(scaler_path)
    
    logger.info("All artifacts logged to MLflow")