import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
import pandas as pd
from mlflow import MlflowClient
import numpy as np
import math
# mlflow.set_tracking_uri("http://localhost:5000")
# client = MlflowClient()
# clf = mlflow.pyfunc.load_model("models:/Mymodel/Production")
# print(clf)