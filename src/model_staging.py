import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
import pandas as pd
from mlflow import MlflowClient
import numpy as np
import math

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

exp_name = "MyExperiment"
exp = client.get_experiment_by_name(exp_name)
if not exp:
    exp_id = client.create_experiment(exp_name)
else:
    exp_id = exp.experiment_id

# print(f"Experiment ID: {exp_id}")

# class MyModel(mlflow.pyfunc.PythonModel):
#     def __init__(self):
#         self.model = LogisticRegression()
    
#     def fit(self, x, y):
#         self.model.fit(x, y)
    
#     def predict(self, context, x, params=None):
#         threshold = 0.5
#         if params:
#             threshold = params.get("threshold", threshold)
#         predicted_probab = self.model.predict_proba(x)[:, 1]
#         predicted = (predicted_probab >= threshold).astype("int")
#         return pd.Series(predicted, name="prediction")



mlflow.projects.run(uri="")
# # Step 1: Train and log models
# x_train = pd.DataFrame({"x1": np.arange(0, 11), "x2": np.arange(20, 31)})
# y_train = np.ones(x_train.shape[0], dtype=int)
# y_train[np.arange(0, 11, 2)] = 0

# model = MyModel()
# model.fit(x_train, y_train)

# input_example = x_train
# output_example = pd.Series(model.model.predict(x_train), name="prediction")
# signature = infer_signature(model_input=input_example, model_output=output_example)

# # Log multiple runs
# for i in range(1, 11):
#     run_object = client.create_run(exp_id)
#     run_id = run_object.info.run_id
    
#     with mlflow.start_run(run_id=run_id):
#         model_info = mlflow.pyfunc.log_model(
#             artifact_path="My-Model",
#             python_model=model,
#             signature=signature
#         )
        
#         # Test data
#         x_test = pd.DataFrame({"x1": np.arange(40, 51), "x2": np.arange(90, 101)})
#         predictions = model.predict(None, x_test, params={"threshold": round(math.exp(i), 1)})
        
#         # Evaluation
#         y_test = np.ones(x_test.shape[0], dtype=int)
#         y_test[np.arange(0, x_test.shape[0], 2)] = 0
#         y_test = pd.Series(y_test, name="y")
#         eval_data = pd.concat([x_test, y_test], axis=1)
        
#         res = mlflow.evaluate(
#             model=model_info.model_uri,
#             data=eval_data,
#             targets="y",
#             model_type="classifier",
#             evaluators=["default"]
#         )

# # Step 2: Register the best model
# runs = mlflow.search_runs([exp_id])
# print("\nAll runs:")
# print(pd.DataFrame({"id": runs['run_id'], "accu": runs['metrics.accuracy_score']}))

# # Get the best run
# best_run = runs.loc[runs['metrics.accuracy_score'].idxmax()]
# best_run_id = best_run['run_id']

# print(f"\nBest run ID: {best_run_id}")

# # Step 3: Register the model
# run_path = f"runs:/{best_run_id}/My-Model"

# # Create registered model (only needed once)
# try:
#     client.create_registered_model(name="Mymodel")
#     print("Created registered model 'Mymodel'")
# except Exception as e:
#     print(f"Model already exists: {e}")

# # Register the best model
# model_version = mlflow.register_model(model_uri=run_path, name="Mymodel")
# print(f"Registered model version: {model_version.version}")

# # Step 4: Transition to Production
# client.transition_model_version_stage(
#     name="Mymodel",
#     version=model_version.version,
#     stage="Production",
#     archive_existing_versions=True
# )
# print(f"Version {model_version.version} is now in Production")

# # Step 5: Load and use the Production model
# clf = mlflow.pyfunc.load_model("models:/Mymodel/Production")
# print("\nLoaded Production model:")
# print(clf)

# # Make predictions
# x_new = pd.DataFrame({"x1": [5, 10], "x2": [25, 30]})
# predictions = clf.predict(x_new, params={"threshold": 0.5})
# print("\nPredictions:", predictions)
# # Serve the Production model

# # Or serve a specific versiona
