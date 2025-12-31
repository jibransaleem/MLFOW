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
    exp = client.create_experiment(exp_name)

exp_id = exp.experiment_id
print(exp)

class MyModel(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.model = LogisticRegression()
        
    def fit(self, x, y):
        self.model.fit(x, y)
        
    def predict(self, context, x, params=None):
        threshold = 0.5
        max_iter = 1000
        if params:
            if params['threshold']:
                threshold = params.get("threshold", threshold)
                
        predicted_probab = self.model.predict_proba(x)[:, 1]   
        predicted = (predicted_probab >= threshold).astype("int")
        return pd.Series(predicted, name="prediction")


runs = mlflow.search_runs([exp_id])
print(pd.DataFrame({"id":runs['run_id']  ,"accu":runs['metrics.accuracy_score']}))
# reg = client.create_registered_model(name="Mymodel")
run_id_= "139d0f348a4946f3a34a25880765b35c"
model_uri = "models:/Mymodel/Staging"
filter_query = "metrics.accuracy_score > 0.3"
res = mlflow.search_runs([exp_id] , filter_string=filter_query)

clf = mlflow.pyfunc.load_model("models:/Mymodel/Production")
print(clf)
from mlflow import MlflowClient

client = MlflowClient()

client.transition_model_version_stage(
    name="Mymodel",
    version=2,       # your latest version
    stage="Production",
    archive_existing_versions=True  # optional, set True to archive old Production
)

print("Version 2 is now in Production")

# run_path =f"runs:/{run_id_}/My-Model"
# # model_version =mlflow.register_model(model_uri=model_uri ,name="Mymodel")
# # print(f"Registered model version: {model_version.version}")
# filter_query = "name LIKE 'Mymodel%'"
# res = mlflow.search_registered_models(filter_string=filter_query)
# print(res)
# client.transition_model_version_stage(name="Mymodel" , version=2 , stage="Production")
# x_train = pd.DataFrame({"x1": np.arange(0, 11), "x2": np.arange(20, 31)})
# y_train = np.ones(x_train.shape[0], dtype=int)
# y_train[np.arange(0, 11, 2)] = 0

# # Train model
# model = MyModel()
# model.fit(x_train, y_train)

# # Create signature (input & output)
# input_example = x_train
# output_example = pd.Series(model.model.predict(x_train), name="prediction")
# signature = infer_signature(model_input=input_example, model_output=output_example)

# for i in range(1,11):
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
#         clf = mlflow.pyfunc.load_model(model_uri=model_info.model_uri)
#         predictions = clf.predict(x_test, params={"threshold": round(math.exp(i),1)})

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
