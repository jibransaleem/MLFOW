# import mlflow
# from mlflow import MlflowClient

# # Set tracking URI
# mlflow.set_tracking_uri("http://localhost:5000")

# client = MlflowClient()
# exp_name = "My exp"

# # Get or create experiment
# exp = client.get_experiment_by_name(exp_name)
# if exp is None:
#     exp_id = client.create_experiment(exp_name)
# else:
#     exp_id = exp.experiment_id
# client.set_experiment_tag(
#     experiment_id=exp_id,
#     key="description",
#     value="first experiment"
# )

# print("Experiment ID:", exp_id)

# # Start run
# with mlflow.start_run(experiment_id=exp_id):
#     mlflow.log_param("epochs", 100)
import mlflow

exp_name =  "my-ml"
exp_id = mlflow.create_experiment(exp_name)
print(exp_id)