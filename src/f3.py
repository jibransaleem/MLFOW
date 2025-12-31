import mlflow
from mlflow import MlflowClient

client = MlflowClient(tracking_uri="http://localhost:5000")
#crearing exp
exp_name ="jibran"
# exp = client.create_experiment(exp_name)

# getting exp by name
id_ = None

if client.get_experiment_by_name(exp_name):
    id_ = client.get_experiment_by_name(exp_name).experiment_id
else:
    exp = client.create_experiment(exp_name)
    id_ = exp.experiment_id
print(id_)
#q1
#client.get_experiment_by_id(7)    

# get total experiments perfomed
# List all experiments
all_exps = client.search_experiments()  # returns list of Experiment objects
# for e in all_exps:
#     print(f"ID: {e.experiment_id}, Name: {e.name}, Status: {e.lifecycle_stage}")
    # 
# client.set_experiment_tag(experiment_id="7", key="purpose", value="testing")
# 
# all_exp = client.search_experiments()
# for e in all_exp:
#     print(e.experiment_id)

# creating run if
# unique for each run
run = client.create_run(id_)
run_id= run.info.run_id

# get all runs
runs = client.search_runs([id_] )
if len(runs) == 0 :
    print("no runs")
else:
    print("no of runs " , len(runs))
client.log_metric(run_id= run_id,key="Acuu" , value=0.4)
client.log_param(run_id=run_id ,key="prm" , value="epochs" )
client.set_tag(run_id=run_id , key="adas" , value="Adsa")

exp = client.search_experiments()
for e in exp:
    print(e.experiment_id)
    
#
runsss=client.search_runs(["7"])
for e in runsss:
    print(e.info.run_id)
    print(e.data.metrics)
    print(e.data.params)
    print(e.data.tags)
client.delete_experiment(experiment_id="3")
client.delete_run(run_id="6a9f1ed23f224d039209ef0cd0a079ba")
