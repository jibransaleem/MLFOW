import mlflow
import pandas as pd
import  numpy as np
from sklearn.tree import DecisionTreeClassifier
from mlflow.models import infer_signature
from mlflow import MlflowClient
import os

mlflow.set_tracking_uri("http://localhost:5000")
exp_name=  "new_exp"
if not mlflow.get_experiment_by_name(exp_name):
    mlflow.set_experiment(exp_name)
class CustomClassifer(mlflow.pyfunc.PythonModel):
    def __init__(self ):
        self.model = DecisionTreeClassifier()
        
    def fit(self,x , y):
        self.model.fit(x,y)
    def predict(self , context  , x , params=None):
        return_probab = True
        threshold = 0.5
        if params:
            if params['threshold']:
                threshold = params["threshold"]                
            if params['return_probab']:
                return_probab = params['return_probab']
        
        pred = self.model.predict_proba(x)[:,1]
        if return_probab:
            return pd.DataFrame({"Probabs":pred})
        inf = (pred>=threshold).astype("int")
        return pd.DataFrame({"Probabs":pred , "pred":inf})
#task1: save a model in local  then register it

x_train = pd.DataFrame({
    "x1": [2,4,6,8],
    "x2" : [10 ,3 , 24 , 7]
})
y_train = [1,0,1,0]
model = CustomClassifer()
model.fit(x_train , y_train)
parent = os.getcwd()
model_dir = os.path.join(parent , "Models")
os.makedirs(model_dir , exist_ok=True)
# saving model into the local folder created by me
# mlflow.pyfunc.save_model(path  = model_dir , python_model=model)

# loading the model from the directory
clf = mlflow.pyfunc.load_model("Models")
print(clf)
example_input = pd.DataFrame({
    "x1":[10,6],
    "x2":[2,3]
})
example_params ={
    "threshold":0.5,
    "return_probab" :True
}
signature = infer_signature(model_input=example_input , params=example_params)
mlflow.pyfunc.log_model(artifact_path="Custom_model" , signature=signature , python_model=model)
pred= clf.predict(pd.DataFrame({"x1":[1,2,3],"x2":[4,5,6]}) , params={"return_probab":False})
print(pred)


#task 2: logs a model in server trakcing then register it


# filter_string = "name = 'my-model'"
# filtering  = mlflow.search_registered_models(filter_string=filter_string)
# print(filtering)
# 
# model_uri = None
# with mlflow.start_run() as run:
#     model_info = mlflow.pyfunc.log_model(
#         artifact_path="Custom model classifer",
#         signature=signature,
#         python_model=model,
#         registered_model_name="custom classifier"
#     )
#     model_uri = model_info.model_uri
# loaded_model = mlflow.pyfunc.load_model(model_uri)

# creating an mlflow reg name
# creating an empty register model in registry
# creating by low level mlflow api
# client = mlflow.MlflowClient()
# client.create_registered_model(name= "my-mode")
# # creating an empty register model in registry
# mlflow.register_model(name="my-mode" ,model_uri= model_uri)