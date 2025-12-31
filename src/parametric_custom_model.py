import pandas as pd
import numpy as np
import mlflow
from mlflow.models import infer_signature
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("exp_a")
class CustomClassifer(mlflow.pyfunc.PythonModel):
    def __init__(self ):
        self.model = LogisticRegression()
        self.scaler = StandardScaler()
    def fit(self ,x , y):
        x_scale = self.scaler.fit_transform(x)
        self.model.fit(x_scale , y)
    def predict(self ,context,x  ,params=None):
        #defaults 
        threshold = 0.5
        return_probab=False
        if params  :
            if params["threshold"] :
                threshold = params["threshold"]
            if  params['return_probab']:
                return_prob = params['return_probab']
       
        scaled =  self.scaler.transform(x)
        probabs= self.model.predict_proba(scaled)[:,1]        
        if return_probab :
            return pd.DataFrame({"probabilties":probabs})
        pred = (probabs>=threshold).astype("int")
        return pd.DataFrame({"probab":probabs ,  "pred" : pred})
# Example training data
X_train = pd.DataFrame({
    "income": [30, 60, 90, 120],
    "debt": [10, 20, 10, 30]
})
y_train = [0, 0, 1, 1]

model = CustomClassifer()
model.fit(X_train, y_train)
example_input = pd.DataFrame({
    "income": [50, 80],
    "debt": [15, 25]
})

example_params = {
    "threshold": 0.5,
    "return_probab": False
}

signature = infer_signature(
    model_input=example_input,
    params=example_params
)
with mlflow.start_run():
    model_info = mlflow.pyfunc.log_model(
        artifact_path="credit_risk_model",
        python_model=model,
        signature=signature
    )
loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)

print(loaded_model.predict(
    example_input,
    params={"threshold": 0.5}
))
print("****************")


print(loaded_model.predict(
    example_input,
    params={"threshold": 0.2}
))