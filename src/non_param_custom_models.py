from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import mlflow
import mlflow.pyfunc
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("custom models")
class CustomRegressor(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        
    def fit(self, x, y):
        x_scaled = self.scaler.fit_transform(x)
        self.model.fit(x_scaled, y)

    # ✅ correct signature
    def predict(self, context, model_input):
        x_scaled = self.scaler.transform(model_input)
        return self.model.predict(x_scaled)

# Data
data = pd.DataFrame({
    "size": [1000, 1500, 2000, 2500],
    "bedrooms": [2, 3, 3, 4],
    "price": [200000, 250000, 300000, 350000]
})

X = data[["size", "bedrooms"]]
y = data["price"]



# ✅ correct run usage
with mlflow.start_run() as run:
    custom_model = CustomRegressor()
    custom_model.fit(X, y)

    mlflow.pyfunc.log_model(
        artifact_path="custom-model",
        python_model=custom_model,
        input_example=X.head(2)
    )

    run_id = run.info.run_id

# Load model
loaded_model = mlflow.pyfunc.load_model(
    model_uri=f"runs:/{run_id}/custom-model"
)

# Predict
new_data = pd.DataFrame({
    "size": [1200, 1800],
    "bedrooms": [2, 3]
})

print(loaded_model.predict(new_data))
