import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")   # or your remote server

# Set experiment once at the top
mlflow.set_experiment("Two_stage_pipeline")
# mlflow.set_tracking_uri("http:/localhost:5000")
# mlflow.set_tracking_uri("http://localhost:5000")  
print("Starting preprocessing...")
preprocess_stage = mlflow.run(
    uri="./",
    entry_point="preprocess",
    env_manager="local"
)

print(f"✅ Preprocessing completed! Run ID: {preprocess_stage.run_id}")

print("Starting training...")
model_train_stage = mlflow.run(
    uri="./",
    entry_point="train",
    env_manager="local",
    parameters={"run_id": preprocess_stage.run_id}
)

print(f"✅ Training completed! Run ID: {model_train_stage.run_id}")
print("🎉 Pipeline completed successfully!")