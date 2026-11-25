import joblib
import pandas as pd

# Load the saved machine learning model
saved_model = joblib.load("models/network_model.pkl")

# Retrieve the model and its required features
model = saved_model["model"]
features = saved_model["features"]

# Create an example network flow
traffic = pd.DataFrame([{
    "Destination Port": 80,
    "Flow Duration": 1200,
    "Total Fwd Packets": 10,
    "Total Backward Packets": 8,
    "Flow Bytes/s": 5000
}])

# Ensure the features match the training data
traffic = traffic[features]

# Predict whether the traffic is normal or suspicious
prediction = model.predict(traffic)

# Display the prediction
if prediction[0] == 0:
    print("Normal network traffic")
else:
    print("Suspicious network traffic detected")