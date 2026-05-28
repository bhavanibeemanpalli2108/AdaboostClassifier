from sklearn.ensemble import AdaBoostClassifier
import pickle
import os

from src.preprocessing import X_train, y_train

# Create model
model = AdaBoostClassifier(
    n_estimators=200,
    random_state=42
)


# Train model
model.fit(X_train, y_train)

# Save model
os.makedirs('artifacts', exist_ok=True)
with open('artifacts/model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained successfully")
