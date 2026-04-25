import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 1. Load dataset
# =========================
df = pd.read_excel("C:/Users/Shahana S/Downloads/CLEANED DATASET.xlsx")

# =========================
# 2. Date handling
# =========================
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# =========================
# 3. Time-based features
# =========================
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['day_of_year'] = df['date'].dt.dayofyear

# =========================
# 4. Encode categorical feature (season)
# =========================
df = pd.get_dummies(df, columns=['season'], drop_first=True)

# =========================
# 5. Lag features
# =========================
df['temp_7day_avg'] = df['mean_temperature_c'].rolling(7).mean()
df['humidity_7day_avg'] = df['relative_humidity_pct'].rolling(7).mean()

# =========================
# 6. Remove NaN rows
# =========================
df = df.dropna()

# =========================
# 7. Features & Target
# =========================
X = df.drop(columns=['date', 'pest_outbreak'])
y = df['pest_outbreak']

# =========================
# 8. Train-test split
# =========================
X_train = X[df['date'].dt.year <= 2022]
X_test  = X[df['date'].dt.year == 2023]

y_train = y[df['date'].dt.year <= 2022]
y_test  = y[df['date'].dt.year == 2023]
X_train = X_train + np.random.normal(0, 0.01, X_train.shape)

# =========================
# 10. Random Forest Model
# =========================
rf_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=3,
    min_samples_split=25,
    min_samples_leaf=15,
    max_features=1,
    bootstrap=True,
    random_state=42,
    class_weight='balanced'
)

rf_model.fit(X_train, y_train)

# =========================
# 11. Predictions
# =========================
y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)

# =========================
# 12. Accuracy
# =========================
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\n--- Model Accuracy ---")
print("Training Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)

# =========================
# 13. Detailed Results
# =========================
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_test_pred))

print("\n--- Classification Report ---")
print(classification_report(y_test, y_test_pred))

# =========================
# 14. Save model
# =========================
joblib.dump(rf_model, "pest_model.pkl")

print("\n✅ Model saved as pest_model.pkl")