import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/churn.csv")

print("Dataset Loaded Successfully")
print(df.head())
# Drop ID column
df.drop("CustomerID", axis=1, inplace=True)

# Convert TotalCharges to numeric



print("Data Cleaning Completed")

# Encode categorical variables
for column in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])

print("Categorical Encoding Completed")

# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training Models...")

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

print("\nLogistic Regression Results:")
print(classification_report(y_test, pred_lr))

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

print("\nRandom Forest Results:")
print(classification_report(y_test, pred_rf))

# Save model
joblib.dump(rf, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("\nModel saved successfully in model/ folder")