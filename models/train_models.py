import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# 1. Load Data
data = pd.read_csv("../data/mldata.csv") 

# 2. Clean Data
if "Unnamed: 32" in data.columns:
    data.drop("Unnamed: 32", axis=1, inplace=True)
data.drop(['id'], axis=1, inplace=True)

# 3. Encode and Split
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scale and SAVE SCALER (This fixes the app error)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
joblib.dump(scaler, "scaler.pkl")

# 5. Define 6 Models
models = {
    "logistic_regression": LogisticRegression(),
    "decision_tree": DecisionTreeClassifier(),
    "knn": KNeighborsClassifier(),
    "naive_bayes": GaussianNB(),
    "random_forest": RandomForestClassifier(),
    "gradient_boosting": GradientBoostingClassifier()
}

# 6. Train and Save loop
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    joblib.dump(model, f"{name}.pkl")

print("✅ Successfully saved 6 models and scaler.pkl!")