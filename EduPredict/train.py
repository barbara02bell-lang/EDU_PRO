# STEP 1: Train the model.      Run: python train.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Read the data (395 real students)
data = pd.read_csv("students.csv")

# 2. Choose 5 inputs (X) and the answer (y)
X = data[["G1", "failures", "absences", "studytime", "goout"]]
y = data["G3"] < 10        # True = fail, because pass marks are 10 out of 20

# 3. Use 80% of the students for learning and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Train a Random Forest: 100 small decision trees that vote
model = RandomForestClassifier(n_estimators=100, max_depth=4,
                               class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# 5. Test it on students it has never seen
predicted = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predicted) * 100, 1), "%")
print("Rows = real pass/fail, columns = predicted pass/fail")
print(confusion_matrix(y_test, predicted))

# 6. Save the model so the website can use it
joblib.dump(model, "model.pkl")
