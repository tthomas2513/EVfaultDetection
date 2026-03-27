# 1. Importing Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 2. Importing Data
data = pd.read_csv("NEV_fault_dataset.csv")

# 3. Dividing features from class
target_col = "Fault Label"
x = data.drop(columns=[target_col])
y = data[target_col]

# 4. Splitting the dataset into test and train
(x_train, x_test, y_train, y_test) = train_test_split(
    x, y,
    train_size=0.7,
    random_state=42,
    stratify=y
)

# 5. Building Random Forest Model (Decision Tree-based)
rf_classifier = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

# Training the model
rf_classifier.fit(x_train, y_train)

# 6. Predicting new instances based on the created model
y_predicted = rf_classifier.predict(x_test)

# 7. Evaluating the classification
labels = sorted(y.unique())

con_mtx = pd.DataFrame(
    confusion_matrix(y_test, y_predicted, labels=labels),
    columns=[f"Pred: {c}" for c in labels],
    index=[f"Act: {c}" for c in labels]
)

print(con_mtx, "\n"*2)
print(confusion_matrix(y_test, y_predicted, labels=labels))
print(classification_report(y_test, y_predicted, labels=labels))
