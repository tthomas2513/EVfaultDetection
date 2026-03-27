# 1. Importing Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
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

# 5. Feature Scaling (VERY IMPORTANT for MLP)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 6. Building MLP Model (Neural Network)
mlp_classifier = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # 2 hidden layers
    activation='relu',
    solver='adam',
    alpha=0.0005,                 # L2 regularization
    learning_rate_init=0.001,
    max_iter=800,
    random_state=42,
    early_stopping=True            # stops when validation stops improving
)

# Training the model
mlp_classifier.fit(x_train_scaled, y_train)

# 7. Predicting new instances based on the created model
y_predicted = mlp_classifier.predict(x_test_scaled)

# 8. Evaluating the classification
labels = sorted(y.unique())

con_mtx = pd.DataFrame(
    confusion_matrix(y_test, y_predicted, labels=labels),
    columns=[f"Pred: {c}" for c in labels],
    index=[f"Act: {c}" for c in labels]
)

print(con_mtx, "\n"*2)
print(confusion_matrix(y_test, y_predicted, labels=labels))
print(classification_report(y_test, y_predicted, labels=labels, zero_division=0))
