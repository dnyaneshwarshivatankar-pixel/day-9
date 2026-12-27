# SUPERVISED LEARNING: Decision Tree Classifier
# Predicts a class's next-semester waste segregation grade from 3 past scores

# 1. Import libraries
import joblib
import matplotlib
matplotlib.use("Agg")          # save plots to files
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             log_loss, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# 2. Load the data
df = pd.read_csv("waste_segregation_scores.csv")
print(df.head(10).to_string(index=False))
print("\nShape:", df.shape)
print(df["Next_Grade"].value_counts())

# 3. Separate features (input) and target (output)
features = ["Sem1", "Sem2", "Sem3"]
X = df[features]
y = df["Next_Grade"]

# 4. Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Algorithm model
model = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                               min_samples_leaf=8, random_state=42)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Test the model
y_pred = model.predict(X_test)
labels = ["Poor", "Average", "Good", "Excellent"]
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("\nTraining samples:", len(X_train), "| Testing samples:", len(X_test))
print("Training accuracy:", round(model.score(X_train, y_train), 4))
print("Testing accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Log loss         :", round(log_loss(y_test, model.predict_proba(X_test),
                                            labels=model.classes_), 4))
print("Macro recall     :", round(recall_score(y_test, y_pred, average="macro"), 4))
print("Batch size       : not used (tree trains on all", len(X_train), "rows at once)")
print("Tree depth:", model.get_depth(), "| Leaves:", model.get_n_leaves())
print("\n", classification_report(y_test, y_pred, labels=labels))
print("Confusion matrix (rows = actual, columns = predicted)")
print(pd.DataFrame(cm, index=labels, columns=labels))
print("\nDecision rules:")
print(export_text(model, feature_names=features))

# Example prediction for a new class
new = pd.DataFrame([[72, 76, 80]], columns=features)
print("Scores 72, 76, 80 -> average:", round(new.mean(axis=1)[0], 2),
      "| predicted next grade:", model.predict(new)[0])

# 8. Visualization
plt.figure(figsize=(22, 10))
plot_tree(model, feature_names=features, class_names=list(model.classes_),
          filled=True, rounded=True, fontsize=9)
plt.title("Decision Tree")
plt.savefig("decision_tree.png", dpi=130, bbox_inches="tight")
plt.close()

ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# 9. Save the model
joblib.dump(model, "waste_model.pkl")
print("\nModel saved as waste_model.pkl")