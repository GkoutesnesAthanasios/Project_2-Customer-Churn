# Project 2

# importing classification models 

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# importing testing models

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

# other libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("CustomerChurnClean.csv")

def df_inspection(df):  
 info = (df.info())
 describe = (df.describe())
 head10 = (df.head(10))

 return info, describe, head10

print(df_inspection(df))

# changing the data type of the column 'Churn'

df['Churn'] = (df['Churn'] == "Yes").astype(int)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()
print(df_inspection(df))

# data splitting 

y = df['Churn']
X = df.drop('Churn', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)

# models training

model_GaussianNB = GaussianNB()
model_DecisionTreeClassifier = DecisionTreeClassifier()
model_RandomForestClassifier = RandomForestClassifier(n_estimators=500, max_depth=20)
model_SVC = SVC(probability=True)
model_LogisticRegression = LogisticRegression(max_iter=1000) 
model_GaussianNB.fit(X_train, y_train)
model_DecisionTreeClassifier.fit(X_train, y_train)
model_RandomForestClassifier.fit(X_train, y_train)
model_SVC.fit(X_train, y_train)
model_LogisticRegression.fit(X_train, y_train)
model_GaussianNB_predicted = model_GaussianNB.predict(X=X_test)
model_DecisionTreeClassifier_predicted = model_DecisionTreeClassifier.predict(X=X_test)
model_RandomForestClassifier_predicted = model_RandomForestClassifier.predict(X=X_test)
model_SVC_predicted = model_SVC.predict(X=X_test)
model_LogisticRegression_predicted = model_LogisticRegression.predict(X=X_test)
GaussianNB_probs = model_GaussianNB.predict_proba(X_test)[:,1]
DecisionTree_probs = model_DecisionTreeClassifier.predict_proba(X_test)[:,1]
RandomForest_probs = model_RandomForestClassifier.predict_proba(X_test)[:,1]
SVC_probs = model_SVC.predict_proba(X_test)[:,1]
Logistic_probs = model_LogisticRegression.predict_proba(X_test)[:,1]

# evaluation of the models

def model_evaluation(y_true, y_predicted, y_probs, model_name, focus_on_recall):
 acc = accuracy_score(y_true, y_predicted)
 pre = precision_score(y_true, y_predicted)
 rec = recall_score(y_true, y_predicted)
 f1 = f1_score(y_true, y_predicted)
 model_name = model_name
 print("Accuracy:", acc)
 print("Precision:", pre)
 print("Recall:", rec)
 print("F1 Score:", f1)
 tn, fp, fn, tp = confusion_matrix(y_true, y_predicted).ravel()
 print("Confusion Matrix:\n", confusion_matrix(y_true, y_predicted))
 if acc >= 0.90 and (pre >= 0.90 or rec >= 0.90): print(model_name + " is suspicious model, probably overfitted")
 elif  acc >= 0.80 and (pre >= 0.80 or rec >= 0.80): print(model_name + " model is good")
 elif acc  >= 0.60 and (pre >= 0.60 or rec >= 0.60): print(model_name + " is a decent model")
 else: print(model_name + " is a weak model")
 if fn > fp and focus_on_recall == 1: print("Warning: Losing more positives (churning customers) than negatives (customers that you're catching)!")
 precision, recall, _ = precision_recall_curve(y_test, y_probs)
 pr_auc = average_precision_score(y_test, y_probs)

 # ROC
 fpr, tpr, _ = roc_curve(y_test, y_probs)
 roc_auc = roc_auc_score(y_test, y_probs)
 plt.figure(figsize=(12, 5))

 # ROC Curve
 plt.subplot(1, 2, 1)
 plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
 plt.plot([0, 1], [0, 1], linestyle="--")
 plt.xlabel("False Positive Rate")
 plt.ylabel("True Positive Rate (Recall)")
 plt.title(model_name + " ROC Curve")
 plt.legend()

 # Precision-Recall Curve
 plt.subplot(1, 2, 2)
 plt.plot(recall, precision, label=f"AP = {pr_auc:.2f}")
 plt.xlabel("Recall")
 plt.ylabel("Precision")
 plt.title(model_name + " Precision-Recall Curve")
 plt.legend()

 plt.tight_layout()
 plt.show()

model_evaluation(y_test, model_GaussianNB_predicted, GaussianNB_probs, "GaussianNB", 1)
model_evaluation(y_test, model_DecisionTreeClassifier_predicted, DecisionTree_probs, "DecisionTreeClassifier", 1)
model_evaluation(y_test, model_RandomForestClassifier_predicted, RandomForest_probs, "RandomForestClassifier", 1)
model_evaluation(y_test, model_SVC_predicted, SVC_probs, "SVC", 1)
model_evaluation(y_test, model_LogisticRegression_predicted, Logistic_probs, "LogisticRegression", 1)

# prediction

def model_prediction(X, model_name):
 model_predicted = model_name.predict(X= X)
 print(model_predicted)

model_prediction(X, model_GaussianNB)
model_prediction(X, model_DecisionTreeClassifier)
model_prediction(X, model_RandomForestClassifier)
model_prediction(X, model_SVC)
model_prediction(X, model_LogisticRegression)
