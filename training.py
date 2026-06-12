# imports 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# scikit-learn tools 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
  


# sorting data  into tables step 2
df = pd.read_csv('Percept1.csv', sep=';', header=None, names=['feature1', 'feature2', 'target'])

print("Shape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))
print("\nClass distribution:")
print(df['target'].value_counts())
print("\nBasic statistics:")
print(df.describe())

#data preparation step3 

X = df[['feature1', 'feature2']]
y = df['target']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # slit to training and testing
scaler = StandardScaler()     # normalisation
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
X = df[['feature1', 'feature2']]
y = df['target']




#Training
ppn = Perceptron(max_iter=1000, eta0=0.1, random_state=42)   # perceptron model
ppn.fit(X_train, y_train)   #training
y_pred = ppn.predict(X_test) # prediction

print("Predictions:", y_pred)
print("Actual:     ", y_test.values)

#accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100, "%")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Class 0', 'Class 1']))



