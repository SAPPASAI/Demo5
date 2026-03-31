import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

data = pd.read_csv('../Data/cell_samples.csv')
print(data.head(10))
print(data.info())
data = data[pd.to_numeric(data['BareNuc'], errors='coerce').notnull()]
print(data.info())
data['BareNuc'] = data['BareNuc'].astype(int)
print(data.info())
features_df = data[['Clump', 'UnifSize', 'UnifShape', 'MargAdh', 'SingEpiSize',
       'BareNuc', 'BlandChrom', 'NormNucl', 'Mit']]
X = np.asarray(features_df)

# Dependent var
y= np.array(data['Class'])
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

RandomForestClassifier = RandomForestClassifier(n_estimators=100, random_state=42)
RandomForestClassifier.fit(x_train, y_train)
y_pred = RandomForestClassifier.predict(x_test)
print(classification_report(y_test, y_pred))
print("Random Forest Classifier Accuracy: ", RandomForestClassifier.score(x_test, y_test))

# Save the model
joblib.dump(RandomForestClassifier, '../Models/cancer_cell_classifier.pkl')