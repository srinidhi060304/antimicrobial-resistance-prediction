import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Load and preprocess data
lab = LabelEncoder()
data = pd.read_csv('C:\\Users\\admin\\Desktop\\bio-end-sem\\archive\\metadata.csv')

for i in data.columns.values:
    data[i] = lab.fit_transform(data[i])

for i in data.columns.values:
    if data[i].skew() > 0:
        data[i] = data[i].fillna(data[i].mean())
    elif data[i].skew() < 0:
        data[i] = data[i].fillna(data[i].median())

# Define features and target
X = data[['Tetracycline', 'Penicillin', 'azm_mic', 'tet_sr', 'log2_tet_mic', 'log2_pen_mic',
          'tet_mic', 'pen_mic', 'Beta.lactamase', 'Azithromycin', 'cip_mic',
          'log2_azm_mic', 'log2_cip_mic', 'cip_sr', 'Ciprofloxacin']].values
Y = data['pen_sr'].values

# Cross-validation setup
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

# Create a pipeline with StandardScaler and SVM
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', probability=True, random_state=42))
])

for train_index, test_index in skf.split(X, Y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = Y[train_index], Y[test_index]
    
    # Training the Model
    pipeline.fit(X_train, y_train)
    
    # Evaluating the Model
    score = pipeline.score(X_test, y_test)
    cv_scores.append(score * 100)

print("Cross-validation Accuracy: %.2f%% (+/- %.2f%%)" % (np.mean(cv_scores), np.std(cv_scores)))

# Classification Report
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))
