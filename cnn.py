import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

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
Y = pd.get_dummies(data['pen_sr']).values

# Reshape input data for CNN (assuming a 1D convolutional network)
X = X.reshape((X.shape[0], X.shape[1], 1))

# CNN Model
model = Sequential()
model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X.shape[1], 1)))
model.add(MaxPooling1D(pool_size=2))
model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(units=50, activation='relu'))
model.add(Dropout(0.5))  # Dropout for regularization
model.add(Dense(units=Y.shape[1], activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for train_index, test_index in skf.split(X, Y.argmax(axis=1)):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = Y[train_index], Y[test_index]
    
    # Training the Model
    model.fit(X_train, y_train, batch_size=32, epochs=100, verbose=0)
    
    # Evaluating the Model
    scores = model.evaluate(X_test, y_test, verbose=0)
    cv_scores.append(scores[1] * 100)

print("Cross-validation Accuracy: %.2f%% (+/- %.2f%%)" % (np.mean(cv_scores), np.std(cv_scores)))

# Classification Report
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)
print(classification_report(y_true, y_pred_classes))
