import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.utils import to_categorical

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
Y = to_categorical(data['pen_sr'].values)

# Standardize the features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape input data for RNN (assuming a 1D sequence)
X = X.reshape((X.shape[0], X.shape[1], 1))

# Define the RNN model function
def create_rnn_model(input_shape, output_dim):
    model = Sequential()
    model.add(LSTM(50, input_shape=input_shape, activation='relu', return_sequences=True))
    model.add(Dropout(0.5))
    model.add(LSTM(50, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(output_dim, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Cross-validation setup
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for train_index, test_index in skf.split(X, Y.argmax(axis=1)):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = Y[train_index], Y[test_index]
    
    # Create the model
    model = create_rnn_model(input_shape=(X_train.shape[1], 1), output_dim=Y.shape[1])
    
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
