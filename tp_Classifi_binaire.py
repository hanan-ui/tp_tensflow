import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Chargement et préparation des données
data = pd.read_csv('diabetes.csv')
cols_indique = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_indique] = data[cols_indique].replace(0, np.nan)

data.fillna(data.mode().iloc[0], inplace=True)
X = data.drop('Outcome', axis=1).values.astype(np.float32)
y = data['Outcome'].values.astype(np.float32)

# 2. Standardisation
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 3. Train / Val / Test split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2,
                                                  stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25,
                                                  stratify=y_temp, random_state=42)

# 4. SMOTE pour corriger le déséquilibre
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)

# 5. Construction du modèle TensorFlow
model = models.Sequential([
    layers.Input(shape=(X_res.shape[1],)),
    layers.Dense(16, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 6. Entraînement avec early stopping
history = model.fit(X_res, y_res, epochs=100, batch_size=32,
                    validation_data=(X_val, y_val),
                    callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
                    verbose=1)

# 7. Évaluation sur le test set
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc * 100:.2f}%")

# 8. Prédictions et métriques
y_pred_prob = model.predict(X_test).ravel()
y_pred = (y_pred_prob >= 0.5).astype(int)

from sklearn.metrics import classification_report, confusion_matrix
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

# 9. Visualisations
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
plt.title("Matrice de confusion – test")
plt.xlabel("Prédits")
plt.ylabel("Réels")
plt.show()

# Courbes de performance
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

ax[0].plot(history.history['accuracy'], label='Acc entraînement')
ax[0].plot(history.history['val_accuracy'], label='Acc validation')
ax[0].set_title("Précision")
ax[0].set_xlabel("Époque")
ax[0].legend()

ax[1].plot(history.history['loss'], label='Perte entraînement')
ax[1].plot(history.history['val_loss'], label='Perte validation')
ax[1].set_title("Perte")
ax[1].set_xlabel("Époque")
ax[1].legend()

plt.show()
