import tensorflow as tf
import numpy as np

# Données XOR
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([[0], [1], [1], [0]], dtype=np.float32)

# Définition du modèle
model = tf.keras.Sequential([
    tf.keras.layers.Dense(3, input_shape=(2,), activation='relu', name='hidden_layer'),
    tf.keras.layers.Dense(1, activation='sigmoid', name='output_layer')
])

# Compilation du modèle
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
              loss='mean_squared_error',
              metrics=['accuracy'])

# Entraînement
model.fit(X, y, epochs=1000, verbose=0)  # verbose=0 pour ne pas spammer l'affichage

# Évaluation
print("\nÉvaluation finale :")
loss, accuracy = model.evaluate(X, y, verbose=0)
print(f"Loss : {loss:.4f} | Accuracy : {accuracy * 100:.2f}%")

# Prédictions
print("\nPrédictions sur XOR :")
predictions = model.predict(X)
for i in range(len(X)):
    x_input = X[i]
    prob = predictions[i][0]
    pred_class = int(prob >= 0.5)
    print(f"Entrée : {x_input} | Probabilité : {prob:.4f} | Prédit : {pred_class} | Attendu : {int(y[i][0])}")
