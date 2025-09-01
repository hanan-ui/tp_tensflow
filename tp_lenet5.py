import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import tensorflow as tf

# Load images and labels
def load_images_and_labels(data_dir, image_size=(64, 64)):
    images = []
    labels = []
    for label_dir in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label_dir)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img_resized = cv2.resize(img, image_size)
                    images.append(img_resized)
                    labels.append(label_dir)
    return np.array(images), labels

# Load data
data_dir = os.path.join(os.getcwd(), 'amhcd-data-64', 'tifinagh-images')
images, labels = load_images_and_labels(data_dir, image_size=(64, 64))

assert len(images) > 0, "Aucune image chargée."

# Encode labels
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

onehot_encoder = OneHotEncoder(sparse=False)
labels_onehot = onehot_encoder.fit_transform(labels_encoded.reshape(-1, 1))

# Normalize images
images = images.astype('float32') / 255.0

# Reshape to 4D for Conv2D: (num_samples, height, width, channels)
images = images.reshape(-1, 64, 64, 1)

# Split data
X_temp, x_test, y_temp, y_test = train_test_split(images, labels_onehot, test_size=0.2, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

input_shape = (64, 64, 1)
num_classes = y_train.shape[1]

# Build a fixed LeNet-5 model
def build_lenet(input_shape, num_classes):
    model = tf.keras.Sequential()

    # C1 - Convolution
    model.add(tf.keras.layers.Conv2D(filters=6, kernel_size=(5, 5), activation='tanh', input_shape=input_shape))
    # S2 - Average Pooling
    model.add(tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2)))

    # C3 - Convolution
    model.add(tf.keras.layers.Conv2D(filters=16, kernel_size=(5, 5), activation='tanh'))
    # S4 - Average Pooling
    model.add(tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2)))

    # C5 - Convolution
    model.add(tf.keras.layers.Conv2D(filters=120, kernel_size=(5, 5), activation='tanh'))

    # Flatten
    model.add(tf.keras.layers.Flatten())

    # FC6
    model.add(tf.keras.layers.Dense(units=84, activation='tanh'))

    # Output Layer
    model.add(tf.keras.layers.Dense(units=num_classes, activation='softmax'))

    return model

# Build and compile model
lenet = build_lenet(input_shape, num_classes)
lenet.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
epochs = 10
history = lenet.fit(x_train, y_train, epochs=epochs, batch_size=128, verbose=1, validation_data=(x_val, y_val))

# Evaluate model
loss, acc = lenet.evaluate(x_test, y_test)
print('Test Accuracy:', acc)

# Predict on one image and show it
image_index = 10  # change to a valid index
plt.imshow(x_test[image_index].reshape(64, 64), cmap='gray')
plt.title("True Label: " + str(np.argmax(y_test[image_index])))
plt.show()

# Make prediction
pred = lenet.predict(x_test[image_index].reshape(1, 64, 64, 1))
print("Predicted Label:", pred.argmax())
