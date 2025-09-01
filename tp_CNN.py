import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# Appliquer une convolution 2D avec TensorFlow
def apply_tf_convolution(image, kernel):
    kernel_size = kernel.shape[0]
    kernel = tf.convert_to_tensor(kernel, dtype=tf.float32)
    kernel = tf.reshape(kernel, (kernel_size, kernel_size, 1, 1))  # [H, W, in_channels, out_channels]

    if len(image.shape) == 2:  # Grayscale
        image = image[..., np.newaxis]

    image_tensor = tf.convert_to_tensor(image[np.newaxis, ...], dtype=tf.float32)  # [1, H, W, C]
    output = tf.nn.conv2d(image_tensor, kernel, strides=1, padding='SAME')
    output = tf.squeeze(output).numpy()
    return np.clip(output, 0, 255).astype(np.uint8)

def display_images(original, filtered, title):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Image originale")
    plt.imshow(original, cmap='gray' if len(original.shape) == 2 else None)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(title)
    plt.imshow(filtered, cmap='gray' if len(filtered.shape) == 2 else None)
    plt.axis('off')
    plt.show()

# Définir les noyaux
blur_kernel = np.ones((3, 3), dtype=np.float32) / 9

sobel_horizontal = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

sobel_vertical = np.array([
    [-1, -2, -1],
    [0,  0,  0],
    [1,  2,  1]
], dtype=np.float32)

sharpen_kernel = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=np.float32)

edge_detection_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=np.float32)

np.random.seed(42)
random_kernel = np.random.randn(3, 3).astype(np.float32)

filters = {
    "Filtre de flou": blur_kernel,
    "Filtre Sobel Horizontal": sobel_horizontal,
    "Filtre Sobel Vertical": sobel_vertical,
    "Filtre de détection de contours": edge_detection_kernel,
    "Filtre aléatoire": random_kernel
}

def process_and_save(image_path, is_gray=False):
    if is_gray:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    assert image is not None, f"Erreur : image non chargée - {image_path}"

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    for name, kernel in filters.items():
        if is_gray:
            filtered = apply_tf_convolution(image, kernel)
        else:
            filtered_channels = []
            for c in range(3):
                filtered_c = apply_tf_convolution(image[:, :, c], kernel)
                filtered_channels.append(filtered_c)
            filtered = np.stack(filtered_channels, axis=-1)

        display_images(image, filtered, f"{name} ({'Gris' if is_gray else 'RGB'})")

        # Sauvegarde
        out_name = f"{base_name}_{name.lower().replace(' ', '_')}_{'gray' if is_gray else 'rgb'}.jpg"
        if not is_gray:
            filtered = cv2.cvtColor(filtered, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_name, filtered)


# Image principale
process_and_save("Vd-Orig.png", is_gray=True)
process_and_save("Vd-Orig.png", is_gray=False)

# Images test
process_and_save("testgris.png", is_gray=True)
process_and_save("testRGB.png", is_gray=False)


