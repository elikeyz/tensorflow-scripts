import tensorflow as tf
import matplotlib.pyplot as plt

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

model = tf.keras.models.Sequential([
  tf.keras.layers.Input(shape=(28, 28)),
  tf.keras.layers.Flatten(),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(10)
])

predictions = model(x_train[:1]).numpy()

probabilities = tf.nn.softmax(predictions)

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
initial_loss = loss_fn(y_train[:1], predictions).numpy()

model.compile(optimizer='adam',
              loss=loss_fn,
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5)

model.evaluate(x_test, y_test, verbose=2)

probability_model = tf.keras.Sequential([
  model,
  tf.keras.layers.Softmax()
])

# Get predictions for first 5 test images
predictions = probability_model(x_test[:5])

# Create a figure with 5 subplots
plt.figure(figsize=(15, 3))
for i, prediction in enumerate(predictions):
    # Get the predicted digit and its confidence
    predicted_digit = tf.argmax(prediction).numpy()
    confidence = prediction[predicted_digit].numpy() * 100
    actual_digit = y_test[i]

    # Create subplot
    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    color = 'green' if predicted_digit == actual_digit else 'red'
    plt.title(f'Pred: {predicted_digit}\nTrue: {actual_digit}\nConf: {confidence:.1f}%', color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()

# Print detailed probabilities
for i, prediction in enumerate(predictions):
    print(f"\nDetailed probabilities for Image {i+1}:")
    print(f"True digit: {y_test[i]}")
    print(f"Predicted digit: {tf.argmax(prediction).numpy()}")
    print("Probabilities for each digit:")
    for digit, prob in enumerate(prediction.numpy()):
        print(f"  Digit {digit}: {prob*100:.2f}%")
