import matplotlib.pyplot as plt
import os
import re
import shutil
import string
import tensorflow as tf
import numpy as np
import random

from tensorflow.keras import layers
from tensorflow.keras import losses

# Download the dataset
url = 'https://storage.googleapis.com/download.tensorflow.org/data/stack_overflow_16k.tar.gz'

dataset = tf.keras.utils.get_file('stack_overflow_16k', url, untar=True, cache_dir='.', cache_subdir='')

dataset_dir = os.path.join(os.path.dirname(dataset), 'stack_overflow_16k')
# print('Dataset directory', dataset_dir)
# print('Dataset directory items:', os.listdir(dataset_dir)

train_dir = os.path.join(dataset_dir, 'train')
# sample_file = os.path.join(train_dir, 'csharp/0.txt')
# with open(sample_file) as f:
#   print(f.read())

batch_size = 64
seed = 42

raw_train_ds = tf.keras.utils.text_dataset_from_directory(
  'stack_overflow_16k/train',
  batch_size=batch_size,
  validation_split=0.2,
  subset='training',
  seed=seed
)

# for text_batch, label_batch in raw_train_ds.take(1):
#   for i in range(3):
#     print('Review:', text_batch.numpy()[i])
#     print('Label:', label_batch.numpy()[i])

# print('Label 0 corresponds to', raw_train_ds.class_names[0])
# print('Label 1 corresponds to', raw_train_ds.class_names[1])
# print('Label 2 corresponds to', raw_train_ds.class_names[2])
# print('Label 3 corresponds to', raw_train_ds.class_names[3])

raw_val_ds = tf.keras.utils.text_dataset_from_directory(
  'stack_overflow_16k/train',
  batch_size=batch_size,
  validation_split=0.2,
  subset='validation',
  seed=seed
)

raw_test_ds = tf.keras.utils.text_dataset_from_directory(
  'stack_overflow_16k/test',
  batch_size=batch_size
)

def custom_standardization(input_data):
  lowercase = tf.strings.lower(input_data)
  stripped_html = tf.strings.regex_replace(lowercase, '<br />', ' ')
  return stripped_html

vocab_size = 20000
sequence_length = 500

vectorize_layer = layers.TextVectorization(
  standardize=custom_standardization,
  max_tokens=vocab_size,
  output_mode='int',
  output_sequence_length=sequence_length
)

# Make a text-only dataset (without labels), then call adapt
train_text = raw_train_ds.map(lambda x, y: x)
vectorize_layer.adapt(train_text)

def vectorize_text(text, label):
  text = tf.expand_dims(text, -1)
  return vectorize_layer(text), label

text_batch, label_batch = next(iter(raw_train_ds))
first_post, first_label = text_batch[0], label_batch[0]
# print('Post', first_post)
# print('Label', raw_train_ds.class_names[first_label])
# print('Vectorized post', vectorize_text(first_post, first_label))

# print('372 ---> ', vectorize_layer.get_vocabulary()[372])
# print('2313 ---> ', vectorize_layer.get_vocabulary()[2313])
# print('16109 ---> ', vectorize_layer.get_vocabulary()[16109])
# print('19288 ---> ', vectorize_layer.get_vocabulary()[19288])

AUTOTUNE = tf.data.AUTOTUNE

train_ds = raw_train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = raw_val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = raw_test_ds.cache().prefetch(buffer_size=AUTOTUNE)

embedding_dim = 128

model = tf.keras.Sequential([
  vectorize_layer,
  layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
  layers.Dropout(0.3),
  layers.Conv1D(128, 5, activation='relu'),
  layers.Conv1D(128, 5, activation='relu'),
  layers.GlobalMaxPooling1D(),
  layers.Dense(128, activation='relu'),
  layers.Dropout(0.5),
  layers.Dense(4)
])

model.summary()

model.compile(
  loss=losses.SparseCategoricalCrossentropy(from_logits=True),
  optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
  metrics=['accuracy']
)

callbacks = [
  tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=2,
    restore_best_weights=True
  ),
  tf.keras.callbacks.ModelCheckpoint(
    'best_model.keras',
    monitor='val_loss',
    save_best_only=True
  )
]

epochs = 20
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs,
  callbacks=callbacks
)

loss, accuracy = model.evaluate(test_ds)

print('Loss: ', loss)
print('Accuracy: ', accuracy)

history_dict = history.history
# print(history_dict.keys())

# Class names from your dataset (should match your folder names / label order)
class_names = raw_test_ds.class_names

# Take a few random samples from the test dataset
num_samples = 5
test_samples = list(raw_test_ds.unbatch().take(200))  # Grab a chunk for sampling
random_samples = random.sample(test_samples, num_samples)

for text, label in random_samples:
    text = tf.expand_dims(text, axis=0)  # Add batch dimension
    preds = model.predict(text, verbose=0)

    # Since we used from_logits=True, apply softmax
    probs = tf.nn.softmax(preds[0]).numpy()
    pred_class = np.argmax(probs)
    confidence = probs[pred_class]

    print("Post:", text.numpy()[0].decode("utf-8"))
    print("True Label:", class_names[label.numpy()])
    print("Predicted Label:", class_names[pred_class])
    print("Confidence: {:.2f}".format(confidence))
    print("-" * 60)
