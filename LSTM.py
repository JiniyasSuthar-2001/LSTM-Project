import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, LambdaCallback
import requests
import os

"""
Shakespeare Text Generation using LSTM
--------------------------------------
This script demonstrates how to train a character-level LSTM model on the Tiny Shakespeare dataset.
It includes:
1. Data Preprocessing: Downloading and vectorizing text.
2. Model Architecture: Embedding -> LSTM -> Dropout -> LSTM -> Dropout -> Dense.
3. Training: Using categorical crossentropy loss and Adam optimizer.
4. Generation: Sampling characters based on predicted probabilities with temperature control.
"""

# --- 1. Dataset Loading and Preprocessing ---

# Download the Tiny Shakespeare dataset
url = "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"
response = requests.get(url)
raw_text = response.text[:200000].lower() # 1. Only load the first 200,000 characters

# Basic cleaning: Keeping common punctuation for "human-like" flow, 
# but you can strip it if you want strictly words.
chars = sorted(list(set(raw_text)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)
seq_length = 100  # Number of characters to look at to predict the next
step = 10          # Skip characters to avoid redundant data
sentences = []
next_chars = []

# Sliding window to create training sequences
for i in range(0, len(raw_text) - seq_length, step):
    sentences.append(raw_text[i : i + seq_length])
    next_chars.append(raw_text[i + seq_length])

# Vectorize into numpy arrays
X = np.zeros((len(sentences), seq_length), dtype=np.int32)
y = np.zeros((len(sentences), vocab_size), dtype=np.float32)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        X[i, t] = char_to_idx[char]
    y[i, char_to_idx[next_chars[i]]] = 1

# --- 2. Model Design ---

model = Sequential([
    # Embedding helps the model understand relationships between characters
    Embedding(input_dim=vocab_size, output_dim=64),
    # A deep LSTM architecture
    LSTM(256, return_sequences=True),
    Dropout(0.2), # Dropout to prevent overfitting
    LSTM(256),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam')

# --- 3. Text Generation Functions (Moved up for Callback) ---

def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_text(seed, length=200, temperature=0.5):
   # I pad the seed to match the 100 character input length
    generated = seed
    print(f'\n--- Generating with seed: "{seed}" ---')
    
    for _ in range(length):
        sampled = np.zeros((1, seq_length))
        for t, char in enumerate(generated[-seq_length:]):
            sampled[0, t] = char_to_idx.get(char, 0)

        preds = model.predict(sampled, verbose=0)[0]
        next_index = sample_with_temperature(preds, temperature=temperature)
        next_char = idx_to_char[next_index]
        generated += next_char
    return generated


# --- 4. Training vs Loading Logic ---

checkpoint_file = "shakespeare_lstm.keras"
checkpoint = ModelCheckpoint(checkpoint_file, monitor='loss', verbose=1, save_best_only=True, mode='min')

if os.path.exists(checkpoint_file):
    print("Found existing weights, loading...")
    try:
        model.build(input_shape=(None, seq_length))
        model.load_weights(checkpoint_file)
    except Exception as e:
        print(f"Error loading weights: {e}. Deleting and retraining.")
        if os.path.exists(checkpoint_file):
             os.remove(checkpoint_file)
        model.fit(X, y, batch_size=512, epochs=10, callbacks=[checkpoint])
else:
    print("No weights found. Starting training... (This will take a while)")
    model.fit(X, y, batch_size=512, epochs=10, callbacks=[checkpoint])




# --- Execution Example ---
# --- Execution Example ---
if __name__ == "__main__":
    seeds = [
        "shall i compare thee to a summer's day?\n",
        "to be, or not to be, that is the question",
        "romeo, romeo, wherefore art thou romeo?"
    ]

    for seed in seeds:
        # I pad the seed to match the 100 character input length the model expects
        formatted_seed = seed.lower().rjust(seq_length) 
        print(generate_text(formatted_seed, length=300, temperature=0.7))
