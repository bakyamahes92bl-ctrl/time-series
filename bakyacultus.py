#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gluonts.dataset.repository.datasets import get_dataset
from gluonts.dataset.common import ListDataset
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import roc_auc_score
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

print("TensorFlow version:", tf.__version__)

# ==================== 1. OPTIMIZED OOD GENERATION ====================
def generate_fast_ood_data(original_data, num_samples=50):
    """
    Fast OOD generation with simplified transformations
    """
    ood_data = []

    for i, series in enumerate(original_data[:num_samples]):  # Limit samples
        if i >= num_samples:
            break

        target = series['target'].copy()
        n = len(target)

        # Simple but effective transformations
        # 1. Scale shift
        target = target * 1.8  # Simple multiplicative shift

        # 2. Add phase-shifted seasonality
        t = np.arange(n)
        seasonal_shift = 0.5 * np.sin(2 * np.pi * (t + 0.2 * n) / 24)
        target = target + seasonal_shift * np.std(target)

        # 3. Add simple noise
        noise = np.random.normal(0, 0.3 * np.std(target), n)
        target = target + noise

        ood_series = series.copy()
        ood_series['target'] = target
        ood_data.append(ood_series)

    return ood_data

# ==================== 2. OPTIMIZED DATA PROCESSING ====================
def load_and_preprocess_data_fast():
    """Load and preprocess only a subset of data"""
    print("Loading electricity dataset (subset)...")
    dataset = get_dataset("electricity")
    train_data = list(dataset.train)
    test_data = list(dataset.test)

    # USE ONLY SUBSET FOR SPEED
    train_subset = train_data[:200]  # Only 200 series instead of all
    test_subset = test_data[:50]

    print(f"Using subset - Training samples: {len(train_subset)}")
    print(f"Using subset - Test samples: {len(test_subset)}")

    return train_subset, test_subset

def create_sequences_fast(data, sequence_length=24, max_sequences=1000):
    """Convert time series data with limits for speed"""
    X, y = [], []
    sequence_count = 0

    for series in data:
        if sequence_count >= max_sequences:
            break

        values = series['target']
        values = np.nan_to_num(values, nan=0.0)

        # Take only first 168 points (1 week) from each series
        values = values[:168]

        for i in range(len(values) - sequence_length):
            if sequence_count >= max_sequences:
                break
            X.append(values[i:(i + sequence_length)])
            y.append(values[i + sequence_length])
            sequence_count += 1

    return np.array(X), np.array(y)

# ==================== 3. SIMPLIFIED LSTM MODEL ====================
def create_simple_lstm_model(sequence_length=24, lstm_units=32):
    """Create simpler LSTM model for faster training"""
    model = keras.Sequential([
        layers.LSTM(lstm_units, input_shape=(sequence_length, 1)),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])

    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model

# ==================== 4. FAST ADVERSARIAL VALIDATION ====================
def extract_features_fast(dataset, max_samples=100):
    """Extract only essential features quickly"""
    features = []

    for series in dataset[:max_samples]:
        values = series['target'][:168]  # Use only first week
        values = np.nan_to_num(values, nan=0.0)

        # Minimal feature set
        feature_vector = [
            np.mean(values),
            np.std(values),
            np.median(values),
            np.max(values) - np.min(values),  # Range
        ]
        features.append(feature_vector)

    return np.array(features)

def fast_adversarial_validation(id_features, ood_features):
    """Fast adversarial validation with logistic regression"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    # Create labels and combine datasets
    X = np.vstack([id_features, ood_features])
    y = np.array([0] * len(id_features) + [1] * len(ood_features))

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Use faster classifier
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)

    # Calculate AUC
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_proba)

    # Simplified KL divergence calculation
    kl_divergences = []
    for i in range(id_features.shape[1]):
        id_hist, _ = np.histogram(id_features[:, i], bins=10, density=True)
        ood_hist, _ = np.histogram(ood_features[:, i], bins=10, density=True)

        id_hist = np.maximum(id_hist, 1e-10)
        ood_hist = np.maximum(ood_hist, 1e-10)
        id_hist = id_hist / np.sum(id_hist)
        ood_hist = ood_hist / np.sum(ood_hist)

        kl_div = entropy(id_hist, ood_hist)
        kl_divergences.append(kl_div)

    avg_kl_divergence = np.mean(kl_divergences)

    return auc_score, avg_kl_divergence, kl_divergences

# ==================== 5. ULTRA-FAST MAIN EXECUTION ====================
def main_fast():
    print("=== ULTRA-FAST TIME SERIES FORECASTING ===")
    print("=== USING HEAVILY OPTIMIZED SETTINGS ===")

    # Load small subset of data
    train_data, test_data = load_and_preprocess_data_fast()

    # Generate OOD data quickly
    print("\nGenerating fast OOD dataset...")
    ood_data = generate_fast_ood_data(train_data, num_samples=50)

    # Prepare limited sequences
    sequence_length = 24
    X_train, y_train = create_sequences_fast(train_data, sequence_length, max_sequences=800)
    X_ood, y_ood = create_sequences_fast(ood_data, sequence_length, max_sequences=200)

    # Reshape data for LSTM
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_ood = X_ood.reshape((X_ood.shape[0], X_ood.shape[1], 1))

    print(f"Training sequences: {X_train.shape}")
    print(f"OOD sequences: {X_ood.shape}")

    # Simple train/validation split
    split_idx = int(0.8 * len(X_train))
    X_tr, X_val = X_train[:split_idx], X_train[split_idx:]
    y_tr, y_val = y_train[:split_idx], y_train[split_idx:]

    # Use simple model
    print("\n=== TRAINING SIMPLE MODEL ===")
    model = create_simple_lstm_model(sequence_length=24, lstm_units=32)

    # Fast training with fewer epochs
    history = model.fit(
        X_tr, y_tr,
        batch_size=32,
        epochs=30,  # Reduced epochs
        validation_data=(X_val, y_val),
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
        ]
    )

    # Quick evaluation
    train_loss = model.evaluate(X_tr, y_tr, verbose=0)
    val_loss = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal Training Loss: {train_loss[0]:.4f}")
    print(f"Final Validation Loss: {val_loss[0]:.4f}")

    # Fast adversarial validation
    print("\n=== FAST ADVERSARIAL VALIDATION ===")
    id_features = extract_features_fast(train_data, max_samples=50)
    ood_features = extract_features_fast(ood_data, max_samples=50)

    auc_score, avg_kl_div, kl_divergences = fast_adversarial_validation(id_features, ood_features)

    print(f"AUC Score for OOD Detection: {auc_score:.4f}")
    print(f"Average KL Divergence: {avg_kl_div:.4f}")

    # Quick interpretation
    if auc_score > 0.7:
        print("✓ OOD dataset is sufficiently different")
    else:
        print("⚠ OOD dataset may be too similar")

    # Simple plot
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Training (Fast)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    feature_names = ['Mean', 'Std', 'Median', 'Range']
    plt.bar(feature_names, kl_divergences)
    plt.title('KL Divergence by Feature')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

    print("\n=== COMPLETED IN REASONABLE TIME ===")

    return model, auc_score, avg_kl_div

if __name__ == "__main__":
    model, auc_score, kl_div = main_fast()


# In[ ]:


get_ipython().system('jupyter nbconvert --to python bakyacultus.ipynb')


# In[ ]:




