"""
model.py
--------
The LSTM classifier. Input: a window of TIMESTEPS consecutive flows
(TIMESTEPS x n_features, preprocessed); output: softmax over the target
classes for the LAST flow of the window.

Architecture (kept from the original project, with L2 regularisation
added): LSTM(64, sequences) -> Dropout -> LSTM(32) -> Dropout ->
Dense(32, relu) -> Dropout -> Dense(n_classes, softmax). Integer labels
with sparse categorical cross-entropy (no one-hot matrices in memory).
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src import config


def architecture_config(timesteps: int, num_features: int, num_classes: int) -> dict:
    """Everything needed to rebuild the exact architecture (stored in the manifest)."""
    return {
        "type": "LSTM",
        "builder": "src.model.build_lstm_model",
        "timesteps": int(timesteps),
        "num_features": int(num_features),
        "num_classes": int(num_classes),
        "lstm_units": int(config.LSTM_UNITS),
        "dropout_rate": float(config.DROPOUT_RATE),
        "l2": float(config.L2_REGULARIZATION),
        "learning_rate": float(config.LEARNING_RATE),
    }


def build_lstm_model(timesteps: int, num_features: int, num_classes: int,
                     lstm_units: int = None, dropout_rate: float = None, l2: float = None,
                     learning_rate: float = None) -> keras.Model:
    lstm_units = lstm_units or config.LSTM_UNITS
    dropout_rate = config.DROPOUT_RATE if dropout_rate is None else dropout_rate
    l2 = config.L2_REGULARIZATION if l2 is None else l2
    learning_rate = learning_rate or config.LEARNING_RATE
    reg = regularizers.l2(l2) if l2 else None

    model = keras.Sequential([
        layers.Input(shape=(timesteps, num_features)),
        layers.LSTM(lstm_units, return_sequences=True, kernel_regularizer=reg),
        layers.Dropout(dropout_rate),
        layers.LSTM(lstm_units // 2, kernel_regularizer=reg),
        layers.Dropout(dropout_rate),
        layers.Dense(32, activation="relu", kernel_regularizer=reg),
        layers.Dropout(dropout_rate / 2),
        layers.Dense(num_classes, activation="softmax"),
    ], name="deepshield_lstm")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_from_architecture(arch: dict) -> keras.Model:
    """Rebuilds the model from manifest metadata (used if a .keras file can't be deserialised)."""
    if arch.get("type") != "LSTM":
        raise ValueError(f"Unknown architecture type {arch.get('type')!r}")
    return build_lstm_model(
        arch["timesteps"], arch["num_features"], arch["num_classes"],
        lstm_units=arch.get("lstm_units"), dropout_rate=arch.get("dropout_rate"),
        l2=arch.get("l2"), learning_rate=arch.get("learning_rate"),
    )


def get_callbacks(best_checkpoint_path: str, backup_dir: str, history_csv: str,
                  patience: int = None):
    """
    Early stopping (best weights restored), best-model checkpoint (by
    validation loss), learning-rate reduction, per-epoch CSV log, and
    BackupAndRestore so an interrupted training run resumes from the last
    finished epoch when `python -m src.train` is started again.
    """
    patience = patience or config.EARLY_STOPPING_PATIENCE
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(best_checkpoint_path, monitor="val_loss",
                                        save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=max(1, patience // 2), min_lr=1e-6, verbose=1),
        keras.callbacks.CSVLogger(history_csv, append=True),
        keras.callbacks.BackupAndRestore(backup_dir),
    ]
