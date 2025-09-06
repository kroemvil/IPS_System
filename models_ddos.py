"""
Deep Learning models for DDoS attack detection
Contains Conv1D, Dense, and LSTM model architectures for intrusion detection
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, LSTM, BatchNormalization
from tensorflow.keras.optimizers import Adam


def model_conv1D(lr=1e-4, N=64, inshape=39, nclass=12):
    """
    Conv1D model for intrusion detection
    
    Args:
        lr: Learning rate
        N: Number of neurons/filters
        inshape: Input shape (number of features)
        nclass: Number of classes
    
    Returns:
        Compiled Keras model
    """
    model = Sequential()
    
    # Reshape input for Conv1D
    model.add(tf.keras.layers.Reshape((inshape, 1), input_shape=(inshape,)))
    
    # Conv1D layers
    model.add(Conv1D(filters=N, kernel_size=3, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))
    
    model.add(Conv1D(filters=N*2, kernel_size=3, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.3))
    
    model.add(Conv1D(filters=N*4, kernel_size=3, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Flatten and dense layers
    model.add(Flatten())
    model.add(Dense(N*2, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    model.add(Dense(N, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    # Output layer
    model.add(Dense(nclass, activation='softmax'))
    
    # Compile model
    optimizer = Adam(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model


def model_dense(lr=1e-4, N=64, inshape=39, nclass=12):
    """
    Dense neural network model for intrusion detection
    
    Args:
        lr: Learning rate
        N: Number of neurons
        inshape: Input shape (number of features)
        nclass: Number of classes
    
    Returns:
        Compiled Keras model
    """
    model = Sequential()
    
    # Input layer
    model.add(Dense(N*4, input_shape=(inshape,), activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Hidden layers
    model.add(Dense(N*2, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    model.add(Dense(N, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    model.add(Dense(N//2, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    # Output layer
    model.add(Dense(nclass, activation='softmax'))
    
    # Compile model
    optimizer = Adam(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model


def model_lstm(lr=1e-4, N=64, inshape=39, nclass=12):
    """
    LSTM model for intrusion detection
    
    Args:
        lr: Learning rate
        N: Number of LSTM units
        inshape: Input shape (number of features)
        nclass: Number of classes
    
    Returns:
        Compiled Keras model
    """
    model = Sequential()
    
    # Reshape input for LSTM
    model.add(tf.keras.layers.Reshape((inshape, 1), input_shape=(inshape,)))
    
    # LSTM layers
    model.add(LSTM(N*2, return_sequences=True, dropout=0.3, recurrent_dropout=0.3))
    model.add(BatchNormalization())
    
    model.add(LSTM(N, dropout=0.3, recurrent_dropout=0.3))
    model.add(BatchNormalization())
    
    # Dense layers
    model.add(Dense(N, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    model.add(Dense(N//2, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    # Output layer
    model.add(Dense(nclass, activation='softmax'))
    
    # Compile model
    optimizer = Adam(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model


def model_hybrid_cnn_lstm(lr=1e-4, N=64, inshape=39, nclass=12):
    """
    Hybrid CNN-LSTM model for intrusion detection
    
    Args:
        lr: Learning rate
        N: Number of units
        inshape: Input shape (number of features)
        nclass: Number of classes
    
    Returns:
        Compiled Keras model
    """
    model = Sequential()
    
    # Reshape input
    model.add(tf.keras.layers.Reshape((inshape, 1), input_shape=(inshape,)))
    
    # CNN layers
    model.add(Conv1D(filters=N, kernel_size=3, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    model.add(Conv1D(filters=N//2, kernel_size=3, activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # LSTM layers
    model.add(LSTM(N, return_sequences=True, dropout=0.3, recurrent_dropout=0.3))
    model.add(BatchNormalization())
    
    model.add(LSTM(N//2, dropout=0.3, recurrent_dropout=0.3))
    model.add(BatchNormalization())
    
    # Dense layers
    model.add(Dense(N//2, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    # Output layer
    model.add(Dense(nclass, activation='softmax'))
    
    # Compile model
    optimizer = Adam(learning_rate=lr)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model
