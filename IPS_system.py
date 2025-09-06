#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deep Learning-based Intrusion Detection System (IDS)
Detects various types of network attacks including DDoS, DoS, and other network intrusions

Dataset: EKPA Cybersecurity Dataset
Source: https://github.com/kdemertzis/EKPA/blob/main/Data/pcap_data.csv

Attack Types Detected:
- WebDDoS
- BENIGN (Normal traffic)
- UDP-lag
- DrDoS_NTP
- Syn
- DrDoS_SSDP
- DrDoS_UDP
- DrDoS_NetBIOS
- DrDoS_MSSQL
- DrDoS_SNMP
- TFTP
- DrDoS_DNS

Usage:
    python intrusion_detection_system.py

Requirements:
    - tensorflow>=2.10.0
    - scikit-learn>=1.0.0
    - pandas>=1.3.0
    - numpy>=1.21.0
    - matplotlib>=3.5.0
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout, LSTM, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical, plot_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import time
from datetime import datetime


class IntrusionDetectionSystem:
    """
    Deep Learning-based Intrusion Detection System
    """
class IntrusionPreventionSystem:
    """
    Intrusion Prevention System (IPS) που εκτελεί ενέργειες βάσει εντοπισμένων απειλών
    """

    def __init__(self):
        # Πίνακας κανόνων: τύπος επίθεσης -> ενέργεια
        self.rules = {
            'WebDDoS': ['block_ip', 'notify_admin'],
            'UDP-lag': ['block_ip', 'notify_admin'],
            'DrDoS_NTP': ['block_ip', 'notify_admin'],
            'Syn': ['block_ip', 'notify_admin'],
            'DrDoS_SSDP': ['block_ip', 'notify_admin'],
            'DrDoS_UDP': ['block_ip', 'notify_admin'],
            'DrDoS_NetBIOS': ['block_ip', 'notify_admin'],
            'DrDoS_MSSQL': ['block_ip', 'notify_admin'],
            'DrDoS_SNMP': ['block_ip', 'notify_admin'],
            'DrDoS_DNS': ['block_ip', 'notify_admin'],
            'TFTP': ['isolate_device', 'notify_admin'],
            'BENIGN': []
        }
        self.blocked_ips = set()

    def block_ip(self, ip):
        print(f"[IPS] Blocking IP: {ip}")
        self.blocked_ips.add(ip)
        # Εδώ θα μπορούσε να προστεθεί εντολή firewall

    def isolate_device(self, device_id):
        print(f"[IPS] Isolating device: {device_id}")
        # Ενδεικτική ενέργεια απομόνωσης

    def notify_admin(self, message):
        print(f"[IPS] ALERT: {message}")
        # Ενδεικτική ειδοποίηση (π.χ. email, syslog)

    def take_action(self, attack_type, src_ip=None, device_id=None):
        """
        Εκτελεί ενέργειες βάσει κανόνων για τον τύπο επίθεσης
        """
        actions = self.rules.get(attack_type, ['notify_admin'])
        if not actions:
            print("[IPS] No action needed. Traffic is benign.")
            return
        for action in actions:
            if action == 'block_ip' and src_ip:
                self.block_ip(src_ip)
            elif action == 'isolate_device' and device_id:
                self.isolate_device(device_id)
            elif action == 'notify_admin':
                self.notify_admin(f"Detected attack: {attack_type}")
    
    def __init__(self, dataset_url=None, model_type='conv1d', epochs=100, batch_size=256):
        """
        Initialize the IDS
        
        Args:
            dataset_url: URL or path to the dataset
            model_type: Type of model ('conv1d', 'dense', 'lstm', 'hybrid')
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        self.dataset_url = dataset_url or 'https://raw.githubusercontent.com/kdemertzis/EKPA/main/Data/pcap_data.csv'
        self.model_type = model_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.nclass = 12
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.class_weights = None
        self.history = None
        
        # Attack type mapping
        self.attack_mapping = {
            'WebDDoS': 0,
            'BENIGN': 1,
            'UDP-lag': 2,
            'DrDoS_NTP': 3,
            'Syn': 4,
            'DrDoS_SSDP': 5,
            'DrDoS_UDP': 6,
            'DrDoS_NetBIOS': 7,
            'DrDoS_MSSQL': 8,
            'DrDoS_SNMP': 9,
            'TFTP': 10,
            'DrDoS_DNS': 11
        }
        
        # Reverse mapping for predictions
        self.attack_names = {v: k for k, v in self.attack_mapping.items()}
        
        # Create directories
        os.makedirs('./savemodels', exist_ok=True)
        os.makedirs('./results', exist_ok=True)
        
    def load_dataset(self):
        """
        Load and preprocess the dataset
        
        Returns:
            Tuple of (train_data, train_labels, val_data, val_labels, test_data, test_labels)
        """
        print("Loading dataset...")
        print(f"Dataset URL: {self.dataset_url}")
        
        try:
            # Load data
            df = pd.read_csv(self.dataset_url)
            print(f"Dataset loaded successfully. Shape: {df.shape}")
            
            # Convert to numpy array
            data = df.to_numpy()
            
            # Remove DrDoS_LDAP class as it's commented out in original code
            data = data[data[:, 67] != 'DrDoS_LDAP']
            
            # Shuffle data
            np.random.shuffle(data)
            
            # Extract labels (last column)
            labels = data[:, 67].astype('str')
            
            # Map labels to integers
            for attack_type, label_num in self.attack_mapping.items():
                labels[labels == attack_type] = str(label_num)
            
            labels = labels.astype('int32')
            
            # Feature selection (based on original code)
            feature_indices = -1 + np.array([38,47,37,48,11,9,7,52,10,36,1,34,4,17,19,57,21,
                                           18,22,24,32,50,23,55,51,5,3,39,40,43,58,12,25,
                                           20,2,35,67,33,6,53])
            
            # Extract features
            features = data[:, feature_indices].astype('float32')
            
            # Handle missing values
            features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Min-Max normalization
            feature_min = features.min(axis=0)
            feature_max = features.max(axis=0)
            
            # Avoid division by zero
            feature_range = feature_max - feature_min
            feature_range[feature_range == 0] = 1
            
            features = (features - feature_min) / feature_range
            
            print(f"Features shape: {features.shape}")
            print(f"Labels shape: {labels.shape}")
            print(f"Unique labels: {np.unique(labels)}")
            print(f"Label distribution:")
            unique, counts = np.unique(labels, return_counts=True)
            for u, c in zip(unique, counts):
                attack_name = self.attack_names.get(u, f"Unknown_{u}")
                print(f"  {attack_name}: {c} samples")
            
            # Split data: 70% train, 10% validation, 20% test
            X_train, X_test, y_train, y_test = train_test_split(
                features, labels, test_size=0.20, stratify=labels, random_state=42
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.125, stratify=y_train, random_state=42
            )
            
            # Convert labels to categorical
            y_train_cat = to_categorical(y_train, self.nclass)
            y_val_cat = to_categorical(y_val, self.nclass)
            y_test_cat = to_categorical(y_test, self.nclass)
            
            print(f"Training set: {X_train.shape}")
            print(f"Validation set: {X_val.shape}")
            print(f"Test set: {X_test.shape}")
            
            # Compute class weights for imbalanced data
            self.class_weights = class_weight.compute_class_weight(
                class_weight='balanced',
                classes=np.unique(y_train),
                y=y_train
            )
            self.class_weights = {i: self.class_weights[i] for i in range(len(self.class_weights))}
            
            return X_train, y_train_cat, X_val, y_val_cat, X_test, y_test_cat, y_train, y_val, y_test
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Trying alternative URL...")
            
            # Try alternative direct raw URL
            alt_url = 'https://raw.githubusercontent.com/kdemertzis/EKPA/main/Data/pcap_data.csv'
            try:
                df = pd.read_csv(alt_url)
                print(f"Dataset loaded from alternative URL. Shape: {df.shape}")
                # Continue with same processing...
                return self.load_dataset_from_dataframe(df)
            except Exception as e2:
                print(f"Error with alternative URL: {e2}")
                raise Exception("Could not load dataset from any URL. Please check the dataset availability.")
    
    def load_dataset_from_dataframe(self, df):
        """Helper method to process dataframe"""
        # Same processing as above but for a given dataframe
        data = df.to_numpy()
        data = data[data[:, 67] != 'DrDoS_LDAP']
        np.random.shuffle(data)
        
        labels = data[:, 67].astype('str')
        for attack_type, label_num in self.attack_mapping.items():
            labels[labels == attack_type] = str(label_num)
        labels = labels.astype('int32')
        
        feature_indices = -1 + np.array([38,47,37,48,11,9,7,52,10,36,1,34,4,17,19,57,21,
                                       18,22,24,32,50,23,55,51,5,3,39,40,43,58,12,25,
                                       20,2,35,67,33,6,53])
        
        features = data[:, feature_indices].astype('float32')
        features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)
        
        feature_min = features.min(axis=0)
        feature_max = features.max(axis=0)
        feature_range = feature_max - feature_min
        feature_range[feature_range == 0] = 1
        features = (features - feature_min) / feature_range
        
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.20, stratify=labels, random_state=42
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.125, stratify=y_train, random_state=42
        )
        
        y_train_cat = to_categorical(y_train, self.nclass)
        y_val_cat = to_categorical(y_val, self.nclass)
        y_test_cat = to_categorical(y_test, self.nclass)
        
        self.class_weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        self.class_weights = {i: self.class_weights[i] for i in range(len(self.class_weights))}
        
        return X_train, y_train_cat, X_val, y_val_cat, X_test, y_test_cat, y_train, y_val, y_test

    def build_model(self, input_shape):
        """
        Build the neural network model
        
        Args:
            input_shape: Shape of input features
            
        Returns:
            Compiled Keras model
        """
        print(f"Building {self.model_type} model...")
        
        if self.model_type == 'conv1d':
            return self._build_conv1d_model(input_shape)
        elif self.model_type == 'dense':
            return self._build_dense_model(input_shape)
        elif self.model_type == 'lstm':
            return self._build_lstm_model(input_shape)
        elif self.model_type == 'hybrid':
            return self._build_hybrid_model(input_shape)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _build_conv1d_model(self, input_shape, N=64):
        """Build Conv1D model"""
        model = Sequential([
            tf.keras.layers.Reshape((input_shape, 1), input_shape=(input_shape,)),
            Conv1D(filters=N, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            
            Conv1D(filters=N*2, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            
            Conv1D(filters=N*4, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            Dropout(0.3),
            
            Flatten(),
            Dense(N*2, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(N, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(self.nclass, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _build_dense_model(self, input_shape, N=64):
        """Build Dense model"""
        model = Sequential([
            Dense(N*4, input_shape=(input_shape,), activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(N*2, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(N, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(N//2, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(self.nclass, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _build_lstm_model(self, input_shape, N=64):
        """Build LSTM model"""
        model = Sequential([
            tf.keras.layers.Reshape((input_shape, 1), input_shape=(input_shape,)),
            
            LSTM(N*2, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            LSTM(N, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            Dense(N, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(N//2, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(self.nclass, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _build_hybrid_model(self, input_shape, N=64):
        """Build Hybrid CNN-LSTM model"""
        model = Sequential([
            tf.keras.layers.Reshape((input_shape, 1), input_shape=(input_shape,)),
            
            Conv1D(filters=N, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            Dropout(0.3),
            
            Conv1D(filters=N//2, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            Dropout(0.3),
            
            LSTM(N, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            LSTM(N//2, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            Dense(N//2, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(self.nclass, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val, y_val):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
        """
        print("Training model...")
        
        # Build model
        self.model = self.build_model(X_train.shape[1])
        
        # Print model summary
        self.model.summary()
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=30,
            verbose=1,
            mode='min',
            restore_best_weights=True
        )
        
        model_checkpoint = ModelCheckpoint(
            f'./savemodels/best_model_{self.model_type}.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.1,
            patience=10,
            verbose=1,
            min_lr=1e-7
        )
        
        # Train model
        start_time = time.time()
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, model_checkpoint, reduce_lr],
            class_weight=self.class_weights,
            verbose=1,
            shuffle=True
        )
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        # Load best model
        self.model.load_weights(f'./savemodels/best_model_{self.model_type}.h5')
        
    def evaluate(self, X_test, y_test, y_test_labels):
        """
        Evaluate the model on test data
        
        Args:
            X_test: Test features
            y_test: Test labels (categorical)
            y_test_labels: Test labels (integers)
        """
        print("Evaluating model...")
        
        # Predictions
        predictions = self.model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Accuracy
        accuracy = accuracy_score(y_test_labels, predicted_classes)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test_labels, predicted_classes)
        
        # Classification Report
        target_names = [self.attack_names[i] for i in range(self.nclass)]
        report = classification_report(y_test_labels, predicted_classes, 
                                     target_names=target_names, output_dict=True)
        
        # Print results
        print("\nClassification Report:")
        print(classification_report(y_test_labels, predicted_classes, target_names=target_names))
        
        print("\nPer-class Accuracy:")
        for i in range(self.nclass):
            if i < len(cm):
                class_accuracy = cm[i, i] / np.sum(cm[i, :]) if np.sum(cm[i, :]) > 0 else 0
                print(f"{self.attack_names[i]:15} = {class_accuracy:.4f}")
        
        return accuracy, cm, report, predictions, predicted_classes
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        plt.figure(figsize=(15, 5))
        
        # Accuracy plot
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], 'b-', label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], 'r-', label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], 'b-', label='Training Loss')
        plt.plot(self.history.history['val_loss'], 'r-', label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'./results/training_history_{self.model_type}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))
        
        attack_labels = [self.attack_names[i] for i in range(self.nclass)]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=attack_labels,
                    yticklabels=attack_labels)
        
        plt.title(f'Confusion Matrix - {self.model_type.upper()} Model')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(f'./results/confusion_matrix_{self.model_type}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_single(self, features):
        """
        Predict attack type for a single sample
        
        Args:
            features: Feature vector
            
        Returns:
            Predicted attack type and confidence
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Ensure features is 2D
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Predict
        prediction = self.model.predict(features, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = np.max(prediction, axis=1)[0]
        
        attack_type = self.attack_names[predicted_class]
        
        return attack_type, confidence
    
    def save_model(self, filepath=None):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        if filepath is None:
            filepath = f'./savemodels/ids_model_{self.model_type}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5'
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Main function to run the IDS"""
    print("="*60)
    print("DEEP LEARNING INTRUSION DETECTION SYSTEM")
    print("="*60)
    
    # Initialize IDS
    models_to_test = ['conv1d', 'dense', 'lstm']  # Can add 'hybrid'
    
    for model_type in models_to_test:
        print(f"\n{'='*60}")
        print(f"Training {model_type.upper()} Model")
        print(f"{'='*60}")

        # Create IDS instance
        ids = IntrusionDetectionSystem(
            model_type=model_type,
            epochs=50,  # Reduced for demo
            batch_size=256
        )

        ips = IntrusionPreventionSystem()

        try:
            # Load dataset
            X_train, y_train, X_val, y_val, X_test, y_test, y_train_labels, y_val_labels, y_test_labels = ids.load_dataset()

            # Train model
            ids.train(X_train, y_train, X_val, y_val)

            # Evaluate model
            accuracy, cm, report, predictions, predicted_classes = ids.evaluate(X_test, y_test, y_test_labels)

            # Plot results
            ids.plot_training_history()
            ids.plot_confusion_matrix(cm)

            # Save model
            ids.save_model()

            print(f"\n{model_type.upper()} Model completed with accuracy: {accuracy:.4f}")

            # --- IPS DEMO: Ενέργειες βάσει ανίχνευσης ---
            print("\n[IPS] Demo actions on detected threats:")
            for i in range(5):  # Ενδεικτικά για τα 5 πρώτα δείγματα
                features = X_test[i]
                attack_type, confidence = ids.predict_single(features)
                src_ip = f"192.168.1.{i+10}"  # Ενδεικτική IP
                device_id = f"device_{i+1}"   # Ενδεικτικό device id
                print(f"Sample {i+1}: Predicted {attack_type} (confidence {confidence:.2f}) from IP {src_ip}")
                ips.take_action(attack_type, src_ip=src_ip, device_id=device_id)

        except Exception as e:
            print(f"Error with {model_type} model: {e}")
            continue

    print("\nIntrusion Detection & Prevention System training completed!")


if __name__ == "__main__":
    main()
