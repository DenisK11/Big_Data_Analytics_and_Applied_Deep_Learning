import os

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data

import keras
from keras.models import Sequential
from keras.layers import Input, Dense, Dropout

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

EPOCHS = 50
BATCH_SIZE = 200
LEARNING_RATE = 0.001

# ==========================================
# DATA LOADING & PREPROCESSING
# ==========================================
def prepare_data(filepath, fullData=False):
    print(f"Loading dataset from: {filepath}")

    if fullData == True:
        # filepath expected to be a tuple/list: (train_parquet_path, test_parquet_path)
        df_full_train = pd.read_parquet(filepath[0])
        df_full_test = pd.read_parquet(filepath[1])

        # Dynamically find the label column regardless of casing ('label', 'Label', etc.)
        train_label_col = [col for col in df_full_train.columns if col.lower() == 'label']
        test_label_col = [col for col in df_full_test.columns if col.lower() == 'label']

        # Determine target column names or default to the final column index
        train_col_name = train_label_col[0] if train_label_col else df_full_train.columns[-1]
        test_col_name = test_label_col[0] if test_label_col else df_full_test.columns[-1]

        # Filter out unlabelled samples (-1) definitively using the detected columns
        df_full_train = df_full_train[df_full_train[train_col_name] != -1]
        df_full_test = df_full_test[df_full_test[test_col_name] != -1]

        # Separate features (X) and labels (y)
        X_train = df_full_train.drop(train_col_name, axis=1)
        y_train = df_full_train[train_col_name]

        X_valid = df_full_test.drop(test_col_name, axis=1)
        y_valid = df_full_test[test_col_name]
    
    else:
        df = pd.read_csv(filepath)
    
        # EMBER usually marks unlabelled data with -1. We filter this out for binary classification.
        if 'label' in df.columns:
            df = df[df['label'] != -1]
            X = df.drop('label', axis=1)
            y = df['label']
        else:
            # Fallback to last column if 'label' is missing
            target_col = df.columns[-1]
            X = df.drop(target_col, axis=1)
            y = df[target_col]
            
            X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=11)
            
    # Deep Learning models perform better with scaled features
    # Had to cast the data to float32 from float64 due to the fact
    # that I got an OOM exception. This would save around 50% of the memory.
    X_train = X_train.astype('float32')
    X_valid = X_valid.astype('float32')

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_valid_scaled = pd.DataFrame(scaler.transform(X_valid), columns=X_valid.columns)
            
    return X_train_scaled, X_valid_scaled, y_train, y_valid, X_train.shape[1]

# ==========================================
# KERAS IMPLEMENTATION
# ==========================================
def run_keras(X_train, y_train, X_valid, y_valid, nr_features):
    print("\n" + "="*40)
    print("RUNNING KERAS MLP")
    print("="*40)
    
    model = Sequential()
    # First layer must be an Input layer matching feature size
    model.add(Input(shape=(nr_features,), batch_size=BATCH_SIZE))
    model.add(Dense(200, activation="relu"))
    model.add(Dropout(0.1))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    y_pred_probs = model.predict(X_valid)
    y_pred = (y_pred_probs > 0.5).astype(int)

    print("\nKeras Classification Report:")
    print(classification_report(y_valid, y_pred))

    # Draw Learning Curves
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Keras Learning Curve - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Keras Learning Curve - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.show()

# ==========================================
# PYTORCH IMPLEMENTATION
# ==========================================
def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight)

class Net(nn.Module):
    def __init__(self, nr_features):
        super(Net, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(nr_features, 200),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(200, 1),
            nn.Sigmoid()
        )
        self.apply(_init_weights)
        
    def forward(self, X):
        return self.layers(X)

def run_pytorch(X_train, y_train, X_valid, y_valid, nr_features):
    print("\n" + "="*40)
    print("PYTORCH MLP")
    print("="*40)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"The machine will use it's {device} for training!")
    net = Net(nr_features).to(device)
    criterion = nn.BCELoss(reduction="mean").to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    
    # Prepare training tensors and loader
    X_train_t = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_t = torch.unsqueeze(torch.tensor(y_train.values, dtype=torch.float32), 1)
    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    train_loader = torch.utils.data.DataLoader(dataset=dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Prepare validation tensors (kept on device for evaluation)
    X_valid_t = torch.tensor(X_valid.values, dtype=torch.float32).to(device)
    y_valid_t = torch.unsqueeze(torch.tensor(y_valid.values, dtype=torch.float32), 1).to(device)
    
    # Lists to store history matching Keras structure
    history = {
        'loss': [],
        'val_loss': [],
        'accuracy': [],
        'val_accuracy': []
    }
    
    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        net.train()
        epoch_train_loss = 0
        correct_train = 0
        total_train = 0
        
        for batch, labels in train_loader:
            batch, labels = batch.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = net(batch)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # Track training metrics
            epoch_train_loss += loss.item() * batch.size(0)
            preds = (outputs > 0.5).float()
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)
            
        # Calculate average train metrics for the epoch
        avg_train_loss = epoch_train_loss / total_train
        avg_train_acc = correct_train / total_train
        
        # --- VALIDATION PHASE ---
        net.eval()
        with torch.no_grad():
            val_outputs = net(X_valid_t)
            val_loss = criterion(val_outputs, y_valid_t).item()
            val_preds = (val_outputs > 0.5).float()
            correct_val = (val_preds == y_valid_t).sum().item()
            avg_val_acc = correct_val / y_valid_t.size(0)
            
        # Append to history dictionary
        history['loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['accuracy'].append(avg_train_acc)
        history['val_accuracy'].append(avg_val_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS} -> "
              f"Loss: {avg_train_loss:.4f} | Acc: {avg_train_acc:.4f} || "
              f"Val Loss: {val_loss:.4f} | Val Acc: {avg_val_acc:.4f}")
        
    # Final evaluation classification report
    print("\nPyTorch Final Classification Report:")
    final_preds = (net(X_valid_t) > 0.5).cpu().numpy().astype(int)
    print(classification_report(y_valid, final_preds))
    
    plt.figure(figsize=(12, 4))
    
    # Loss Subplot
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS + 1), history['loss'], label='Train Loss', marker='o')
    plt.plot(range(1, EPOCHS + 1), history['val_loss'], label='Val Loss', marker='s')
    plt.title('PyTorch Learning Curve - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # Accuracy Subplot
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS + 1), history['accuracy'], label='Train Accuracy', marker='o')
    plt.plot(range(1, EPOCHS + 1), history['val_accuracy'], label='Val Accuracy', marker='s')
    plt.title('PyTorch Learning Curve - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# ==========================================
# MAIN EXECUTION
# ==========================================
filepath = r"file_path/file.csv"
    
full_train_path = r"file_path\file.parquet"
full_test_path = r"file_path\file.parquet"


# EMBER small dataset
X_train, X_valid, y_train, y_valid, nr_features = prepare_data(filepath)

run_keras(X_train, y_train, X_valid, y_valid, nr_features)

run_pytorch(X_train, y_train, X_valid, y_valid, nr_features)

# EMBER full dataset
X_train, X_valid, y_train, y_valid, nr_features = prepare_data([full_train_path, full_test_path], True)

run_keras(X_train, y_train, X_valid, y_valid, nr_features)
        
run_pytorch(X_train, y_train, X_valid, y_valid, nr_features)