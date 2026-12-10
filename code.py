# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader
import time

"""## Task 1"""

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
    transforms.Lambda(lambda x: x.view(-1)) # flatten the data
])

train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True,transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

# Split the default training data into training and validation
train_size = int(0.9 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

# Create DataLoaders for batching
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# convert DataLoader batches to numpy
def dataset_to_numpy(data_loader):
    X_list, y_list = [], []
    for imgs, labels in data_loader:
        X_list.append(imgs.numpy())
        y_list.append(labels.numpy())
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)

X_train, y_train = dataset_to_numpy(train_loader)
X_val, y_val = dataset_to_numpy(val_loader)
X_test, y_test = dataset_to_numpy(test_loader)

"""## Task 2"""

class MLP:
    def __init__(self, input_size=784, hidden_layers=[64, 64], output_size=10, activation="relu", alpha=0.01, seed=42):

        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation = activation
        self.alpha = alpha

        rng = np.random.default_rng(seed)

        layer_sizes = [input_size] + hidden_layers + [output_size]

        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            W = rng.standard_normal((layer_sizes[i], layer_sizes[i + 1])) * np.sqrt(2.0 / layer_sizes[i])

            b = np.zeros((1, layer_sizes[i + 1]))

            self.weights.append(W)
            self.biases.append(b)

    def activate(self, x):
        if self.activation == "relu":
            return np.maximum(0, x)
        elif self.activation == "leaky_relu":
            return np.where(x > 0, x, self.alpha * x)
        return x

    def activate_derivative(self, x):
        if self.activation == "relu":
            return (x > 0).astype(float)
        elif self.activation == "leaky_relu":
            return np.where(x > 0, 1.0, self.alpha)
        return np.ones_like(x)

    def softmax(self, x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):
        activations = [X]
        z_values = []

        A = X

        for i in range(len(self.weights) - 1):
            Z = A @ self.weights[i] + self.biases[i]
            A = self.activate(Z)

            z_values.append(Z)
            activations.append(A)

        Z = A @ self.weights[-1] + self.biases[-1]
        A = self.softmax(Z)

        z_values.append(Z)
        activations.append(A)

        self.activations = activations
        self.z_values = z_values

        return activations, z_values


    def compute_loss(self, y, predictions):
        m = len(y)
        correct_probs = predictions[np.arange(m), y]
        correct_probs = np.clip(correct_probs, 1e-12, 1.0)

        return -np.mean(np.log(correct_probs))


    def backward(self, X, y):
        m = len(y)

        y_onehot = np.eye(self.output_size)[y]

        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        dZ = (self.activations[-1] - y_onehot) / m

        for i in reversed(range(len(self.weights))):
            dW[i] = self.activations[i].T @ dZ
            db[i] = np.sum(dZ, axis=0, keepdims=True)

            if i > 0:
                dA = dZ @ self.weights[i].T
                dZ = dA * self.activate_derivative(self.z_values[i - 1])

        return dW, db


    def fit(self, X, y, learning_rate=0.01, epochs=20, batch_size=64, reg_lambda=0.0, reg_type='/'):
        m = X.shape[0]
        train_loss_history = []
        train_acc_history = []

        for epoch in range(epochs):
            indices = np.random.permutation(m)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            epoch_loss = 0.0
            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                activations, z_values = self.forward(X_batch)
                predictions = activations[-1]

                loss = self.compute_loss(y_batch, predictions)
                epoch_loss += loss * len(y_batch)

                dW, db = self.backward(X_batch, y_batch)

                for j in range(len(self.weights)):
                    if reg_type == 'L1':
                        reg_grad = reg_lambda * np.sign(self.weights[j])
                    elif reg_type == 'L2':
                        reg_grad = reg_lambda * self.weights[j]
                    else:
                        reg_grad = 0.0

                    self.weights[j] -= learning_rate * (dW[j] + reg_grad)
                    self.biases[j] -= learning_rate * db[j]

            epoch_loss /= m
            train_loss_history.append(epoch_loss)

            train_preds = self.predict(X)
            train_acc = np.mean(train_preds == y)
            train_acc_history.append(train_acc)

            print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Train Accuracy: {train_acc:.4f}")

        return train_loss_history, train_acc_history


    def predict(self, X):
        activations, _ = self.forward(X)
        probabilities = activations[-1]

        return np.argmax(probabilities, axis=1)


def evaluate_acc(y_true, y_pred):
    return np.mean(y_true == y_pred)

mlp_model = MLP()

train_losses, train_accs = mlp_model.fit(X_train, y_train)

val_preds = mlp_model.predict(X_val)
val_accuracy = evaluate_acc(y_val, val_preds)

test_preds = mlp_model.predict(X_test)
test_accuracy = evaluate_acc(y_test, test_preds)

plt.figure(figsize=(12, 4))

# Plot Training Loss
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', color='blue')
plt.title('Training Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot Training Accuracy
plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Accuracy', color='orange')
plt.title('Training Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.show()

"""## Task 3

### Experiment 1

#### 1) MLP with no hidden layers
"""

mlp_0_layer = MLP(hidden_layers=[])

train_losses_0, train_accs_0 = mlp_0_layer.fit(X_train, y_train)

val_preds_0 = mlp_0_layer.predict(X_val)
val_acc_0 = evaluate_acc(y_val, val_preds_0)

test_preds_0 = mlp_0_layer.predict(X_test)
test_acc_0 = evaluate_acc(y_test, test_preds_0)

print(f"\n0-Layer MLP Validation Accuracy: {val_acc_0:.4f}")
print(f"0-Layer MLP Test Accuracy: {test_acc_0:.4f}")

"""#### 2) MLP with a single hidden layer having 256 units and ReLU activations"""

mlp_1_layer = MLP(hidden_layers=[256])

train_losses_1, train_accs_1 = mlp_1_layer.fit(X_train, y_train)

val_preds_1 = mlp_1_layer.predict(X_val)
val_acc_1 = evaluate_acc(y_val, val_preds_1)

test_preds_1 = mlp_1_layer.predict(X_test)
test_acc_1 = evaluate_acc(y_test, test_preds_1)

print(f"\n1-Layer MLP Validation Accuracy: {val_acc_1:.4f}")
print(f"1-Layer MLP Test Accuracy: {test_acc_1:.4f}")

"""#### 3) MLP with 2 hidden layers having 256 units and ReLU activations"""

mlp_2_layer = MLP(hidden_layers=[256, 256])

train_losses_2, train_accs_2 = mlp_2_layer.fit(X_train, y_train)

val_preds_2 = mlp_2_layer.predict(X_val)
val_acc_2 = evaluate_acc(y_val, val_preds_2)

test_preds_2 = mlp_2_layer.predict(X_test)
test_acc_2 = evaluate_acc(y_test, test_preds_2)

print(f"\n2-Layer MLP Validation Accuracy: {val_acc_2:.4f}")
print(f"2-Layer MLP Test Accuracy: {test_acc_2:.4f}")

"""#### Model comparison:
*   0-layer MLP: ~84.07% test accuracy
*   1-layer MLP with 256 units and ReLU: ~86.78% test accuracy
*   2-layer MLP with [256, 256] and ReLU: ~88.17% test accuracy

#### Observations:
There is a clear and consistent increase in test accuracy as we increase the network's capacity, just as we expected. The baseline 0-layer model is a linear classification. As we introduce a hidden layer with 256 units, the network can learn non-linear decision boundaries, increasing the test accuracy by over 2%. Adding a second hidden layer increases the network depth, and increases the test accuracy by almost 2%.

### Experiment 2

#### Tanh
"""

mlp_tanh = MLP(hidden_layers=[256, 256], activation="tanh")

train_losses_tanh, train_accs_tanh = mlp_tanh.fit(X_train, y_train)

val_preds_tanh = mlp_tanh.predict(X_val)
val_acc_tanh = evaluate_acc(y_val, val_preds_tanh)

test_preds_tanh = mlp_tanh.predict(X_test)
test_acc_tanh = evaluate_acc(y_test, test_preds_tanh)

print(f"\nTanh MLP Validation Accuracy: {val_acc_tanh:.4f}")
print(f"Tanh MLP Test Accuracy: {test_acc_tanh:.4f}")

"""#### Leaky-ReLU"""

mlp_leaky_relu = MLP(hidden_layers=[256, 256], activation="leaky_relu")

train_losses_leaky_relu, train_accs_leaky_relu = mlp_leaky_relu.fit(X_train, y_train)

val_preds_leaky_relu = mlp_leaky_relu.predict(X_val)
val_acc_leaky_relu = evaluate_acc(y_val, val_preds_leaky_relu)

test_preds_leaky_relu = mlp_leaky_relu.predict(X_test)
test_acc_leaky_relu = evaluate_acc(y_test, test_preds_leaky_relu)

print(f"\nLeaky-ReLU MLP Validation Accuracy: {val_acc_leaky_relu:.4f}")
print(f"Leaky-ReLU MLP Test Accuracy: {test_acc_leaky_relu:.4f}")

"""#### Model comparison:



*   ReLU: ~88.17% test accuracy
*   Tanh: ~87.33% test accuracy
*   Leaky-ReLU: ~88% test accuracy

#### Observations:
ReLU and Leaky-ReLU have similar performance, both better than Tanh. ReLU performs slightly better than Leaky-ReLU.

The ReLU-family are better than Tanh because Tanh squashes outputs into [-1, 1]. As we get close to the asymptotic limits of 1 or -1, the derivative approaches 0, leading to the vanishing gradient problem and slower training. The ReLU-family activations maintain a positive slope, allowing the gradients to propagate more efficiently.

The results are close to what we expected, yet intuitively, we thought Leaky-ReLU would outperform ReLU. The reason could be our network is too shallow, with only 2 hidden layers. With more layers, the effect of Leaky-ReLU might be more evident.

#### Effect of Leaky ReLU vs ReLU on more layers (12)
"""

# Define a deep architecture to test our hypothesis (e.g. 12 hidden layers of 128 units)
deep_layers = [128] * 12

mlp_relu = MLP(hidden_layers=deep_layers, activation="relu", seed=42)
loss_relu, acc_relu = mlp_relu.fit(X_train, y_train, epochs=20)
val_acc_relu = evaluate_acc(y_val, mlp_relu.predict(X_val))

mlp_leaky = MLP(hidden_layers=deep_layers, activation="leaky_relu", alpha=0.01, seed=42)
loss_leaky, acc_leaky = mlp_leaky.fit(X_train, y_train, epochs=20)
val_acc_leaky = evaluate_acc(y_val, mlp_leaky.predict(X_val))

print(f"\nReLU Validation Accuracy:      {val_acc_relu:.4f}")
print(f"Leaky ReLU Validation Accuracy: {val_acc_leaky:.4f}")

plt.figure(figsize=(10, 5))
plt.plot(loss_relu, label='ReLU (12 Layers)', color='red', linestyle='--')
plt.plot(loss_leaky, label='Leaky ReLU (12 Layers)', color='blue')
plt.title('Training Loss: Deep ReLU vs. Deep Leaky ReLU')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

"""We tested both architecture with 12 hidden layers. Standard ReLU achieved a validation accuracy of 87.7%, whereas Leaky ReLU achieved 88.28%, confirming our hypothesis that Leaky ReLU mitigates gradient stagnation and improves performance in deep networks.

### Experiment 3

#### L1 regularization
"""

mlp_l1 = MLP(hidden_layers=[256, 256], activation="relu")

train_losses_l1, train_accs_l1 = mlp_l1.fit(X_train, y_train,reg_lambda=0.01, reg_type='L1')

val_preds_l1 = mlp_l1.predict(X_val)
val_acc_l1 = evaluate_acc(y_val, val_preds_l1)

test_preds_l1 = mlp_l1.predict(X_test)
test_acc_l1 = evaluate_acc(y_test, test_preds_l1)

print(f"\nL1 Regularized MLP Validation Accuracy: {val_acc_l1:.4f}")
print(f"L1 Regularized MLP Test Accuracy: {test_acc_l1:.4f}")

"""#### L2 regularization"""

mlp_l2 = MLP(hidden_layers=[256, 256], activation="relu")

train_losses_l2, train_accs_l2 = mlp_l2.fit(X_train, y_train, reg_lambda=0.01, reg_type='L2')

val_preds_l2 = mlp_l2.predict(X_val)
val_acc_l2 = evaluate_acc(y_val, val_preds_l2)

test_preds_l2 = mlp_l2.predict(X_test)
test_acc_l2 = evaluate_acc(y_test, test_preds_l2)

print(f"\nL2 Regularized MLP Validation Accuracy: {val_acc_l2:.4f}")
print(f"L2 Regularized MLP Test Accuracy: {test_acc_l2:.4f}")

"""With regularization, the test accuracy did not improve compared to the unregularized baseline. Instead, training loss increased a little, and test accuracy decreased significantly for L1, decreased slightly for L2.

This could be caused by regularization strength $\lambda = 0.01$, we'll explore hyperparameter tuning next.

#### Hyperparameters tuning
"""

# Define hyperparameter candidates to test
learning_rates = [0.001, 0.01, 0.05]
reg_lambdas = [0.0, 0.001, 0.01, 0.1]
reg_types = ['L2']

best_val_acc = 0.0
best_hyperparams = {}

for lr in learning_rates:
    for reg_lambda in reg_lambdas:
        for reg_type in reg_types:

            model = MLP(
                hidden_layers=[256, 256],
                activation="relu",
                seed=42
            )

            train_losses, train_accs = model.fit(
                X_train, y_train,
                learning_rate=lr,
                epochs=10,
                batch_size=64,
                reg_lambda=reg_lambda,
                reg_type=reg_type
            )

            # Evaluation
            val_preds = model.predict(X_val)
            val_acc = evaluate_acc(y_val, val_preds)

            print(f"Config -> LR: {lr}, Reg Lambda: {reg_lambda}, Type: {reg_type} | Val Accuracy: {val_acc:.4f}")

            # Track the best model config
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_hyperparams = {
                    'learning_rate': lr,
                    'reg_lambda': reg_lambda,
                    'reg_type': reg_type
                }

print(f"\nBest Hyperparameters Found: {best_hyperparams}")
print(f"Best Validation Accuracy: {best_val_acc:.4f}")

# Train final model using the best hyperparameters found above
best_model = MLP(hidden_layers=[256, 256], activation="relu", seed=42)

start_time = time.time()
best_model.fit(
    X_train, y_train,
    learning_rate=best_hyperparams['learning_rate'],
    epochs=25,
    batch_size=64,
    reg_lambda=best_hyperparams['reg_lambda'],
    reg_type=best_hyperparams['reg_type']
)
mlp_training_time = time.time()-start_time

# Final Test Evaluation
test_preds = best_model.predict(X_test)
final_test_acc = evaluate_acc(y_test, test_preds)
print(f"Final Tuned Model Test Accuracy: {final_test_acc:.4f}")

"""Based on the grid search results, the best hyperparameters Found: {'learning_rate': 0.05, 'reg_lambda': 0.001, 'reg_type': 'L2'}. The final tuned model has a test accuracy of 88.77%

### Experiment 4

#### MLP with 2 hidden layers and unnomalized images
"""

unnormalized_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))  # flatten
])

train_dataset_raw = datasets.FashionMNIST(root='./data', train=True, download=True, transform=unnormalized_transform)
test_dataset_raw = datasets.FashionMNIST(root='./data', train=False, download=True, transform=unnormalized_transform)

train_size = int(0.9 * len(train_dataset_raw))
val_size = len(train_dataset_raw) - train_size
train_dataset_raw, val_dataset_raw = random_split(train_dataset_raw, [train_size, val_size])

train_loader_raw = DataLoader(train_dataset_raw, batch_size=64, shuffle=True)
val_loader_raw = DataLoader(val_dataset_raw, batch_size=64, shuffle=False)
test_loader_raw = DataLoader(test_dataset_raw, batch_size=64, shuffle=False)

X_train_raw, y_train_raw = dataset_to_numpy(train_loader_raw)
X_val_raw, y_val_raw = dataset_to_numpy(val_loader_raw)
X_test_raw, y_test_raw = dataset_to_numpy(test_loader_raw)

mlp_unnormalized = MLP(hidden_layers=[256, 256], activation="relu")

train_losses_raw, train_accs_raw = mlp_unnormalized.fit(X_train_raw, y_train_raw, learning_rate=0.01, epochs=20, batch_size=64)

# Evaluate
val_preds_raw = mlp_unnormalized.predict(X_val_raw)
val_acc_raw = evaluate_acc(y_val_raw, val_preds_raw)

test_preds_raw = mlp_unnormalized.predict(X_test_raw)
test_acc_raw = evaluate_acc(y_test_raw, test_preds_raw)

print(f"\nUnnormalized 2-Layer MLP Validation Accuracy: {val_acc_raw:.4f}")
print(f"Unnormalized 2-Layer MLP Test Accuracy: {test_acc_raw:.4f}")

"""The baseline (normalized 2-layer MLP) has a test accuracy of 88.17%, the unnormalized 2-layer MLP has a test accuracy of 87.21%. So the accuracy dropped slightly, but the model still has a decent accuracy. This shows that while input scaling improves training stability and efficiency, MLP can adapt and learn robust decision boundaries from raw unnormalized images given sufficient epochs.

### Experiment 5
"""

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomInvert(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
    transforms.Lambda(lambda x: x.view(-1))  # flatten
])

train_dataset_aug = datasets.FashionMNIST(root='./data', train=True, download=True, transform=train_transform)
test_dataset_aug = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

train_size = int(0.9 * len(train_dataset_aug))
val_size = len(train_dataset_aug) - train_size
train_dataset_aug, val_dataset_aug = random_split(train_dataset_aug, [train_size, val_size])

train_loader_aug = DataLoader(train_dataset_aug, batch_size=64, shuffle=True)
val_loader_aug = DataLoader(val_dataset_aug, batch_size=64, shuffle=False)
test_loader_aug = DataLoader(test_dataset_aug, batch_size=64, shuffle=False)

X_train_aug, y_train_aug = dataset_to_numpy(train_loader_aug)
X_val_aug, y_val_aug = dataset_to_numpy(val_loader_aug)
X_test_aug, y_test_aug = dataset_to_numpy(test_loader_aug)

mlp_augmented = MLP(hidden_layers=[256, 256], activation="relu")

start_time = time.time()
train_losses_aug, train_accs_aug = mlp_augmented.fit(X_train_aug, y_train_aug, learning_rate=0.01, epochs=20, batch_size=64)
end_time = time.time()
mlp_aug_time = end_time - start_time

val_preds_aug = mlp_augmented.predict(X_val_aug)
val_acc_aug = evaluate_acc(y_val_aug, val_preds_aug)

test_preds_aug = mlp_augmented.predict(X_test_aug)
test_acc_aug = evaluate_acc(y_test_aug, test_preds_aug)

print(f"\nAugmented MLP Validation Accuracy: {val_acc_aug:.4f}")
print(f"Augmented MLP Test Accuracy: {test_acc_aug:.4f}")

"""The test accuray is 83.34%, compared to 88.17% without data augmentation. Because MLP rely on flattened 1D pixel vectors without spatial inductive biases, introducing random geometric distortions can make the exact pixel-to-pixel mappings harder for a flat network to optimize, leading to a slight trade-off in raw test accuracy.

Nonetheless, data augmentation remains a powerful regularization strategy for artificially increasing dataset diversity, preventing over-reliance on rigid spatial alignment, and improving out-of-distribution robustness.

However, in situations like X-ray for organs, digit and character recognition, applying a vertical flip or arbitrary rotation would completely corrupts its original organ position or semantic meaning, making it harmful.

###Experiment 6
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

cnn_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

cnn_train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True,transform=cnn_transform)
cnn_test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=cnn_transform)

#Split train and validation sets
cnn_train_dataset, cnn_val_dataset = random_split(cnn_train_dataset, [train_size, val_size])

cnn_train_loader = DataLoader(cnn_train_dataset, batch_size=64, shuffle=True)
cnn_val_loader = DataLoader(cnn_val_dataset, batch_size=64, shuffle=False)
cnn_test_loader = DataLoader(cnn_test_dataset, batch_size=64, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class ConvNN(nn.Module):
  """
  CNN with 2 convolutional layers, 1 fully connected layer and 1 fully
  connected output layer.
  """

  def __init__(self):
    super(ConvNN, self).__init__()

    # First Convolutional layer
    self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1, stride=1)

    # Second Convolutional layer
    self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=1)

    # Add pooling after each convolutional layer to reduce dimension by half
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    #Migh want to consider pooling one more time to further reduce the dimension of each output

    # First fully connected layer
    self.fc1 = nn.Linear(1568, 256)

    # Output fully connected layer
    self.fc2 = nn.Linear(256, 10)


  def forward(self, x):
    """
    Forward pass throught the network
    """
    # x: (N, 1, 28, 28) subject to change
    # First Convolutional layer
    x = self.conv1(x)  # (N, 16, 28, 28)
    x = F.relu(x)      # (N, 16, 28, 28)
    x = self.pool(x)   # (N, 16, 14, 14)

    # Second Convolutional layer:
    x = self.conv2(x)  # (N, 32, 14, 14)
    x = F.relu(x)      # (N, 32, 14, 14)
    x = self.pool(x)   # (N, 32, 7, 7)

    # Flatten spatial dimensions
    x = x.view(x.size(0), -1)  # (N, 1568)

    # First fully connected layer with ReLU
    x = self.fc1(x)    # (N, 256)
    x = F.relu(x)      # (N, 256)

    # Output fully connected layer
    x = self.fc2(x)    # (N, 10)

    return x

"""Instantiate model and move it to GPU:"""

cnn = ConvNN().to(device)

"""Training of the PyTorch CNN:"""

def train_cnn(model, t_loader, v_loader):
  # Define history arrays for plots
  train_loss_history = []
  train_acc_history = []

  # Define the loss function
  loss_fn = nn.CrossEntropyLoss()

  # Instantiate SGD optimizer
  sgd_opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

  epochs = 10

  print("Training CNN:")
  for e in range(epochs):
    model.train()
    running_loss = 0.0
    correct=0
    total=0

    for i, (images, labels) in enumerate(t_loader):
      # Move training data to GPU if active
      images = images.to(device)
      labels = labels.to(device)

      sgd_opt.zero_grad()

      # Forward pass
      predictions = model(images)

      # Loss computation
      loss = loss_fn(predictions, labels)

      # Backward pass
      loss.backward()

      # Update weights
      sgd_opt.step()

      # Accumulate loss for each epoch
      running_loss += loss.item()

      # Print progress every 100 batches
      if i % 100 == 99:
          print(f'Epoch [{e+1}/{epochs}], '
                f'Batch [{i+1}/{len(t_loader)}], '
                f'Loss: {running_loss/100:.4f}')
          running_loss = 0.0

    # Validation Phase
    model.eval()
    val_loss = 0.0
    train_loss_epoch = 0.0

    with torch.no_grad():
      for images, labels in v_loader:
        images = images.to(device)
        labels = labels.to(device)

        val_outputs = model(images)
        loss = loss_fn(val_outputs, labels)
        val_loss += loss.item()

      for images, labels in t_loader:
        images = images.to(device)
        labels = labels.to(device)

        train_outputs = model(images)
        loss = loss_fn(train_outputs, labels)
        train_loss_epoch += loss.item()
        train_loss_history.append(loss.item())

        _, predictions = torch.max(train_outputs, dim=1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()
        train_accuracy = 100 * correct / total
        train_acc_history.append(train_accuracy)

    # Average training and validation loss
    avg_train_loss = train_loss_epoch / len(t_loader)
    avg_val_loss = val_loss / len(v_loader)

    print(f'Epoch [{e+1}/{epochs}] - '
            f'Train Loss: {avg_train_loss:.4f}, '
            f'Val Loss: {avg_val_loss:.4f}')


  print("Done Training CNN!")
  return train_loss_history, train_acc_history

start_time = time.time()
cnn_train_losses, cnn_train_accs = train_cnn(cnn, cnn_train_loader, cnn_val_loader)
cnn_training_time = time.time()-start_time

"""Testing the PyTorch CNN:"""

def test_cnn(model, t_loader):
  model.eval()

  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in t_loader:
      images = images.to(device)
      labels = labels.to(device)

      test_ouputs = model(images)
      _, predictions = torch.max(test_ouputs, dim=1)

      total += labels.size(0)
      correct += (predictions == labels).sum().item()

  # Calculate accuracy
  accuracy = 100 * correct / total
  print(f'Test Accuracy: {accuracy:.2f}%')
  print(f'Correct: {correct}/{total}')
  return accuracy

cnn_test_acc = test_cnn(cnn, cnn_test_loader)

"""We tried to train a CNN with 2 epoch sizes: 5 and 10. With 5 epochs, we got a test accuracy of 90.59%. With 10 epochs, we got an accuracy of 91.22%, which is better.

To conclude, CNN increases the accuracy to 91.22%. This proves that introducing convolutional layers and pooling helps extract image features more effectively than a flat 1D pixel vector.

#### Comparison plot: Best MLP vs. CNN
"""

mlp_acc_pct = np.array(train_accs_2) * 100 if np.max(train_accs_2) <= 1.0 else np.array(train_accs_2)
mlp_loss = np.array(train_losses_2)

cnn_acc_arr = np.array(cnn_train_accs)
cnn_loss_arr = np.array(cnn_train_losses)

mlp_x = np.linspace(0, len(cnn_acc_arr) - 1, len(mlp_acc_pct))

plt.figure(figsize=(12, 4.5))

plt.subplot(1, 2, 1)
plt.plot(cnn_acc_arr, label='CNN', linewidth=2, color='blue', zorder=2)
plt.plot(mlp_x, mlp_acc_pct, label='Best MLP (2-Layer)', linewidth=2.5, color='orange', marker='o', markersize=4, zorder=3)
plt.title('Training Accuracy per Epoch: Best MLP vs. CNN', fontsize=12)
plt.xlabel('Training Step (aligned across epochs)', fontsize=10)
plt.ylabel('Accuracy (%)', fontsize=10)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(1, 2, 2)
plt.plot(cnn_loss_arr, label='CNN', linewidth=2, color='blue', zorder=2)
plt.plot(mlp_x, mlp_loss, label='Best MLP (2-Layer)', linewidth=2.5, color='orange', marker='o', markersize=4, zorder=3)
plt.title('Training Loss per Epoch: Best MLP vs. CNN', fontsize=12)
plt.xlabel('Training Step (aligned across epochs)', fontsize=10)
plt.ylabel('Loss', fontsize=10)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

"""#### Comparison Table"""

print("=" * 60)
print(f"{'Model Architecture':<25} | {'Test Accuracy':<15} | {'Training Time':<15}")
print("-" * 60)
print(f"{'Best 2-Layer MLP':<25} | {test_acc_2*100:.2f}%          | {mlp_training_time:.2f}s")
print(f"{'Convolutional Neural Network':<25} | {cnn_test_acc:.2f}%          | {cnn_training_time:.2f}s")
print("=" * 60)

"""###Experiment 7"""

cnn_train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Leaves tensor as (1, 28, 28)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset_aug = datasets.FashionMNIST(root='./data', train=True, download=True, transform=train_transform)
test_dataset_aug = datasets.FashionMNIST(root='./data', train=False, download=True, transform=test_transform)

train_size = int(0.9 * len(train_dataset_aug))
val_size = len(train_dataset_aug) - train_size
train_dataset_aug, val_dataset_aug = random_split(train_dataset_aug, [train_size, val_size])

val_dataset_aug.dataset.transform = test_transform

train_loader_aug = DataLoader(train_dataset_aug, batch_size=64, shuffle=True)
val_loader_aug = DataLoader(val_dataset_aug, batch_size=64, shuffle=False)
test_loader_aug = DataLoader(test_dataset_aug, batch_size=64, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model = ConvNN().to(device)

cnn_start_time = time.time()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)

epochs = 10

for epoch in range(epochs):
    cnn_model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader_aug:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = cnn_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} - Train Acc: {epoch_acc*100:.2f}%")

cnn_aug_training_time = time.time() - cnn_start_time

# evaluate on test set
cnn_model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader_aug:
        images, labels = images.to(device), labels.to(device)
        outputs = cnn_model(images)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

test_accuracy = test_correct / test_total
print(f"\nAugmented CNN Test Accuracy: {test_accuracy * 100:.2f}%")

# Compare time
print(f"MLP with data augmentation training time: {mlp_aug_time/20:.2f} seconds per epoch")
print(f"CNN with data augmentation training time: {cnn_aug_training_time/10:.2f} seconds per epoch")

"""Test accuracy increased to 91.63%, this confirms that combining CNN with data augmentation provides a solid performance boost and robust generalization. The tradeoff is that training time takes 46.38 seconds instead of 8.09 seconds per epoch.

### Experiment 8

Decided to use EfficientNetV2 (Large) since it has showed high accuracy with relatively small training times.
"""

from torchvision import models

pretrained_model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)

for name, _ in pretrained_model.named_children():
  print(name)

"""
Freeze Convolutional layers and replace avgpool and classifier layers with 2 fully connected layers."""

for param in pretrained_model.features.parameters():
  param.requires_grad = False

pretrained_model.avgpool = nn.Identity()
pretrained_model.classifier = nn.Sequential(
    nn.Linear(1280 * 4 * 4, 256),
    nn.ReLU(),
    nn.Linear(256,10)
)

pretrained_model = pretrained_model.to(device)

"""Transform the dataset to use it with the pre-trained model:"""

ptm_transform = transforms.Compose([transforms.Grayscale(num_output_channels=3),
                                    transforms.Resize(128),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                         std=[0.229, 0.224, 0.225])])

ptm_train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=ptm_transform)
ptm_test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=ptm_transform)

#Split train and validation sets
ptm_train_dataset, ptm_val_dataset = random_split(ptm_train_dataset, [train_size, val_size])

ptm_train_loader = DataLoader(ptm_train_dataset, batch_size=64, shuffle=True)
ptm_val_loader = DataLoader(ptm_val_dataset, batch_size=64, shuffle=False)
ptm_test_loader = DataLoader(ptm_test_dataset, batch_size=64, shuffle=False)

"""Train the fully connected layers of the modified version of the pre-trained model:"""

start_time = time.time()

pretrained_train_losses = []
pretrained_train_accs = []

# Define the loss function
loss_fn = nn.CrossEntropyLoss()

# Instantiate SGD optimizer
sgd_opt = optim.SGD(pretrained_model.parameters(), lr=0.01, momentum=0.9)

epochs = 10 # might change later depending on observed accuracy

print("Training pre-trained model:")
for e in range(epochs):
  pretrained_model.train()
  pretrained_model.features.eval()
  running_loss = 0.0
  correct=0
  total=0

  for i, (images, labels) in enumerate(ptm_train_loader):
    # Move training data to GPU if active
    images = images.to(device)
    labels = labels.to(device)

    sgd_opt.zero_grad()

    # Forward pass
    predictions = pretrained_model(images)

    # Loss computation
    loss = loss_fn(predictions, labels)

    # Backward pass
    loss.backward()

    # Update weights
    sgd_opt.step()

    # Accumulate loss for each epoch
    running_loss += loss.item()

    # Print progress every 100 batches
    if i % 100 == 99:
        print(f'Epoch [{e+1}/{epochs}], '
              f'Batch [{i+1}/{len(ptm_train_loader)}], '
              f'Loss: {running_loss/100:.4f}')
        running_loss = 0.0

  # Validation Phase
  pretrained_model.eval()
  val_loss = 0.0
  train_loss_epoch = 0.0

  with torch.no_grad():
    for images, labels in ptm_val_loader:
      images = images.to(device)
      labels = labels.to(device)

      val_outputs = pretrained_model(images)
      loss = loss_fn(val_outputs, labels)
      val_loss += loss.item()

    for images, labels in ptm_train_loader:
      images = images.to(device)
      labels = labels.to(device)

      train_outputs = pretrained_model(images)
      loss = loss_fn(train_outputs, labels)
      train_loss_epoch += loss.item()
      pretrained_train_losses.append(loss.item())

      _, predictions = torch.max(train_outputs, dim=1)
      total += labels.size(0)
      correct += (predictions == labels).sum().item()
      train_accuracy = 100 * correct / total
      pretrained_train_accs.append(train_accuracy)

  # Average training and validation loss
  avg_train_loss = train_loss_epoch / len(ptm_train_loader)
  avg_val_loss = val_loss / len(ptm_val_loader)

  print(f'Epoch [{e+1}/{epochs}] - '
          f'Train Loss: {avg_train_loss:.4f}, '
          f'Val Loss: {avg_val_loss:.4f}')


print("Done Training pre-trained model!")
ptm_training_time = time.time()-start_time

plt.figure(figsize=(12, 4))

# Plot Training Loss
plt.subplot(1, 2, 1)
plt.plot(pretrained_train_losses, label='Train Loss', color='blue')
plt.title('Training Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot Training Accuracy
plt.subplot(1, 2, 2)
plt.plot(pretrained_train_accs, label='Train Accuracy', color='orange')
plt.title('Training Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.show()

"""Testing the pre-trained model:"""

test_cnn(pretrained_model, ptm_test_loader)

"""Training with 5 epochs resulted in 90.74% accuracy, while using 10 epochs, we got 91.49%.

#### Comparison plot: Best MLP vs. CNN vs. Pre-trained Model
"""

epochs = lambda losses: range(1, len(losses) + 1)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(epochs(train_losses_2), train_losses_2, marker="o", label="MLP")
ax.plot(epochs(cnn_train_losses), cnn_train_losses, marker="s", label="CNN")
ax.plot(epochs(pretrained_train_losses), pretrained_train_losses, marker="^", label="Pre-trained")

ax.set_title("Training Loss per Epoch")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_xticks(range(1, 21))
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig("training_losses.png", dpi=150)
plt.show()

"""![training_losses (2).png](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABLAAAALuCAYAAAC+de9yAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAXEgAAFxIBZ5/SUgAA6vJJREFUeF7s3Qd8ldX9x/FvJglJSCBhCISNIIiLIQqIqLipioh771m12lZbi1r7d1Sr1bqq4hZFXMUtLkCU6QJkr7CTQAJJyL7/1++Ee0kgm4Tc8Xm/Xs8rcO/zPPec81xo+XrO74R5PB6PAAAAAAAAAD8V7qftAgAAAAAAABwCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAAAAAAAD4NQIsAAAAAAAA+DUCLAAAAAAAAPg1AiwAANBoSktLG/zejXFPAAAA+LdI/24eAACozrx58/TFF1/UeZBGjx6tnj171vm6unjooYf097//XRdccIGefvrpulxapSuuuEJvvfWW7r33Xt1yyy0Ncs/GkpaWpjfeeMPd/uabb1azZs0a66PQQBYsWKAPP/ywVnfr2rWrxo4dW6tz/VFJSYkefvhh17TLL79cKSkp/thMAAB8wjwej4fxAAAgMD355JO64YYb6tz4999/X6eddlqdr6uLPn366LffflNMTIyys7MVHR1dl8v3sGPHDiUlJamwsFAHHXSQfv755726X2P79ttvdfTRR7uPycrKUmJiYmN/JPbS66+/7gLX2jjxxBP1ySef1OZUv1RQUOD+bJr58+erb9++ftlOAAC8mIEFAEAA69evX6UBls0iWbVqlQuRjjnmmD16aLNHGpvNwPrXv/6lc889d6/DKxMbG6vHHntMb7/9tm6//fbGbj5CWFRUlK6++upqR+CAAw4I4RECAGDfYwYWAABBaNSoUS7EsiV3zz33XBD20P8xAyvweGdgxcfHa/v27YHXgTpgBhYAINBQxB0AAFSwZcsWbdiwocpRsSLqW7dubfBi6hYYNHSB9m3bttXr6ebm5tbrusZiYUN9+1Kf6xrjWVjVivqOq/XBajbVR3p6ujZv3lyfSxtEfftsS2Vt6Wl92LX1DeCKi4uVk5NTn48FAKBREWABABDC2rVrp9atW2vlypWuOHr37t2VnJzslh6WZ+HBv//9bw0YMMAtB2zVqpUrSj506FBNmDCh0hEcN26cu/dVV11V4X1bVmivX3vtte6+Vui9ffv2atGiheLi4nT44Yfr66+/rvSeZ599trvW7lGefYa9/vjjj7t/fFtdMKuXZXWn7L4nnHCCFi5cWO2T/vjjj9151jebgdOhQwf97W9/U35+vq8vt9122z77ttjYPPjgg67YvtUqsr60bNlSF154YbUBowVF7777ro488kglJCS46+ynLSWdMmVKle3/4YcfdOqpp7pi3jZmtmTz0EMP1UsvveTuWRcdO3Z0z2PZsmVatGiRu6/d09rRq1cvVzS8plApIyNDl112mXse1gd7JtYe2xCgsqDTglf7TDssNHr22WfdM2zTpo2GDx9el+bXi20qYJ99//33u3ptf/3rX9332tptf6ZOOumkWm24YP078MAD3TO3523Xn3nmmVq+fHm17bJnZDXxrJaV/dm08bb2nHPOOW6zh5rMmjVLI0aMcNfac+rUqZNbqmt9AQDAL1gRdwAAEFxOPfVUSxw8V1xxRbUdi4yMdOc9/PDD7qf3SEpK8l2XnZ3tGTJkiO+9mJgYT7du3TyxsbG+1x555JE9Pue2225z759zzjkV3rvvvvvc6xdccIHn/PPPd7+Ojo72JCYm+u4XFhbmeeutt/a454knnujOsXuUZ59hr997772egQMHul/HxcV5mjdv7runfcaPP/5Y6Xjccccd7jO9/W/durXv97/73e88t956q3vvmmuuqfUX5ZtvvvHdLysrq9bXmfXr13uOOuoo3/VRUVEVxiclJcXz8ccfV3rPG2+80Xdd27ZtPYcddpinVatW7jXr44svvrjHdS+//LLvGnsOhx56qKdDhw6+12644YY6td++I/Z5H374oSc5Odn92r4v8fHxvnu2b9/e8/3331d63++++67C57ds2dLTrFkz37UDBgzwZGRkVLjWfu99frt/n3v37l2r9r/22mvuHtbOurI/a3btnXfe6Rk1apRvvO1ZedsVHh7uvqOV2bp1q+86Oz8iIsL123ttQkKC54033qj02szMTM8pp5ziO9eutWfvvdZ+b8+4vPz8fN/7zz33nG987XlZO73XDho0yFNSUlLX4QAAoMERYAEAEITqGmBZ4HDyySd7Zs6c6cnLy6sQuFx11VW+f9S/9NJLnqKiIjdixcXFngceeMD3D/VffvmlwkjWFGB17NjR06ZNG88777zjKSwsdNfOnTvX06dPH3dPe3/Hjh0V7llTgGXXWFgxbdo0949uOz755BP3OXbP4cOH7/G033vvvQpBzbp169w5W7Zs8Tz44IPuH/PeAGhfBVj2LKy9FmC8//77ntzcXE9paann119/9YwYMcIX0Hnb6uUNzSzwevXVV901xp7Zn//8Z9915cMfCz8s3LPP+8tf/uKCDS8LTLzBno1pbXkDLAsCU1NTPV9//bVrg31nZsyY4enZs6f7vC5dungKCgoq3NbCPm/oY897yZIlvj7873//8wUzNkbllQ+w7PPPPfdcz08//eS+QxbC1kZDBFjWZ/vOPPTQQy6UMmvWrPFcdtllvu/Zl19+uUdzvO9b6GrPztvmxYsXe84880xfqLVgwYI9rr3ooot8z/b111/3bNu2zZ2zceNG333tOdp4eJUPsCy0vPTSS935Jicnx/OnP/3J197nn3++NsMHAECjIsACACAI1TXAOvroo6ucZfHBBx94LrzwQjebpjI2Q8PCiPvvv7/C2zUFWHZNZbOI7B/Z3tBk9uzZFe5ZU4BlwYU38CjPghjvDCQLg7wsVOnVq5d7z4K6ylgQ4Z2Nsi8CrM8++8wXVvz88897NMkCnyOOOMKdc8kll1R4f9y4ce51m42zOwvzbCbZU089VSHAmjx5srvGZuxUxmbXWZC3bNmyWv9J8QZYFoytWrVqj+s2b97sm1302GOPVXjfG5zYDDRvAFfe9OnTfd+PWbNm+d4qH2CNHTu21m0tzxtgWbttll91x+6z6rwzsGws//nPf1b6+d6ZgjZLsDybGeid9TRlypRKn513VtcJJ5xQ4X37M+L982IBZmUs7LNQ8+677/a9XT7AOvbYYyu97vjjj3f9sQANAICmRoAFAEAQqmuAVdXSpNo477zz3D9yr7/++gqn1xRg2RK1qnTq1Mnd02aTlFdTgLX7P+69bEaKN4QqHwrNmTPHvW5LKVevXl1pc2w2incp174IsM466yzXJvtZFW/oZEvDys+YsuVpdq3NQiv/enUsRPQu8Vu7dm1tHnmNvAHW7gFbed4ZYYcffniF171jbUFVVWwmnbX5rrvu8p1SPsD66quvamxjZbwBlve7Ut3P3YM5b4Bly2/tO1MZm0HnvefSpUt9p3iXfQ4bNqzKdltQ5b02LS3Nd961117rXreZeVXZtGmTb1aWV/kAa8KECZVe+vjjj7t79+vXr17jCQBAQ4r0i0JcAACgSXXt2rXWn287FFpB6VWrVumnn37SBx984K61nfLqYv/996/ydCsCvmbNGreDXF1UdU8rSm1FrW03u/L3XLJkibu9Fa+3otWVscLyVjz8q6++qktT6s2KnhsrfF4VKwgeGRnpdoyzQulWuNucdtppuvfee909DjvsMF1zzTUaOXKkK5weFhZW6e2GDBmi/fbbzz3X/v3767rrrnP3tz7bZ+yNo446qsrLjz32WD3wwAO+Z2CssLvtcBkREeEKtc+cObPS6+37YebPn1/p+3X5PlcmKipK119/fbVdt+9TZWzc7TtTGSvO3rZtW23atElLly5Vjx493Gm1eea2gYJturBx40YtXrzYNwa1udYK2Venqj833nGu659DAAAaw979vxIAABAUqgo3vGz3uueee87tomYBQ3kWNtSH7XZWlfDw+m2UXNd7WohgqgqvvGp6v6FYaONtU5cuXaq8rY25hQsWIv7222++AOuggw7Syy+/7IIr23XxpptucvewXfBOOeUUXXzxxW43wvIsiLFdC22HRwsNbfdIOyyEsV3pzjvvPPdefZ5JampqlX3o3Lmze8++T5mZma6N3kDRdmCsLvzysp0KK1PT97km9j169NFHazqtUtX12Vi/LcCyvlpQaCyQMtU9c+/7FmDZM7cAsC7XVqeqPzf1eeYAADQWAiwAAFCthx56SH/605/cOfYP2iOPPFIHH3ywmz1iM3Zef/11F24FIpuZZXJycqptfk3vNxQLXrzhi8djq7eq5n1/95DBAqfjjz9eEydO1Icffqjvv//eBUSvvPKKO6699lo99dRTFW48ePBgF4r873//03vvvafp06dr/fr17no7nn32WX388cdq3rx5nbpqM8SqUlRU5Htr95leNgPKQrOa2Mw5f1Nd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N1nY8vbbb2vw4MEuyElJKZvMkJaWpqOPPlorVqzQsGHDXHC1cuVKFyhZyPXdd99pwIABtR7qoUOHuhpdL730kqKjo3Xeeee5a72f522PFaOfNGmSC4w6dOjgAibz9ddf66STTnIzmo4//ngddNBBbomgtf3kk092taUGDhzoa4/1dffZZHat9dnqcM2dO1fnn3++C+msT3/729/czK5x48ZV6NMf//hH/fOf/3Sz2c4991w3lp999pkLwGbMmOGCrPL+8pe/6P/+7/9cePW73/1OLVu2dG23NvtLMfm6IMCC3+uS3FwdkmK1LqusuJzNwhp9WEe/bzcAAACA0GVL3LYXbW+QAXhnyTsVZl952SysNxa94UKs2iouKpvZE+mpPA5IiEpwBccby9SpU92t+/Tps8dHWHjzww8/7BFG/fnPf3bh1fjx43XppZf6rvv00091yimn6PLLL3chUGRk7SKOq666yh1vvvmmm1313HPPVdrdyZMna9q0aTriiCMqvP/aa6+5GVIWgNlsLi8Lwqw9999/v959t+YaZbb00JZT/vbbb24mV1FRkebNm+cCNpuJZgGUt082O8xmqh111FH64IMPXLuN1Riz0MzG5uyzz3bhlFm0aJEefPBBpaamugL6NgvMWGg2duxY17dAU7unCzQh+8vzqP1TNGFWmmvFtKUEWAAAAAD8m4VXQyYMafRGPjLnEXc0lO/O/U4tols01O0q+Pzzz93sItuZ77LLLtvjM2644YY9wisLrmzZnM0gKh9eGVsOZ6GNvf/zzz+rf//+Ddruq6++eo/wythMp0cffdTNbCrvxBNPdLOiyi+PrI6FnBYyWXjlddhhh2nkyJFuOeWqVat8wZPt3mjnv/jii77wythSQmuLzfh69dVXfQHWv//9bzeT7J577vHdw9hSR1siafevapmivyLAQkAY2qN1hQDL/uA25n8VAAAAAADUny1de/75sqLzFpTYkr/MzEwXXt1333069NBD97j5AQccsMdrFkzZv/969uzpZlmVZ/e1GUZm4cKFvgCrS5culRaAP/XUU6ucbVWZytrj5Q2vsrKyXE0p22nQZpfZLCqra1Ub9m/aymaiWfuNFY73zpz66aef3LJKK/S++zjY+FgIZmPg5Q3RTjvttD2aYssH+/Xr5+p4BRICLASEIT2SZbNYbaOJjJwCVwvrgP0a578KAAAAAAD2zubNm7Vt2zZ3k/DwcBfE2Cyq6667rsp6VXbe7rwFxx955BF3VGXx4sW+t6w4emU77rVuvau+cm1U1h5jy/BsmeDrr7+u5cuX+25lNaZqu4zRWJjnrQlWnr1enn2e1QGzoKq6Wl/lx8BmrlnR9latWlXaVQv+CLCARpDUPFoHdUzSz2lZ7u7TlqYTYAEAAADwW1ZLypbj7Q3bZbC2ywNvG3Cbzuh5Ro0f56uBFVV1DayGYLv3WW2qvWVL5IzVrDrmmGMq3M67BM5Co169evneq2wnwIZkuw9a8XjbAfD22293ywwtoLMZW3UNyWrDCs1b0XkrMm91sKpSfpWS1cjasGGDmxFWWUhmBeMDDTOwEDCG9UgpF2Bl6KqjugdM2wEAAACEFgsT9qaWVGFJoV5d+GqtB83OPbf3uTXuSFgUVuTuWVmo4Y969+7tmmVBltW7Ks/CmX3dlzVr1rjwympO2e6H5cfRArUdO3YoPj6+QYfSZoJZWLZkyRKdeeaZtZrlZYGaLSO045BDDqnQHquNVX62VqDYc34e4KeG9SzbQtXMWrlF+UUlftpSAAAAANg7NvvKdhmsrU15m/Te0vdqe3rAsCVzNqvplVdecTW0dvfAAw+4Qui2ZLGubKlebetVeW3atMn90mpI7R4CWmH0goKCujajVk466SS3lPDpp5/e43yrE2ZLM223QS8rBG9sJtzuJk6cqI0bN9bqc/0JARYCxqGdWqp5dNla4ILiUs1etSVg2g4AAAAAtWWzr5779bnanu5j19i1wcRmXv39739Xenq6W0L49ddfKzc3181Gsh32bFfDhx56yO2uV1dWGH7Lli0aP3682/HPAqKaWHBlM6wmTZqkN9980xVVt1pfb7zxhq644ooq62btrTvvvFNt2rRxSxYttFu7dq1bBvjRRx/p9NNPd8HWb7/95vuYK6+80hWDf/nll3Xrrbe6mljWV/u9vdexY8e9bdI+R4CFgBEdGa4juiX72jt9aUbAtB0AAAAAaquus6+8gnUWlgUuFtpYQGMhlgVIVvPqH//4h5ud9eGHH/p2BayLcePGuVlUVqura9eu+vjjj2u83IIy213Rlgqee+65ri5VYmKizj//fBcUVVU0fW/ZrodffPGFunfvrjvuuMMVYbc6V7azooVvN954o6699lrfx1jdrP/9739uKeGjjz7qrktOTtYll1yi66+/Xscdd9zeNmmfowYWAootI/xyUdnU0KlLM3RHQLUeAAAAAGpmxdh/1/13NZ9YiYjwijvY7WtWo8lCkyFDhtT6o0844QQXxgwaNKjSa6wG1J/+9Cc308hmYNmSOQto+vbtq7Fjx7pr68PCn19//dXNYsrJyVG3bt3cbSwke+aZZ6rsg9Xi6t+/v1599VWtXLnShWhjxoxxxdzbtWu3xy6CtmOht16X1913311lIXW7/4EHHujqXpV30EEHae7cua69P/30k9avX+92XLQxt7HYnc0WmzNnjj744APNnj3bhXUnnniijj/+eH3zzTcaPHhwoxSdbyxhHtuHEX7H++WzgmuBKiOjbIaUJdINZdnmHB33r299t5v9l+PUOqFZQ92+So3Rl6YSTH0xwdSfYOoLz8a/BdN3jb74L56N/+LZ+C+ejX+q6rmUlpb6CmHbbCALWQJBUxQ+byzB1Bfjj/2p6/e8MbOMwPgTBuzUvXWc2ifuWtv83TKWEQIAAAAAEOwIsBBQbCvaoeV2I5y6ND2g2g8AAAAAAOqOAAsBZ1jP1r42WyF3VsECAAAAABDcCLAQcIb0SFFYWFmzN28v0JJNOQHXBwAAAAAAUHsEWAg4reKidWD7RF+7p7GMEAAAAACAoEaAhYA0rFwdrGlLKeQOAAAAAEAwI8BCQCpfyH3mykzlF5UEZD8AAAAAAEDNCLAQkPp3bqnYqAjX9vyiUs1bvTUg+wEAAAAAAGpGgIWA1CwyQoO7tfK1fSrLCAEAAADsQ2HenaUklZaW7sNPBvad8t/t8t/5pkCAhYA1tGdrX9unL0sP2H4AAAAACDz2j/no6GjX8Nzc3MDrAFAL3u+2fdebOsCKrEV7Ab90VLlC7vPXbVNmToGS45v5ZVsBAAAABJ+EhARlZmZq06ZNrnNxcXEKD/fveSLeGTXBMGssmPpi/Kk/1hYLr7zfbfuuNzUCLASsHm3i1bZFM23aVuD6MH1Zhk47pEPA9gcAAABAYElOTnb/yM/Pz9f69esDovEej8e1s6ln0zSEYOqL8df+xMTEuO96U/PvaBiohv2FO6z8MkLqYAEAAADYhyIiItSpUyf3j3vvckJ/V1JS4o5gEEx9Mf7WH/tO23fbvuP2XW9qzMBCQBvWM0WT5q51fZi2NMMl1sHwXxIAAAAABAb7h32bNm3cYf8e8c6i8VcZGRmuaSkpKf7axFoLpr4Yf+qP/bva3/5tTYCFgDakx66/dDduy9fy9Bz1aNP0a3MBAAAAhB5//Ef/7rw1uvy9VldtBFNfTLD1p6GxhBABLSW+mfq2b+Hrw9QlZf81AQAAAAAABA8CLAS8oeV2I5y2ND3g+wMAAAAAACoiwELAO6pcIfcfVmxRQXFwFCQEAAAAAABlCLAQ8Pp3bqmYqLKv8o6iEs1bnRXwfQIAAAAAALsQYCHgxURFaFDXZF8/WEYIAAAAAEBwIcBCUDiqXB2s6cso5A4AAAAAQDAhwEJQKF/I/dd12dqaWxgU/QIAAAAAANTAQpDo1TZBrROaud54PNJ3y5mFBQAAAABAsGAGFoJCWFiYhpVbRjhtCQEWAAAAAADBggALQaNCgLU0XR6bigUAAAAAAAIeARaCxpAeKb6+rM/O14qM3KDpGwAAAAAAoYwAC0GjTUKMerdL8PVn2pL0oOkbAAAAAAChjAALQeWo/Vv7+jN9GXWwAAAAAAAIBgRYCCrl62B9vzxThcWlQdU/AAAAAABCEQEWgsrALq0UHVn2tc4tLNGPa7YGVf8AAAAAAAhFBFgIKjFRETq8aytfn1hGCAAAAABA4CPAQtAZWm43wqlLqYMFAAAAAECgI8BC0BnWc1ch91/XZikrrzDo+ggAAAAAQCghwELQ6d0uQSnx0a5fpR5pxvLMoOsjAAAAAAChhAALQSc8PKzCMsJpS9ODro8AAAAAAIQSAiwEpfLLCKcuyZDH4wnKfgIAAAAAEAoIsBCUhvZM8fVrXdYOrcrMC8p+AgAAAAAQCgiwEJTatohRr7YJvr5NZxkhAAAAAAABiwALQav8LKypSzOCtp8AAAAAAAQ7AiwErWHllhF+vzxTRSWlQdtXAAAAAACCGQEWgtbhXZMVHVH2Fc8pKNbPaVlB21cAAAAAAIJZZDB3ripr1qzRm2++qWXLlqlFixY67rjjdOKJJ9ZpKF577TVlZmZWec0FF1yg5OTkOt0TDSs2OkIDurTUjOVlz8mWEQ7o0qphPwQAAAAAADS6kAuwvvnmG5122mnatm2bb3AfeeQRXXLJJXruuecUGVm7Ibntttu0adOmKh+QhWIEWE1vWM/WvgDLCrnfOnL/pm8UAAAAAACok9qlNUFi9uzZbqZVWFiYnnzySZ100klavny5/v73v+ull16Sx+NxP2tSUFCgzZs3q3fv3vrPf/5T6eldunSp6TbYB6wO1oOfln3QT2lZyt5RpMTYqH3wyQAAAAAAoKGEVID1z3/+04VPb731lsaOHevGsGvXrjr88MM1ePBgtyzw7rvvrjF8siWIFnYdcMABOvbYYxvqWaAR9NmvhVrFRWtLbqFKPdL3yzN04oH7NcInAQAAAACAxhIyRdzXrVun9957T926dfOFV14JCQm67rrrVFJSoqeeeqrGsbYAy3Tq1KnGc9G0wsPDNLRHiq8R05ZmNG2DAAAAAABAnYXMDKxZs2apuLhYZ555ZqWDNGbMGN1www2aMWNGjYO4e4C1fv16F36lpqbWeO3u+vbtW+k1trTRliFmZARu4JKdnV3n8WgMh7SL0f9+LrvzN4s2KSOj7jOw/KUvDSGY+mKCqT/B1BeejX8Lpu8affFfPBv/xbPxXzwb/xRMz4X/j+bfguG7ZtlIREREowx0yMzAWrt2rRtAm4FVmbZt2yo2NtZ3XnVWr17t3raaWhYydejQwc3GatOmjR566CGVlpY2ysNC/RzepYXvwnXZBVqblV+/GwEAAAAAgCYRMjOwvAGWBVVVsfdsqaEFUOHhVWd73hlYkyZN0siRI93sLbvuww8/1J/+9Cf9+OOPmjBhQq0e6IIFCyo9zzszKyVl1/K3QNXUfbAh7NFmmZZtznFDOD+jRIeUW1ZYF03dl4YUTH0xwdSfYOoLz8a/BdN3jb74L56N/+LZ+C+ejX8KpufC/0fzb4H8XWus2VcmZAKs/PyyWTdRUVXvQNesWTO3zNCO6OjoKr/RDz74oK688krtt99+FQq+r1ixQsccc4zefPNNnXfeeRo1apR//6kIIbYboTfAmrY0XRcM7hxCvQcAAAAAILCFzBLC9u3buyeVnp5e5RPbtGmTWrduXW14ZeycI444Yo/dCm154sMPP+zOmThxYmB/M4LMUT1b+3o0Y3mmiktY5gkAAAAAQKAImQCrY8eO7plYwfXK2AytrKws33n1NWLECHfpL7/8Ut9boBEc3q2VoiLC3J235xfr57X+UWAeAAAAAADULGQCrN69e7vR+OyzzyodlU8//dS97j2vOhs2bHA1ryrjXaqYkJBQ8+hjn2keHan+nVv6Pm/60sDd3REAAAAAgFATMgFW//79deihh2r69OlatGjRHs/5hRdecK9ZbauanHXWWW6m1rJly/Y49YMPPnCvHXLIITXdBvvYsHLLCK0OFgAAAAAACAwhE2CZ3//+9/J4PK64+qpVq9xrhYWF+stf/uJ2EDzooIN09NFH+57cb7/9pqOOOsq9X94ZZ5zhfnvhhRf6diQ0kydP1p133qnY2FjdfPPNgfENCCFWyN3rx7QsbcsvCqHeAwAAAAAQuEJmF0Jz8cUXa+HChXrooYfUtWtX9erVS2vXrlVubq569uzpmz3lZbsJTps2Td99953uuOMOxcfHu7duueUWffvtty6w6t69u7s2MzNTmzdvVkxMjJ599ln16NEjcL8VQapv+0S1bB6lrXlFKin16IflmTq+b7sg7S0AAAAAAMEjpGZgmQcffFCvvPKKm1mVk5OjTp066frrr3chVZcuXSo82QsuuEAnnXSS7r33Xl94ZcLDw13Y9frrr+uEE05QQUGBu48tP/z555910UUXBc83JIhEhIfpyB67ZmFNow4WAAAAAAABIaRmYHnZ0j87amIzqz7++ONKTwsLC9N5553nDgSOo3qm6KNfNrgGT19GIXcAAAAAAAJByM3AQmgbWq6Q+8qMXKVtyQvtAQEAAAAAIAAQYCGkdEiKVbfWcb4+s4wQAAAAAAD/R4CFkHNUuVlY05elh1z/AQAAAAAINARYCDlDyxVy/25ZptuREAAAAAAA+C8CLIScwd2TFRke5vqdvaNIv67LDrkxAAAAAAAgkBBgIeTEN4vUYZ1a+vo9bQnLCAEAAAAA8GcEWAhJw3qm+PpNIXcAAAAAAPwbARZC0rD9W/v6PW/NVuUUFIfkOAAAAAAAEAgIsBCS+nVIVGJslOt7calHPyzPDMlxAAAAAAAgEBBgISRFhIdpSI9kX9+nL8sIyXEAAAAAACAQEGAhZA3tsWsZ4dSlFHIHAAAAAMBfEWAhZJUv5L4iPVfrsnaE7FgAAAAAAODPCLAQslJbNVfXlDhf/6czCwsAAAAAAL9EgIWQNrRHiq//U5dSBwsAAAAAAH9EgIWQVn4Z4XfLMlRS6gnp8QAAAAAAwB8RYCGkDe6e7HYkNFl5RVqwPjukxwMAAAAAAH9EgIWQ1iImSoemJvnGYBrLCAEAAAAA8DsEWAh5Q3vuqoM1jULuAAAAAAD4HQIshLxhPVv7xmDu6q3KLSgO+TEBAAAAAMCfEGAh5B3cMVEJMZFuHIpKPJq1ckvIjwkAAAAAAP6EAAshLzIiXEd2T/aNw1SWEQIAAAAA4FcIsACpwjJCCrkDAAAAAOBfCLAAF2DtKuS+bHOONmTvYFwAAAAAAPATBFiApM7JcerUqrlvLJiFBQAAAACA/yDAAnYqPwtr+tIMxgUAAAAAAD9BgAXsVCHAWpah0lIPYwMAAAAAgB8gwAJ2OqJ7isLDyn6zJbdQCzdsY2wAAAAAAPADBFjATomxUTo4Nck3HtTBAgAAAADAPxBgAeUM69na97tpS9MZGwAAAAAA/AABFlDOUT1TfL+bs2qrdhSWMD4AAAAAADQxAiygHFtCGN8s0r1SWFKqmSszGR8AAAAAAJoYARZQTlREuI7onux7hTpYAAAAAAA0PQIsYDfDyi0jnL40g/EBAAAAAKCJEWABuylfyH3xpu3atC2fMQIAAAAAoAkRYAG76ZLcXB1bxvpeZRkhAAAAAABNiwAL2E1YWNhuywjTGSMAAAAAAJoQARZQifLLCKcvy1Cpx8M4AQAAAADQRAiwgEoc2T1ZYWFlb2TkFGpZeh7jBAAAAABAEyHAAiqR1DxaB3VM8r3zw6psxgkAAAAAgCYS2USfC/i9o3qm6Oe0LNfOl2at19dLtyopPkaDuyVr7IBUtU5o5vd9AAAAAAAgGBBgAZXILyrRwvXbfO9syy/RrxtyJOW4XQkfm7JEY/qnatyoPoqJimAMAQAAAABoRCwhBHZj4dXF42fpy0WbqxybohKPJsxa486z8wEAAAAAQOMhwAJ2c8/kBZq5ckutxsXOu2fywlqdCwAAAAAA6ocACyhn8/Z8TZq7tk5jMmlumtK3F9TpGgAAAAAAUHsEWEA5E2enueWBdWHnT5yTVpdLAAAAAABAHRBgAeXUdung7n5Ykck4AgAAAADQSAiwgHJyCorrNR71vQ4AAAAAANSMAAsoJ75ZZL3Go77XAQAAAACAmhFgAeUc3rVVvcZjcLfkel0HAAAAAABqRoAFlDN2YKqiIsLqNCaR4WEaOyC1TtcAAAAAAIDaI8ACymmTEKMx/TvWaUyaR0cov6ikTtcAAAAAAIDaI8ACdjNuVN86LSXcll+s0U/P0Px12YwlAAAAAACNgAAL2E1MVIRevmyQzh3UqcrlhLbM8MAOLXxXpm8v0NnPfq+pS9IZTwAAAAAAGlj9tlwDgpyFWPeP7qdbR+6viXPSNHXRBuUVliopPsYVbLeaV60Tmumt2Wt053vzVVLqUW5hiS57aba77ixqYgEAAAAA0GAIsIBqWEh1/YgeOrtfkjsrJSWlwtlnD+zk6mZd9/o87SgqUXGpR7dP+kUbs/N1wzE9FBZWt4LwAAAAAABgTywhBPbSiN5t9NbVg5USH+270yNfLHEzs4pLSvfy7gAAAAAAgAALaAAHdUzSu9cOUdeUON/dJsxao6tfnau8wuIG+AQAAAAAAEIXARbQQDolN9c71x6pQzuVLTc0Xy7arHOfm6mMnIIG+hQAAAAAAEIPARbQgFrFReuNKwZrZJ+2vrv+nJalM5+eoVUZuQ34SQAAAAAAhA4CLKCBxUZH6JkL+uuCwZ18d16dmedCrJ/Sshr40wAAAAAACH4EWEAjiAgP099PO1B/OrG37+6ZuYU657/f68vfNjXCJwIAAAAAELwIsIBGEhYWpmuP7q5Hzz5YURFh7lPyi0p15Stz9MbMNY30qQAAAAAABB8CLKCRnXFoR7106SDFN4t0n1Tqke5871c98vlieTyeRv50AAAAAAACHwEWsA8M6ZGiiVcfobYtmvk+7Ymvlum2t39RUUnpPmgBAAAAAACBiwAL2Ef6tG+hd68bop5t4n2f+M68tbrspdnKKSjeR60AAAAAACDwEGAB+1CHpFhNuuZIDerayvep05Zm6Oxnv9fmbfn7sCUAAAAAAAQOAixgH0tsHqVXLhukUw7az/fJC9Zv0xlPzdCyzTn7uDUAAAAAAPg/AiygCcREReiJcw7V5UO7+j59XdYOjXlmhuas2tIELQIAAAAAwH8RYAFNJDw8THed2kd/PeUAhYWVNSIrr0jnPT9Tn87f0EStAgAAAADA/xBgAU3simHd9J9zD1N0RNkfx8LiUl37+jy99N3KJm4ZAAAAAAD+gQAL8ANWD+vVywepRUyka43HI909eaHu//g3lZZ6/KCFAAAAAAA0HQIswE8c3i1Zk649Uu0TY3wtenbqCt381k8qKC7xk1YCAAAAALDvEWABfmT/tgl67/oh6t0uwdeq//28XpeMn63sHUV+1FIAAAAAAPYdAizAz7RtEaO3rzlCQ3ok+1r2/YpMjX3me23I3uFnrQUAAAAAoPERYAF+KCEmSi9eMkhnHNrB17rFm7Zr9FMztHjjdj9sMQAAAAAAjYcAC/BT0ZHh+tfYg3Xt0d19LdyQna8xz8zQjOUZftpqAAAAAAAaHgEW4MfCwsL0pxN76++n9VV4WFlDt+cXu5pYVhsLAAAAAIBQQIAFBIALj+iiZy7or2aRZX9kC0tKddOEH/Xfqcvl8XgCoAcAAAAAANQfARYQII7v205vXDlYLZtH+Vr8fx8v0j2TF6qklBALAAAAABC8CLCAANK/c0u9c+2RSm0V62v1SzNW6YY35im/qCSAegIAAAAAQO0RYAEBplvreL177RD165Doa/kn8zfqgudnKiuvMMB6AwAAAABAzQiwgADUOqGZ3rxqsI7u1drX+jmrt+rMp2cobUteAPYIAAAAAICqEWABASquWaSeu2iAxg7o6OvB8vRcjX56huavyw7QXgEAAAAAsCcCLCCARUWE68EzD9LNx/X09SJ9e4HOfvZ7TV2SHsA9AwAAAABgFwIsIMCFhYXp5uP214Nn9lNEeJjrTW5hiS57abYmzV0b4L0DAAAAAECKZBCA4HD2wE5qkxCj616fpx1FJSou9ei2t3/Wxuwdun5ED2XkFOqt2Ws0bfFG5RWWKik+RoO7JWvsgFRXUwsAAAAAAH9FgAUEkRG92+itqwe72VcWWJmHP1+i935cp9Vb8lRc4inX2xxNW5qhx6Ys0Zj+qRo3qo9ioiKCaDQAAAAAAMGCJYRAkDmoY5LevXaIuqbE+Xpmxd0rhle7FJV4NGHWGl08fpbyi0qCbDQAAAAAAMGAAAsIQp2Sm+uda49Uclx0rXs3c+UW3TN5Ya3PBwAAAABgXyHAAoJUcWmpsncU1al3k+amuV0MAQAAAADwJwRYQJCaODvNFXKvC1tOOHFOWl0uAQAAAACg0RFgAUHKlgTWxw8rMutzGQAAAAAAjYYACwhSOQXF9epZfa8DAAAAAKCxEGABQSq+WWS9ehYdwV8LAAAAAAD/wr9UgSB1eNdW9erZj2uy9O8pS5VbzxlcAAAAAAA0tJALsAoLC/Xpp5/q2Wef1aRJk7RlS/3qBO1u5cqV+u677zRnzpyGfkZAvYwdmKqoiLA6X1tYUqpHpyzR8H9+rZdnrFJhcWmd7wEAAAAAQEOq3xqjADV//nyddNJJWrt2ra8HzZo100svvaRzzjmn3r3atm2bhg0bpnXr1qlLly4uzAKaWpuEGI3p31ETZtV+V8HoyHBfYJWRU6hx/1ug56ev0B9G9tLvDm6v8PC6B2IAAAAAAOytkJmB9csvv+ioo47Shg0bdMMNN7jZV/fcc48SExN13nnnafz48fUeyzvvvNOFV4C/GTeqb62XEtqSw+l/GqHrR3RXTNSuvxrStuzQzW/9pFOemK6vF2+Wx+Pxt24CAAAAAIJcyARY9957r7Zu3aqnnnpKTzzxhM4880z97W9/02effab4+HgXQtnywrr64Ycf9PTTT7uZXdHR0XW9HGhUMVERevmyQTp3UKcqlxPaMkN7386zWVu3n9BbU28fofMP76SIcjOuftuwTZe+OFvn/PcHzVuztVHbDQAAAABAeSERYKWlpen9999Xr169dNVVV1UYgEMOOUQXXnihNm3apLfffrtO347i4mJ3v9jYWBdihYeHxHAiwFiIdf/ofprx52N1+wm9dHjnFuq3X7yG9Uxxv7fX7X07z6tNixj944x+mnLrcJ160H4Vejxz5RaNfmqGrnpljpZt3h5gowEAAAAACEQhUQPLZlmVlJRUWefK6l/ZzKyPPvpI559/fq2f48MPP6xff/1Vjz76qDp37lzr68rr27dvpdctX77c1dPKyMio1339QXZ2tj80o0EEQ1+setXZ/ZJ0YqeyOla2fNYp2K6MgsqDqARJdx/fSWcflKz/TFujmau3+cbz84WbNOW3TTq1b2tddWQHtWvRrEHGuq6C4dl4BVNfTDD1J5j6wrPxX3zP/BfPxn/xbPxXMD2bYOoL/z/AvwXDd82yl4iIXZMjGlJITBnyFm0/8MADKx07b4hUvrh7TSxgsmWJ/fv314033ljT6UBAO6BdnJ486wA9dVZv9Wkb5+tLqUf63/x0jX7hZ/37mzXK2lEU0P0EAAAAAPinkJiB5Q2m2rRpU+lTaNmypaKiouoUYF1zzTWuZtZzzz23V+niggULKm2TN1RLSUnxz29OHQRDH7xCvS8np6TopMO66ZP5G/XwZ4u1IiPXDU1hiUevztmg9+en65rh3XXpkC5qHr1v/3oJ9Wfjz3g2/otn45+C6bmYYOpPMPWFZ+Pfgum7Rl/8F8/GfwXys2ms2VcmJGZgZWVluc4mJNiCqD2FhYW5Qu5btmyp1Tf41Vdf1ZQpU3Trrbfq0EMPrdU1QLCwPy8n99tPn91ylP7vjH5qk7Br6eD2/GL987PFGv7Pb/TaD6tVVFIaLN0GAAAAADShkAiw2rVr54Y4MzOz0qG2YuwWcu23X8Vi1ZWxe1hw1bVrV919991N+OiAphUVEa7zDu+kb28foT+e2EsJMbtmXKVvL9Bf35+v4x+dqg9/Wa9SW2sIAAAAAEA9+UWAlZeXt0fzrTj6xIkTtWTJknp2bZcOHTq439hOg5VJT0+Xx+NRx44da/ysP/zhD66wuu062Lx58xrPB4JdbHSErju6h6b9cYSuHt5NzSJ3/bWyMiNXN7zxo0578jtNW5oe7EMBAAAAAGgkTR5gvfnmm0pNTdX69et9XbTi6AcddJDOPvts9erVS7fffvtedd9mS5lp06ZVeh/v67brX3U2b96sl19+2S2huuGGG9SzZ88KR0FBgaujZa8PGjRor9oMBJqk5tG646QD9M3tR+ucgakKL9vs0Pl1XbYufGGWzn/+B/2ytmxJLwAAAAAAtdWkAdbcuXN1/vnnu2LoFg4ZK2puS/OsXtWll17qwqCHH35YkydPrm2f9nDqqacqMTFRb7/9tguZdvfaa6+5ly688MJqP8NmafXu3duFapGRkXsc9r6FW/ZeYxYuA/zZfomxeuDMg/T5LcN1Yt+y5bte3y3L1O/+852uf32eVqTn+HM3AAAAAAB+pEkDrGeeeUbh4eH6/vvvdcghh7hheeONN1wQ9MQTT2j8+PFudlRsbKw7t76sQLuFYVak/eKLL1Zp6a7C0rYU0MKxgw8+WEcddZTvI1avXq2bbrpJn3zyie+1tm3b6rfffqvysODKlivaOdYnIJT1aBOvZy7sr/evH6IjuiVXGIqPft2gkY9O1R3v/qpN2/JDeZgAAAAAALWwb/e5383ixYt14IEHusPryy+/dIHVueee616y0OjII4/UokWLatGdqt11110uVHrrrbc0c+ZMDRs2TAsXLtS8efPUpk0bF5aV9+CDD7pwywI1q5FlM6sA1N0hqUl648rDNXVphh78ZJEWbtjmblJS6tGEWWv03o9rdemQrrpmeHclxkbV/QMAAAAAAEGvSWdgxcTEuNpXNuPKbNu2zQVKRxxxhKKjo32Db0sMd+zYsVcPo1WrVvrqq690ySWXaOPGjXr11VfdZx199NGaMWOGDjvssAr3P+mkk9w1Z511Vq3Dq+TkZLVs2XKv2gkEIwuAh+/fWh/eOFT/PucQdWq1awOE/KJSPf3Nch310Nd69tvlyi8qCcYhAAAAAADshSadgdWvXz998cUX+uabbzRixAg999xzKioq0oknnujrUlZWlpsxNXDgwL3oZhnbNfDFF190n2M7CSYlJbkQrTKjRo1y59Rl5pUFYyHHwseiPXeRdLyvF+ZWPixRzSVmtoWU8PAwnXZIB5104H56a/Ya/fvLZcrIKatLl72jSPd/skgvfrdKNx/XU2P6d1RkRJNm7AAAAAAAP9GkAZbt5Ge1rk455RS3A6DVjrLi7VbY3fz4448aPXq0m4FVU4H1urBaVe3aVSwuXZm6hFchy0Kq/2tfafdTahqUO9dL0XE1nYUgFB0ZrguP6KLRh3XU+Okr9ezUFcopKHY93bgtX39+91c9N22Fbj+hl07o267SP4vp2wtcCDZt8UblFZYqKT5Gg7sla+yAVLVOaBaEowYAAAAAoatJA6yuXbvqww8/1JVXXunCK6t39cILL6h9+7JAxHYmXLVqlcaMGaPLL788dJ8SEKTimkXqxmN76vzBnfXk18v06verVVhStsnC8vRcXfPaPFdD608n9tYR3csKwdsSw3smL9CkuWtVVFK2/LhMjqYtzdBjU5ZoTP9UjRvVRzFREUE6cgAAAAAQWpo0wDLHH3+82/EvMzPT1ZwqP+tpyJAhbnnh8OHDQ+upACGmVVy07jq1jy4b2lWPfrFE785bq9Kd2dRPaVk697kfXA2t3x/XQw9+slgzV26pcoQs1LLi8CvSc/TyZYMIsQAAAAAgCPhNgRkrgL77kr34+HjCKyCEdEiK1cNnHaxPbz5Kxx3QtkLPv12SrtFPfV9teFWehVz3TF4YQqMHAAAAAMHLLwKsvLw9i4D/+uuvmjhxopYsWRK8ow+gUvu3TdDzFw/QpGuO0MAu9d/Zc9LcNFcrCwAAAAAQ2Jo8wHrzzTeVmpqq9evX+0by3nvv1UEHHaSzzz5bvXr10u233x7YowygXgZ0aaWJVx+h8ZcMUEp8dJ3vYcsJJ85Jq/N1AAAAAAD/0qQB1ty5c92Og7bLoBVsNwsWLNDdd9/tdiO89NJL1bNnTz388MOaPHmyf40cgH3ClhYf07uterdrUa/P+2FFZr2uAwAAAAD4jyYNsJ555hmFh4fr+++/1yGHHOJG5Y033pDH49ETTzyh8ePHa9q0aYqNjXXnAghduYXF9ep8TkH9rgMAAAAA+I8mDbAWL16sAw880B1eX375pQuszj33XPdS27ZtdeSRR2rRokX+M2oA9rn4ZvXbNLW4pFSl3i0NAQAAAAABqUkDrJiYGFf7ymZcmW3btmnevHk64ogjFB29q96NLTHcsWNHQA4wgIZxeNdW9brRr+u26eiHv9F/vlqqjdn59boHAAAAAKBpNWmA1a9fP1f76ptvvnGj8Nxzz6moqEgnnniib1SysrI0c+ZMdevWrWlHCkCTGjswVVERYfVqw5oteXr48yU68oEvddlLs/Xp/I0qKimt170AAAAAAPtekwZYN9xwg6KionTKKaeoT58+uu2221zxdivsbn788UcdeuihbgbWhRdeuO9HB4DfaJMQozH9O9apPe0TYxReLvOylYRfLdqsa16bqyPu/1L3f/yblqfn1OmeAAAAAIB9r0kDrK5du+rDDz9U69at9dtvv7l6VxMmTFD79u3dSNjsrFWrVmnMmDG6/PLL9/3oAPAr40b1rfVSQlty+NVtR+u7Px+jP4zcXx1bxlboS0ZOoZ6dukLHPvKtznpmht6ek6a8ehaKBwAAAAA0rvpVRW5Axx9/vFavXq3MzEy1atVKYWG7pksMGTLELS8cPnx4A34igEAVExWhly8bpHsmL9SkuWkqKimrn1eeLTMc0z9V40b1cefvlxirG4/tqetH9ND3KzL11uw0t4SwsNwSwtmrtrrD7jvq4PY6e2CqDu6YWOHvIwAAAABA02nyAMsrOTl5j1GIj48nvPJ3Uc2lO9dX2sqMzEz3eoo92zUzpdfO2HVe/8vkrgXqyEKp+0f3060j99fEOWmaumiD8gpLlRQfo8HdkjV2QKpaJzTb467h4WEa0iPFHVl5hXr/x3V6c3aaFm3c7js3p6BYE2atcUfvdgnuXmcc2kEt43ZtKgEAAAAA2Pf8JsAqKSlxywUXLVqk/Px8HXDAAerRo0eF3Qjhh2zGXHRc5Q2L2rlzpL3f4xjpyJukGY+XnTt3vNRnlNT9GD/sFAKBhVQ2q+rsfkmuuSkpKbVudlLzaF0ypKsuPrKLfl2X7YKsyT+t1/aCYt89LNi698OFeuCTRTq+b1s3K2tI9xQXhAEAAAAA9i2/CLDefPNN/elPf9KaNWsq9N6WFN5999269tprFRnpF03F3jjmr9KyL6XNC8ru8v710nUzpNiWe3NXoN5syfJBHZPccdcpffTxrxvcEsNZq7b47mlLDT/8ZYM7rI7WWf1TddaAjmqfVLGmFgAAAACg8TR5KnTnnXfq/vvvV0REhNuN0GZeRUdHa9myZa7A+0033aTp06frrbfearxRwL4R2Uwa/az03xFSaZG0fb308e3Smc/vm88HqhEbHaEz+3d0h+1MaMsT35m7Thk5Bb6r1m7doUenLNFjXy7RUT1bu1lZxx3QVtGRTbofBgAAAAAEvSYNsCyYevDBB9W7d2998skn6tKlS4UBt8LuZ511liZOnKhRo0bpggsuCPoHEvTa9ZOO+Ys05e6yrv76ttTrZOnA0UHfdQSO7q3jdcdJB+i243vp60Wb3aysrxdvVunOmvEej/TtknR3JMdFuzpZFmb1bJsQOJ0EAAAAgADSpNMG3nvvPZWWlmrSpEl7hFfGCrvbOTExMXrnnXcCaFhRLauF1emIXad8eIu0bQODBr8TFRGu4/u20wuXDNSMPx+r20/opc7JFTcfyMwt1PPTV2rko1M1+qnv9NbsNcotV0sLAAAAALD3mnQG1o8//qi2bduqb9++VfYkMTFRhx12mObNm7f3vYV/CI+QTn9aemaoVJgj5WdJH1wvXfCOXFF4wA+1S4xxReOvHd5dP6zM1MTZafpk/kYVFJf6WjtvTZY77p28UKce1F5nD0rVoalJrtZWddK3F7jga9rijbXaUREAAAAAQk2TBlgtW7ZUdna2CgsLq91tMCMjwxV0RxBp1VU64f+kyTeVdWr5l9KcF6SBVwRRJxGMbBfCI7unuOOevCJ98PM6t8Rwwfptvu7mFpborTlp7ujZJt4tLxx9WEe1iouuMCT5RSW6Z/ICTZq7VkUlO9cnOjmatjRDj01ZojH9UzVuVB/FREUE43ACAAAAQK006RLCAQMGKD8/X6+88kqVjf3666+1ZMkS9e/fv1YdQgA57CJp/5N2Nfjzu6TM5QHUAYS6xOZRuuiILvropmH68MahunBwZyXEVPzvAks35+i+j37T4f83Rde9PtfVzSop9bjw6uLxszRhVtpu4dUuFmpNmLXGnWfnAwAAAECoatIA68orr1SHDh107bXXaty4cdqwYVcdpKysLD3++OM6/fTTFRcXp9tvvz1Un1HwsmVVv3tcap5c1seiPOndq6SS4uDtM4LWgR0S9ffTD9TsvxynR88+WIO7VZw1amHUx79udGHUsAe/0pinZ2jmyi21Gg87757JC2t1LgAAAAAEoyYNsFJSUvTmm2+6n/fee6/at2/val7Z72154e9//3s35i+++KJ69eoVjOOP+DbSqH/vGod1c6TpjzIuCFi21O+MQzvqzauO0De3Ha3rju6uNgnNKvRnfXa+5pdbclgbk+amuVpZAAAAABCKmjTAMkOHDtXSpUt19913a8SIEYqPj3cFj4cMGaJbbrnFvXfWWWeF4rMJHQeMkg4+b1d/v31AWv9j6PQfQatLSpz+eGJvzfjzMXr+ogEa2aetIsLrt1GBzeCaOCctaMcKAAAAAKrTpEXcvSy0siWECGEnPSCtmiZlp0mlxdK7V0tXfytFxYbwoCBYREaE67g+bd2xeVu+xj77vVZl5tW5ez+syHQ7IQIAAABAqGnyGViAE5Monf60pJ2zUzIWS1/ey+Ag6LRpEaOWu+1GWFvb86kPBwAAACA0BUSAlZCQwDLCUNB1mHTE9bt6+sNT0opvQ6HnCDHxzeo3+XX+umzd9vbP+mLhJnYlBAAAABBSAiLAysnJUX5+fkg9mJB1zF1S6wN2df/966QdWSE7HAhOh3etuENhbRWXejRp7lpd+cocHfb3L3Tta3P1/o/rlL2jqLa3AAAAAICAFBABFkJIVIw0+lkpPKqs09vWSp/8KYQGAKFg7MBURUXUr5i7V15hiT6Zv1E3v/WT+v/9C134wky99sNqV2MLAAAAAIINARb8z34HS0f/eVe7fnlTWviB/7UTqKc2CTEa079jna628x8/91CdctB+iouOqHCtzcyatjRDf31/vg6//0uNfuo7Pfvtcq3KyK3TZwAAAACAv6pfIRagsQ25WVrymbR2VtknTb5ZSj1cSmjX2J8M7BPjRvXVivRczVy5pcbPsyWH951+oGKiIvS7g9u7+lczlmfos/mbNOW3TcrMLfTdw+OR5q3Jcsf9nyxSr7YJOqFvWx3ft536tm+hsLC9m/kFAAAAAE2BAAv+KSJSOuMZ6ZlhUlGutGOL9L8bpfMmSvwDHEHAwqiXLxukeyYv1KS5aSoq8ezRK1tmOKZ/qsaN6uPO97JfH9O7rTtKSj2as2qLPluwSZ8t2Kh1WTsq3Gfxpu3uePyrZerYMlbH92nnAq0BXVopIpwwCwAAAEBgIMCC/0ruLp1wn/ThLWVtXPq5NPclacCl/ttmoA4siLp/dD/dOnJ/TZyTpqmLNiivsFRJ8TEa3C1ZYwekqnVCs2rvaCHU4d2S3XHXqQdowfpt+nzBRhdoWXBV3tqtOzT+u5XuSI6L1nEHtNUJB7bVkd1TKgRkAAAAAOBv9mmA9Z///Ed33XWXv40B/Fn/S6XFn5SFV+azv0jdhkutuvlzq4E6sZDq+hE9dHa/JHddSkpKna73suWBB3ZIdMetx/dyNbBsVpYdtqSwPFt2+NacNHdYTa2je7fRCX3baUSv1kqI2bmJAgAAAAD4iX0aYBUUFCgrq+I/ooBq2XLB3z0hPXVE2TJCW0743jXSpZ9I4RULWQOoqEtKnK4e3t0dtjvh5wvLlhl+vzzTFX73yi0s0Ue/bHBHdES4juyR7MIsm6FV0wwwAAAAANgX9mmA9Yc//MEdQJ1Y4fZTH5XevrjssrSZ0nePScP4LgG11aZFjC4Y3Nkd2TuK9PWizS7M+mZxunYUlfhuU1hS6l6z486wXzWgc0sXZtmR2qp5rT4ufXuB3pq9RtMWb6zzkkgAAAAAqMw+DbCAeut7urT4bOmXt8pu8fX9Uo+R0n4H1fuWQKhKjI3S6Yd2cIftaDhtaYYLs2xHw6y8It+w2I6Gs1dtdcd9H/2mA/Zr4QrAW5jVu13CHjsa2r3umbxAk+au3a0ofY77jMemLKm0KD0AAAAA1IQAC4HjpIekVdOlbeuk0iLp3aukq76RomICpw+An7FC8iP7tHVHcUmpZq3aos8XbHKF4Ndn51do7W8btrnjsSlL1alVc1+YdWinlioqKdXF42dp5sotVfbQdlqcMGuNVqTnuB0Yy++sCAAAAADVIcBC4IhNkk5/SnrltLI2p/8mffV36YR/BE4fAD8WafWvuqe4Y9yoPvp1XfbOIvCbtGxzToWWr9mSp+emrXRHSnwzJcZGanl6bq16ZyHXPZMXuh0YAQAAAKA2wmtzEuA3uh0tHX7truZ8/2TZrCwADcp2NDyoY5JuP6G3ptw6XF/+Ybj+eGIvHZxatlNieRk5BbUOr7wmzU1ztbIAAAAAoDYIsBB4jhsnpfTa2W6P9N61Uv62wOsHEEC6t47XdUf30AfXD9H3dxyje0/rqyE9khURHlavXthywolz0up1LQAAAIDQQ4CFwBMVK41+VgrfuQI2e4306Z8Drx9AgNovMVYXHdFFr18xWHP/epz2bxtfr558vzyzXtcBAAAACD0EWAhM7Q+Vhv9pV9t/el367cPA7AsQwJKaRyuuWf3KKf6wIlO/f/NHvTV7jdK25AXwKAAAAABobPX7VwfgD4beKi35TFo3p6w1k2+SUgdJ8W38oXVAyIivZ4BVXOrRBz+td4dJbRWrId1TdET3ZFdIvnVCs5AZQwAAAADVI8BC4IqIlM54VnpmqFS8Q8rLlP53k3TuBCmsfnV5ANTd4V1badrSjLpfuJu0LTv05pY0vTm7rDaWLU0s2xUxWYd3S1ZibNRefwYAAACAwESAhcCW0kM6/u/Sx7eV9WPJJ9KPr0qHXRTY/QICyNiBqfr3l0tdYfbaigwP032nH6j567M1Y1mmVmTk7nHpkk057nhpxipZrfh+HRJ1ZI+yQGtA51aKjY6o7ccBAAAACHAEWAh8A6+QFn8iLf+yrC+f3iF1GSa16hr4fQMCQJuEGI3p31ETZtV+V8GzBqTqnEGdfL3bkL3DFXX/blmmZizP0Ibs/Ao9L/VIP6/NdsfT3yxXdES4Du2U5GZo2W6IB6cmKSqCso4AAABAsCLAQuCz5YKn/Ud66ggpP0sqzJHev1a65CMpnBkawL4wblRfrUjP1cyVW2r8OFtyOG5Unwrn2c6Gow/r6A6Px6NVmXkuyLLZWd+vyNSW3MIK5xeWlLrPsuPRKVLz6AgN6trKzc6yUKvPfi0UbtO2AAAAAAQFAiwEhxbtpVMekd65vKw/a76XZjwhDb05OPoH+LmYqAi9fNkg3TN5oSbNTat0OWFURJjG9E914ZWdX5WwsDB1TYlzx/mHd1ZpqUeLN23Xd8sy3CwtC61yCoorXJ5XWKJvFqe7wyQ1j9LgrsludtYR3VPUvXWcu29dpW8vcLskTlu8UXmFpUqKj9HgbskaOyCVIvMAAADAPkSAheDRb4y0+GNp/jtlffr6H1KP46R2BwZPHwE/ZqHU/aP76daR+2vinDRNXbShQUIfm0l1wH4t3HHFsG4qKinVr+usdlaGZizP1JzVW1VYXFphZLLyivTpgo3uMG1bNPMVhLc6Wh2SYqsdyfyiEt0zeYEmzV27WxiX4wrWPzZlSa3COAAAAAANgwALweXkh6XVM6TtG6SSQundq6SrvpYimwVXPwE/1jqhma4f0UNn90tyrUxJSWnQ1lqtq8M6tXTHDcf0dGHTvNVb9Z0tOVyeqV/WZqvEimaVs2lbgd77cZ07TJfk5m5mlpuh1S1ZyfG7/o6w+108fla1yyGtYP2EWWu0Ij3HzTyrbkYZAAAAgL1HgIXg0ryVdNqT0mujy/q1eUHZTKyR9wZXPwH4WHjkdifsURaUbc8v0qyVW3wF4Rdt3L7HaFmNrVWZa1wIZXq3S/DN0Ppk/oZa1fIytpzRlk3azDMAAAAAjYcAC8Gnx7HSwCul2c+V9e27x6X9T5Q6Hxl8fQWwh4SYKB17QFt3mMycAlcI3mZn2bJDC692ZyGXHeO/W1nnEbWaX7Zs0maeAQAAAGgcBFgITjbjasXXUuYySR7pvWuka7+TmiUEZ38BVMmWB556UHt3mHVZO1yQZQXhbdmhLS/cG7ac0Gp+2bJJAAAAAI0jvHFuCzSx6ObSGf+VwnbudJa1Wvr0jiZuFAB/YAXczxqQqn+dfYh+uONYffmH4fr76QfqpAPbKTK87jsVmh9WZPpD1wAAAICgRYCF4NWxv3TUbbv69+Or0qKPg7e/AOosLCxM3VvH68LBnfX0Bf3Vr0Nine9h5q/L1luz1yhty57LEwEAAADsPZYQIrgddbu09HNp/Y9l/Zx8k5Q6SIpr2F3RAASH+Jj6/c/i1rwi/emdX90gdGrV3O1ueGT3FB3ZveIOhwAAAADqp37/Tx0IFBFRZUsJnx0mFedLuenS5N9LZ78mhdVvqRCA4HV411aatjRjrzq4Zkue1szK04RZae4+tsPhkB4pLtQa1DVZ8c34n14AAACgrlhCiODXen/puHt29XPRh9JPbwR/vwHU2diBqYqKqFu4HREepjGHdVS31nGVfp7tbvjC9JW67KU5OuSez3Xm0zP0r88Xu7pZBcUldW4jAAAAEIr4z8AIDYOukhZ/LK38tqy/n/xJ6jJUatk5NPoPoFbaJMRoTP+OvtlTtTF2QKruH93Pnboh23Y4LNvd0H5u3JZf4RbFpR7NXb3VHY9/tUwxUeEa2KVV2Qyt7inq076FC8QAAAAAVESAhdAQHi6d/pT01JFSQbZUuF16/zrp4sly7wHATuNG9dWK9FzNXLmlxjGxJYfjRvXxnbdfYqzO7N/RHR6PRysycjVjWYa+W5ap71dkKntHUYV75heVuiWL3mWLibFROqJbclkNrR4p6pYS5wrNAwAAAKGOAAuhI7GjdMrD0rtXlvV59XTphyelI28MnTEAUKOYqAi9fNkg3TN5oSbNTVNRiWePa2yZ4Zj+qS68svMr493h0O1yeEQXlZR6tHD9Njc767tlGZq9aosLsMqzgOvTBRvdYdq1iNGRPZLd7CybpdUuMabG9lcnfXuB2y1x2uKNyissVVJ8jAZ3S3azyFonNNurewMAAACNiQALoaXfWdKij6SF75f1+8t7pe7HSm13zaAAAAulbFngrSP318Q5aZq6aMNeBz62NLBfx0R3XDO8u6t/9eOarLIZWssz9VNalgu5yrMliO/OW+cOY3W2ysKsZB3RLUWJzaNq9bDyi0p0z+QFmjR37W6BXI6b/fXYlCU1BnIAAABAUyLAQmixpTinPiqt+UHK2SiVFErvXiVd+ZUUGR1aYwGgRjYr6foRPXR2vyR3bkpKSo3X1FazyAg3+8mOWyXlFBRr1spMt9zQZmhZ8ffd2dJGO179YbX76+zA9om+GVpWSys2es/ZYBZeXTx+VrVLIm2W2YRZa7QiPcfNPqtqVhkAAADQVAiwEHqat5JO+4/0+piyvm/6Vfrmfum4caE3FgD8RnyzSB3Tu607TEZOgb5fXhZm2bLDtC07KrTV45F+XZftjme/XaHoiHAd2imprCB8j2Qd1DFJURHhbuZVbep5GTvPlk56i9IDAAAA/oIAC6Gp50hpwGXSnPFl/f/uMWn/E6VOh4fmeADwOynxzTTq4PbuMGlb8naGWZn6fnmGMnIKK7S5sKTUBVB2/OsLuUDs4NREF4LVhdX9sqWT1MQCAACAPyHAQug6/j5pxTfSlhWSp1R67yrpmu+kZvGhOyYA/FZqq+Y6Z1And9gOh4s3bXfLDa2GloVWtgSxPPu9vV9XtpzQ6n7Z0kkAAADAXxBgIXRFx0ln/Fcaf3xZgLV1lfT5X6RR/w7dMQEQEGyHw97tWrjj8qFdVVxSqp/XZu8sCJ+heauz3Iys+vphRSYBFgAAAPxKuF+1BtjXUgdKQ6188k5zX5KWfLavWwEAeyUyIlz9O7fUjcf21JtXHaGfxx2vVy8fpLYJzep136WbcjRl4SZt3pZfr+sBAACAhsYMLGD4n6Sln0sbfykbiw9ukK77QYpLZmwABCTbjXBYz9bav12CNm0vqHMfNm7L1xWvzHHXtUlopn4dEtWvY2LZzw6JatMips73BAAAAPYGARYQGS2Nfk569iippEDK3Sx9eLM09hW5feoBIEAd3rWVpi3N2KvWb95eoC8XbXaHV9sWO0OtDknq17GFDrRQK4FQCwAAAI2HAAswbXpLx/6trAaW+e1/0rxXpH5jyn5flFf2szC38vGKak7YBcDvjB2Yqn9/udQVZq+t8DBpaM8Ut4xwQ3blSwg3bSvQpm2bNeW3XaFWuxYxLsiyGVoHdUx0v2YnQwAAADQUAizA67CLdwVYZvJNZYeklJpG6c71ckXhAcCP2KyoMf07asKstFq36uyBnXT/6H7u/PTtBZq/Llu/rsvWL2uz3a9teWFl7HU7pvy2yfe2hVq+pYc7lyCmxNevLtfurG1vzV6jaYs3Kq+wVEnxMRrcLVljB6QSnAEAAAQhAizAK5w9DQAEn3Gj+mpFeq5mrtxSY+dsyeG4UX1859kMqhG927jDa/P2/LJQa+02/bouy4VbNiOrMi7UWpivLxbuCrX2S4zx1dI6sB6hVn5Rie6ZvECT5q7dbWZZjlsu+diUJRrTP9X1IyYqosY+AwAAIDAQYAEAEMQsxHn5skG6Z/JCTZqbVulywqiIsFqHPjar65jedrT1jZrtVmhBljvWlv202lmVsWWJdnxeLtRqn1i2/NC79NCWISZXMlPLwquLx8+qNoyz5ZITZq3RivQc129CLAAAgOBAgAUAQJCzEMeWBd46cn9NnJOmqYs2NOiyO9uV8Fg7DtgVam2yUGtnmOUNt2zZX2XWZ+e7o3yo1SEpVgd2aKGDOib5amv987NFtZpJZmzGmYV23uWQAAAACGwEWAAAhAhbEnj9iB46u1+S63FKSo0V/uqtbYsYte0To+P6lIVaHo/HLTXcNVPLlh9uU0ZO5aHWuqwd7vhswa7lh3VlM84stKOYPAAAQOAjwAIAAI0uLCxM7RJj3DGyXKhldbJsppbV1fplXdnPjJzCBmmPLSe0GWcW2gEAACCwEWABAIAmYaHWfomx7ji+bzvXBpupZaGWd9dD78/M3PqFWhZg9WqboF7tEtyyxPDwsCbpKwAAAPYOARYAAPAb5UOtE8qFWqc+MV0L1m+rcztXZ+bpilfmuOvioiPU08Kstgnav533Z7xaxzdznwsAAAD/RYAFAAD8moVLreKi97qNuYUl+iktyx3ltWwe5WZolQ+2LOhKjI3a688EAABAwyDAAgAAfu/wrq00bWlGndvZLSVOBcWlriB8VbbmFemHFVvcUd5+iTHav22CerdLcD8t5OrRJt7t6tiQbHfGt2av0bTFGxt0d0gAAIBgQoAFAAD83tiBqfr3l0tdYfbaiooI01tXH+F2IdyeX6Slm3O0ZON2Ld60XUs2bdfijTlV7oJoNmTnu+PbJem+j7QSWp2T47R/23jfjC0LuOy1qIjw2jbNyS8q0T2TF2jS3LW79SvHhXWPTVmiMf1TNW5UnwYPzQAAAAINARYAAPB7bRJiNKZ/R02YlVbrtlr4Y+GVSYiJ0mGdWrqjvMycgrJAywVbOS7Ysl9vLyiu9HNKPdLKjFx3fLZgk++c6IhwdWsd52ZpudlaNRSOt/Dq4vGzNHNlxVlf5VlYN2HWGq1Iz9HLlw0ixAIAACGNAAsAAASEcaP6akV6brWhj5ctObSZSzVJjm+mI+3onuI71XZCtJlXu4Itm6213c3gKiwurfSWhSWlWrRxuzvKq6pw/L8+X1KrfhgLue6ZvFD3j+5XU3cAAACCFgEW0BBKihriLgCAaljtKZuJZGHOpLlplS4ntGWDe7vszorGt0+KdceIXm18LSop9Wh1Zq5v+aFbhrhpu5uNZe9VpqrC8XVl/b115P6+GWUAAAChhgAL8IpqLt25vtLxyMjMdK+nJCeXvT/reWnK33ad+/X90skPVnotAKDhWIhlM5EszJk4J01TF23YZ4XPI8LD1K11vDtOPHBXnwqKS7R8885gy7cccbvWbq26cHxd2XJC6+/1I3rU9VIAAICgQIAFeIWFSdFxlY9H1M5/hHjfH3KTtHmB9MtbZefPekbqcJh08NmVXw8AaFBW28rCnLP7Jbn7pqTsWgK4rzWLjFCf9i3cUV5OQbGWlisYv3jTthoLx1fn1e9XKzE2yn2OFY5vHs3/jQMAAKGD/+cD1IeFXac+Jm1eKG38tewOk2+S2vSW9ju4PncEAASZ+GaROrRTS3eUN+qJ6fp1XXade7txW77++v58d539z1DX5DgdsF8LHbBfggu17NftWsS4JZAAAADBhgALqK/o5tLZr0v/HS7t2CoV50tvXiBd9Y0Ut3OpIQAAu0lqHrXXY+LxSCsyct3x0a8bfPdr2TzKBVl9XLBVNiuse+t4RUeG7/VnAgAANCUCLGBvtOwsjXlRem205CmVstdIky6VLnhXiuCPFwBgT7ZD4rSlGXUemkNSExUeFuZ2OswrLKn0+q15RZqxPNMdXlbYvmebBF+g5WZs7ddCSc2j69yG2kjfXqC3Zq/RtMUb91l9MgAAEPz4Fzawt7qPkI67W/piZ1H3ld9KX94jHf/3vb0zACAIjR2Yqn9/ubTSXRSrYiHUcxcNdLW/Sm03xC15+m3DNi1cv63s54Zt2pCdX+nlVgDe3rfjnXm7TmmfGONbeuidsdWpVXOFh9dvCWJ+UYnumbxAk+au3a1vOS6we2zKkr3eIRIAAIQuAiygIRx5k7T+R2nBe2V3m/G41P4Q6cAzG+LuAIAg0iYhRmP6d9SEWWm17tWY/qkuvDIWMHVNiXPHyf32891ja26hL8yysOq3Ddu1bPP2KoOy9dn57pjy22bfPeKiI9TbW1drv0Q3W6t3uxaKjY6otq0WXl08fpZmrtxS5XkWpE2YtUYr0nP08mWD3I6SAAAAtRWyAdaWLVu0bNkyxcfHq1evXoqIqN//icrJydGSJUvc7kedOnWq7bgj2FjB3NOelNKXlO1OaD64QUrpJbUrt9c6AACSxo3qqxXpudUGPl625HDcqD41jlvLuGgd2SPFHV6FxaVatjlnZ6C1c8bWxm3Kyiuq9H65hSWau3qrO7xsQlaXlLgKdbVsxlabhGa+gvE286q68Ko8O++eyQt1/+h+NfYJAADAK+QCrIKCAl111VV6/fXXVVJSVj+iXbt2euaZZ3TaaafV+psxZ84c/fnPf9aXX37pu8ZCrPvuu8/dnx2AQlB0nHTOa9J/j5bys6WiPOmt86Urv5aatwrBAQEAVMVmH9ksJAtyJs1Nq3SWlC0btJlXFl7Vd7aSFW+3Qu52eHk8Hrfc0JYeepcf2mytlRm5lTa31ArGp+e648NfdhWMT46LdnW1OifHauLstXV62NbnW0fu75tVBgAAUJOQCrByc3N16qmn6ptvvlG/fv108skna926dZo8ebLOPPNMPf/887rkkktqGjPNmjVLw4cPV2Fhoc444wz1799f6enpeu2113TNNdcoMzNTd955Z433QRBq1U06c7z0+hhJHmnrKundK6XzJkrh9ZvlBwAIThZK2SwkC3ImzknT1EUb9knRc/uPbO2TYt1x7AFtfYObW1DsCsSXLT8sm621eON27SiqvGB8Zm6hpi/L0PRldX8+tpzQ+nz9iB51vxgAAISkkAqwLKCy8OqUU07R+++/r8jIsu7PnTtXI0aM0I033qjRo0erRYtd/5WyMhZS2Uyujz/+WCeeeKLvlD/+8Y8uGLv77rvdOa1aMesmJPU8Tjrmr9JXO4u4L5siff0P6didRd4BACjHaltZkHN2vyT3qs3obgpxzSLVv3NLd3iVlHq0KjN3j4Lxm7YV7HUTpy5J13VHd2fWOgAAqJWQCbBsuvx//vMfF1q9+OKLvvDK2Ayq2267TePGjXPv/f73v69y8Hbs2OHqZl1wwQUVwivTvn17N8PrlVdecaHYyJEja/UQEISG/UHa8JP02+Syzk17RNrvEKnP74KwswCAYBURHqburePdcepB7X3dzMwpcMsObabWU98s09YqampVx2phHXLvF9q/bbx6tElwP3vu/GmhHuUYAABAeSETYFmgZEXbbcZU69at9/gWnHvuuS7AevPNN6sNsGJjYzV16tQqv0UWcJmYmJgqzymvb9++lZ63fPlydenSRRkZGbW6jz/Kzs72x2bVS336EjbsPiVu/E2RW8vWVpS+d42yI1urpFXPerWhodSnL/4smPoTTH0xwdSfYOoLz8Z/Bdr3rHdLqXfLFpqyIFYzV1deFL4m2TuKNHvVVneUl9AsQl2TY9U9Jdb97JbcXN2SY9U6PqpJgq1AezY1Cab+BFNf+PvZf/E98188G/9jtcbru0leTUImwFqzZo0bi0GDBlU6Jj179lRSUpLvvPqYPXu2q6fVsWPHKj8HocMTHa9tJz+jpLdPV3hhjsKLctXio2uUNfZ9eZolhM5AAACC2mGpLTRz9bYG7eP2ghL9sj7HHeXFN4twQZYd5QOuNvHRjRJsZeYW6f1fN2vWyi3KKypVi9ho9U9todP6tVFyXFSD9hkAAFQvZAKstWvLdsdp23ZXsdLd2XtLly5VcXFxhSWG1bElhzaza/Hixfrggw/Upk0bvfvuu2rWrFmtvnsLFiyo9DzvzKymqoPRkIKhD1517ovVMTnzeWnCOe4WEdmrlPztn6VzJkjh4Q05zHVW5774uWDqTzD1xQRTf4KpLzwb/xVo37NLh8fr+e/XVbqTYlVsh8WPbxqmLbmFWro5R0s3bXc/l2zKUUZO1fW1cqoIthKaRaqHW4IYr/3bJqjHzp/7JcbUK9jKLyrRPZMXaNLctbv1K9+Fdc99v26vd4j0B4H2XatOMPWFv5/9F98z/8Wz8R+NNfvKhEyAtWnTJtfhli13FSbdnRVdLy0tdcv22rVrV6tvwPjx4zV9+nR3ri0bvP3229W7d+9aXYsQ0esk6eg7pG/uL+vwkk+lqQ9JR/85RAYAABDM2iTEaEz/jpowK63W3RzTP1U925bNRj68W3KF67bmFmpZuoVZ27V0U46Wbi77uXl71cHW9oJi/bgmyx3lxVuw1aZcsLUz5OqQFFtlsGXh1cXjZ7kaXVWxXRQnzFqjFek5evmyQW5HSQAA0LhCJsDyJrLVrZHNyspy/2emLrsH2gysrVu3atWqVa5+1i233KJnn31W3377rZuNBThH/VFa/5O05JOy31uY1e4gqffJDBAAIOCNG9VXK9Jzqw19vA7v2krjRvWpss8t46I1MK6VBnapuJtzdl5RWZjlZmpt17KdP6vbETGnoFg/pWW5o7y46IiyYKttQoVZWxZs2cyr6sKr8uy8eyYv1P2j+1XZHwAA0DBCJsDq0KGDGzHvTKzK2HsWOkVHR9d6dHv06OHOHThwoM466yzdcccdeuCBB3Tffffp8ccfr/V9EORsueDoZ6XnjpEyy4q6672rpSu/klKatqg7AAB7y2Yg2UwkC3MmzU2rdDmhLRu0mVcWXtVnxlJi8ygN6NLKHeVZIfhlO2dplQ+3NmTnV9mt3MIS/bw22x3lxUaFK7+otE7DYf29deT+budEAADQeEImwEpNTXWj+OOPP1Y6mlbkfcuWLerfv/9ejfZ1113nAqzqdipEiIpJlM5+XXr+WKkwRyrYJr15vnTllxJF3QEAAc5CKZuJZGHOxDlpmrpog/IKS5UUH6PB3ZI1dkBqo4Q8ibFR6t+5lTvK25ZvwdbO+lpuKWLZr9dXE2ztqGN4ZWw5ofX3+hFl/1ETAAA0jpAJsGyGlM3C+uSTT9xSQdtxsLwJEya4344ePbrakZ4yZYoeeeQRnXzyybrxxhv3OLewsNC9FhcX1zhPDIGtTW/p9KeliReW9SNjsfTeNdLYV5u8qDsAAA3BZiJZmHN2v7L/r9VUhXVbxETpsE4t3VHedm+wVa54vAVc67J21Lv7j32xRJ8v2KiOrZqrY8tYpbYs+9lx58/6zDhrDOnbC/TW7DWatnjjPgkXAQBoSCETYEVGRuraa6/VX//6V11//fV67bXXfMU7Fy1apH/+859u58Arr7zSN75FRUWaNGmSunfvrkGDBrnXO3furE8//VTz5s3T7373O/d7LysAf88997jfDh8+vCGfE4JJn99Jw/4gTXukrFeLPpSm/0s66rZg6iUAAH4pISZKh3Zq6Y7yrF7WmU/N0OJN2+vc7qJST6VLEr0s1EstF2il7gy6LOBqnxSjZpGNWwS+6l0VczRtaYYem7Jkr5Z3AgCwL4RMgGVsed/bb7+tN954Q2lpaTrllFO0fv16V3w9MzNTDz/8sFq3bu0b91deeUVXXHGFC7bsPCvu3rNnT912223u3IMPPlgXXHCBevXq5a5/5513NH/+fPXt21d/+ctf9sXzQ6Aa8Rdpw8/SsillPfjqPmm/g6WeIwO1RwAABDTbsbBNi2b1CrBqYjOf7Ji32y6JJixMapsQo9RWu2ZseWdwWdDVLjFGURHhNX1EldhVEQAQLEIqwGrZsqWrTXX22We7WVTTpk1zzzE+Pl7jx4/XpZdeWuG5Wt2siIgIF2rZOV4PPvigOnXqpPvvv19PPvmk73Wb5XXNNdfo3nvvZQkhqhceIZ35vPTfo6WtqyR5pHcul676RmrVjdEDAKAJ2A6JNiOprs4dlOp2TVy7dYfWbs1T2pYdWpuVp/VZ+Sop9VR7O49H2rgt3x2zV23d49zwMGm/RAu3ygVc3qWKFnC1iFGEnVQFdlUEAASLkAqwTIsWLVwdrJUrV2rJkiUuaDrssMPUvHnzPZ7p8ccf74q728yr8jsThoeHu/pXtiRx1apV7l4Wcu2///6V3geoVGxL6Zw3pOePk4rypPzssqLul38hNdsVmAIAgH1j7MBU/fvLpZXuolgV213x1pG9Ki1QX1xS6oIpF2htzXMBV9rOn2u35Ln3asi33PtWn8uOmSu37NGMyPAw7ZcUU6Hulnc2V/OoCE2au7ZOg8euigAAfxVyAZZX165d3VGT9u3bV3mKzbjq0aOHO4B6adtXOu1JadLO2X+bF0r/u0Ea82LZmgIAALDPtEmI0Zj+HTVhVlqtP3NM/6p3V4yMCN9ZyN3+Q2nyHvcsLC7Vxuz8naHWzplb5YKuTdsKamxHcanHBWR2NAR2VQQA+KuQDbAAv3HgaGn9j9KMx8uatOA9qf2h0pDf+00TAQAIFeNG9dWK9NxKZzvtzpYcjhvVp95DEx0Zrk7Jzd1RGatftT7LZm+VHd7ZW2lbymZzZeTUHHDVx5e/bdLlQ7v6ze6JAAAYAizAHxw7Ttr4i7Tim7LWTLlbaneQ1H2EP7QOAICQERMVoZcvG6R7Ji90y+lsRtLubNmgzbyy8MrObyx2726t491RmR2FJVqXlac0C7h2hlrlg64tuYX1apoVmz/gb5+qQ1KsuqbEqVtKnPvZ1dqSEqf2SbHV1t0CAKAxEGAB/iAismzZ4LPDpew1kqe0bFmhFXVv2cUfWggAQMiw4Oj+0f1068j9NXFOmqYu2qC8wlIlxcdocLdkjR1Q9bLBfSk2OkI92iS4ozLnPveDvl+eWa8mWXF578yv3QvbR0eEq3Ny852hljfgileXlOZqHd9MYfugDILt6vjW7DWatnijXz4bAEDDI8AC/EXzVtI5r0kvHC8V50s7tkpvXSBd9rkUXfnSAgAA0HhaJzTT9SN66Ox+Se5DUlJSGu/DGsGQ7sn1CrBsU8PqissXlpRq6eYcd+wuvllkWbC18+jWetevE2Ki9rqXtqzSdla04vQVZ8fluKDtsSlL9snsOADAvkeABfiT/Q6WRj0uvXdVWas2/ipN/r00+r8UdQcAAHVS310Vp/1xhPKLSrUyI1crMnK1MiPH/Xpleq7WZ+dX24acgmL9ui7bHbtLiW9WbjliWbBlSxKtBlizyJqXYlp4dfH4WdXWJ7NQa8KsNVqRnuOWgjbmEk8AwL5FgAX4m4PPljb8JP3wVFnLfp0odThMGnytv7UUAAD4sfruqtguMdb1qktKnHavxml1t1ZlWqhVdljBe2/AtTWvqNrRsKLzdsxataXCeTbjq0NLq7dVVmOr/Ayu8vW2bObVzJUVr62KnWd1zGwpKAAgOBBgAf5o5L3Shl+k1dPLWvfZX6S2B0pdh/ljawEAgJ9q6F0Vre7WAfu1cMfutuYWaqWFWy7U2hlw7ZzBZTO6qmLLFdO27HDH1CXpFU6znRq7JDdX+8QYTV2aUadRtiL8VsfMloICAAIfARbgjyKipLNekv47XNq2TvKUSG9fIl39rZTY0R9bDAAA/NC+3FWxZVy0Ow7r1LLCSJSWerRpe74LtsoCrV3Hmi15Kqmm4FZhcamWbMpxR13ZckIrwm91zAAAgY8AC/BX8a2ls1+Vxp8klRRIeRllRd0v/VSKivHXVgMAAD/T1LsqhoeHab/EWHcc2aNiIfyiklK326EtQyxbjrjr2FBDva3aeG7qCnf/1Fax6tSquVJbNnc/k5pH7ZPdEgEADYcAC/BnHfpLpz4qfXBdWSvX/yh9dKt02pMUdQcAAHXij7sqRkWE+2peHdO7YnfyCou1KiPPhVr3fbSwXoFW1o4iV9R9d7ZbYqoLtHYGW63Kgi0Lujq2bL7Pi7+nby/QW7PXaNrijcorLFVSfIwGd0vW2AGpLIEEgJ0IsAB/d+j50vp50uzny1r60+tS+0OlQVf6e8sBAADqrXl0pPq0b+GON2evqVeAVRXbLfG3DdvcUZk2Cc1coGVHR2+4ZWFXcnO1TYhxs8oagu2saMXpJ81d65Y87pKjaUsz9NiUJRrTP1XjRvXZ56EaAPgbAiwgEJxwv7RxvpT2Q1lrP/1zWVH3zkcEQusBAAD2yuFdW7lAp66O6d1aXZLjlbY1T2lbyo7cwpIab7N5e4E75qzeuse50RHh6tgydmewFetbluhmdLVqrsTYqBrvbyy8unj8rGp3VrRQy2aQrUjP0cuXDSLEAhDSCLCAQBAZLY19payo+/YNUmmxNPGisqLuLdoHQg8AAADqbezAVP37y6W7zVKqXlREmB488+AKS/A8Ho+25BYqbesOV0DeG2qVBVw7tC5rR7VF5U1hSakrRm9HZVrERLqZWt56W+VncHVoGatmkRHuMpt5NXPlllqNiZ13z+SFun90v1qdDwDBiAALCBQJbctCrBdPlkqLpNzNZSHWJR9JkWwPDQAAglebhBiN6d9RE2al1bqTtvTO6n6VFxYWpuT4Zu44JDVpj3sVl5S6pYou2NqatzPkKgu71m7NU0ZOYY2fvy2/WPPXbXPH7sLCpHYtYtS2RYx+XptV473KmzQ3TbeO3J+aWABCFgEWEEhSB0kn/1P68OayVq+dLX3yR2nUvwOpFwAAAHU2blRft1NhbWYt2ZJDqxtVV5ER4b6lgJXJLSh2uxp6Z295g62y3+/QjqLqlyd6PHIBWX12WLTlhFbo/YZjeta1WwAQFAiwgEAz4NKy3QjnvVzW8rkvlRV1739JoPUEAACg1mKiIlwdKFtKZ7ORKhY9L2PLBhuz6Hlcs0j1apfgjt3Z8kSboVW+3pY32LKfG7J3qLR8nfZ6+NcXS/S/n9e7nRKtqLz9tHpcVnvLflr9LZtl1pTYURFAYyHAAgKRzcLatEBaN6es9R/fLrXpK6UODMTeAAAA1IqFWFYHypbSTZyTpqmLNiivsFRJ8TEa3C1ZYwfsuWxwX7HgyJYs2nFYp5Z7fGxRSanWZ+1wM7XuePcXV4erriwAW7Ipxx2VSWgW6epsuYCrVbmAy4KuVrFqEVO7AvP1wY6KABobARYQiKzm1dmvSs8OL6uFVVIoTbxQuupbuVpZAAAAQcxCoutH9NDZ/crqWKWkpPh9b6MiwtU5Oc4dXVLi6hVg1WR7QbEWbdzujsrYDC23g6LN2qowe6tsBpfNMKsPdlQEsC/U728oAE3Pdh8c+7L08qiyXQltd8K3L5Yu+p/croUAAADwS1aja9rSjDq37aLBnXVkj2Q3i8uKyls9Lu8OijXV3zLZO4rcsWD9ngXmTau46Arhlgu7Wu1armgz4CrDjooA9gUCLCCQdT5SOvEB6ePbynqx5nvp87+UFXoHAACAXxo7MFX//nJppXW8qmL1vW48tmeluxBa/a0tuYUu0PKGWhZwlQ+6CopLaxwLu4cdv6zNrvTclPhmFWpuWcBlyxbfnrO2xnuXx46KAOqDAAsIdAOvKCvq/tPrZT2Z9V9pv0OkQ88P9J4BAAAEpTYJMRrTv6MmzEqrdf+sOL0tnayM1d9Kjm/mjoNTy5ZVlmcBV3pOQVm4taVs5lbZUfbrdVt3qLCk5oArI6fAHT+lZdW63ZWxAvxWw8yWgQJAbRFgAYHOdpo55V9lRd03/FTWmw9vkdocIHU4LNB7BwAAEJTGjeqrFem5mrlyS439syWH40b1qfG8qljAZaGZHZUVmC8t9Wjzdgu48tySxLVbypYmemdzrc/KV8nebqG4m/d/XOf6ZfXAkuOim3z3RAD+jwALCAZRMdLZr0n/HS7lZUolBdJbF0pXfyvF+X9RUwAAgFBj9aRevmyQ7pm80C2ps1lJu7NlgzbzysKrqupPNYTw8DC1S4xxx4Aurfa4ZXFJqTZtL/DN3to1iytP89ZsrdNSSK+lm3M05pnv3W9tGWLnlObqkhynrilx7qcFW/brls2jCLcAOARYQLBISpXOekl65XTJUyJtWyu9fYl04ftSBH/UAQAA/I2FUveP7qdbR+7vltRNXbRBeYWlSoqP0eBuyRo7oOplg/tSZES4OiTFumN3F74ws14F6cuz3RPnr9vmjt21iIl0QZZ398au5YKupOaNu3FR+vYCvTV7jaYt3uiXzwUINfyrFggmXY+Sjv+79NmdZb1aNU364m/Sif8XTL0EAAAIKlbbyupBnd2vrH5VSkrgzKCv746KNttrR2GJ2xWxOtvyi/Xz2mx37C6peZRv1lbn5OYVZm8lxkbV+zuSX1TidlacNHftbrPLclxY99iUJftkZhyAigiwgGAz+Dpp3Txp/qSynv3wpNSmj3TgGWW/L8or+1mYW3nPo5rL1dUCAAAAalDfHRUn3zDUBXdbcwu1MjNXqzJytSozb+fPXK3MyNX2/OJqPz0rr0g/5WVVWlS+VVy0uiQ3d0sRfUsS3dLE5kqIqTrcsvDq4vGzqq1NZss9J8xaoxXpOW4ZaGMu7wSwCwEWEGwsfDrxwV0Blvnf9WWH/Re9mvp753opOq6mswAAAIC93lGxZVy0O3YvLm87J275//buAzyqKv3j+C89hFBDB+koNiwIqFgQCyqICqiIZWUVsaywlrViW/0ruvaKoLjYQF2xAaJiQ1FpiiAKUkR676Qn83/eM0xImZAEUu5Nvp/nuQ9k2j3n3pk7d977nvfsStcyF8xK1l+7g1r297KNydqZtvfglj3Xlp+WF5wxsV6iBbeCdbZyB7lsqOKDE38rVmF9YwX4rYaZDQMFUPYIYAGVUWzB+gQAAABAWSiLGRVt5sSkxDi3dGyRt7C8Bbc27gwFt3a54JYFtSxrywJcyelZe+2mPdeWWX9t2e/NYQX4rYaZZZN5HTW94HcEsAAAAAAA+6y8Z1S04JYFjGzplG/WRAtuWaDGgll/bUrOGZ4Y+jslY+/BrZKy4YR3f/CrLup8gOonxqlBjTg3fNEK33sFNb1QWRDAAgAAAADsF6/MqGjBrQY1493SpXVSnj5ZcGvd9lBwa9ee2lsbk13mVlpm9j5tg8nz17olxCp6JFWPVb3EYJAtZ8n1twW66ifGq2a1aNfmskJNL1QmBLAAAAAAAKXCyzMqWqDIZj+05bg2eYNb2dkBnfPcd5q/evt+b4dAQDnDFBes3bHX14uNinTbrJ4LaIUPeLlgV424fSoWb7MpWq2u4qCmF7yOABYAAAAAoEqLjIxwQ//2Rc34aFery4YuFlVcPr/0rGyt2prilqLUiI8OZnPtJbPL7k+qHqeoyAit35Gq/81eWdTL5uGnml6oeghgAQAAAACqvC6t6urbRRtLvB0Gn9xG15/S1j0vOT1TG3eka8POVBfQyll2Bv+/fvdtG3emufpZJbEjNdMtSzfs2uvTIiOkutXjZAMTS7oOe/w7s1bk9AfwEgJYAAAAAIAq78JOB+jpLxaVKOgTExWhC485IGfbJcRGq3mSLQl73Z42ZHFbSoZCga38ga7cf2/elb7X18ov2w1hTCvRc3J7/+eVat+oRnC4Zc14l5lWlnW69gUzKlZNBLAAAAAAAFVegxrx6texmcbOWFHsbdGv4wFu2F5J2ZDFOtVj3XJgwxp7fXpGVrY27UwPBrUKyewKBbx2pe//LIuL1+/SlWNm5bTJ6nQ1rBXnglkNa8arca3gvxbgCv3ftl1sdNnPvMiMilUbASwAeWVlsEUAAABQJd17zqFuiF5xCp/bkMN7zzmkzLdTTFRkTvF5qdZe17crLdNlX1lA6+4PftXvRRSRLw6r07Vic4pbChOceTFOjVygq9rufy3IVc0FvkLF8xPj9j0EwYyK2Pd3D4DKaUxvqd9oqV5wHD8AAABQVcTHRGnM3zvr/o9/cwXNw9WQsmGDlnllwSt7vJdUj4t2S4uk6urZofE+BbAOqFPNBc3WbEtVSkbxMrqCMy+mueXXVYXP5GgBrNDQxJxsLsvk2h3kstuSqse6DLX8mFERBLAA5LX2F+mlE6UeD0kdr5C7nAIAAABUERaUerjP4brp9ANdQfOpC9YoOT1btRPjdWzrJFfzal+GDZa3fa3pNf66rq5/gUBA21MztW57qgtmrdsW/Hft9tQ9t21PLVGNLpulcfH6nW4pjAUIbUhiKGvLMrhqxEXrnVnMqFjVEcACUFBGsjThn9Kiz6Tez0rV67GVAAAAUKVYEMdmF7zo8Nqu3/Xq+euceH9relnh9lrVYtyytzpdNrRv/fY0F9hasy3FBbfWbrO/U7TWAl/b09xtmVZdvhgs623V1hS37A9mVKx8CGAByCu+jpS6JXjbwknSC7Ok816Q2p3OlgIAAAB8pDxqelnGms26uLeZF23WxY270rRuW1pOkKtANte21FIpQp/bM18s0jd/bFDT2tXUpHa8mtSu5v4f/LuaG27pBcyqWDze2FsASldMgnTn6rCvuXHTJnd7vaSk8OtM3S59eL205Ivg/bvWS2/2kzoNkk7/txS79ymBAQAAAHiDV2p6WU0rywiz5fBmhRei35Ga4bK2gtlcwWGL9v+Pf1nthjOWVFpmtmb8ubnQp1l2WTCoFZ8T1LK/Q4Euy8KLClOPq7Qwq2LJEMACKiOrWxVbPXzPYnan4hZ2v91+yf+kmaOkz+6WstKCr2N//zlV6jtKanxEZdxqAAAAQKXjp5peNeJj3NKuYY08+2H55mR9u2hjqe+bbSkZbvl9TfjC89GREa4WV+6srWCAa0/Aa1+zuJhVseQIYAEoKDJS6jJYanWS9N4gad284GM2LpRGnSp1v0s6fogU6a1ZVwAAAACE5+eaXl1a1d2nAFa/js10TIs6OTW1Vm9N0eqtwVpd4WaYzM/qdq3ckuKWwtROiFGTWqGsrd3DFOvkyuJKjGNWxVJCAAtA4RocLA36QvryAen75yQFpOwMacp90qIp0vkjpNoHsAUBAAAAlJl9nVHxtjPbh50x0tXk2pmmlS6gFVpSXaAr9PeW5Ixi9WdrcoZbfiski8tmVbQsLgtyuUyuOtVUI55ZFfcFASwAexcdJ53xoNT2dOmDa6Xtq4KP/+s76cWuUs/HpQ4XsBUBAAAAlIn9nVExP1eTq2a8W45uXidsm3elZbpMrVVbU3OCWm52xC0pWr0tRWu2Fm9mRcv0WrE5xS37g1kVRQALQDG1Plm6dpo04SZp/vjgk9K2SeOvkhZ9Kp39mFQtOMUwAAAAAJSm8phRMTerbdW2QQ23hJO1O4srd9aWBbdyAl7bUlxmVmn6cekmXX9K29J8SV8hAwtA8VWrI/UbLR14pjTpFiltd7HDee9Ky38MDilseULxXw8AAAAAisErMyqG2OyEDWvGu6U4WVwuc2v3EMXPflurnWlZxeh1XjvTSj4TY2VCAAtlIi0rTWOXjHWvPbjOYMVGxZbJelABbIbDIy6Smh8rvX+NtPz7YCO2rZD+20vqOlQ65S4pmn0OAAAAoPT4aUZFU1gW12WvTN+novSJcVU7hFO1e48yM37ReI1cMNK9fv1a9dW/ff8yWxcqSJ0W0hUTpGlPSV89JGXb1YBA8O8lX0p9X5bqH1RBjQMAAABQWfl5RkWzr7MqHts6qbLu0mKJLNajgBKw7KuX572c84xR80YpPSu9BK8A34iMkk68Wbrycykp11jstXOll06SZoySAgHfdAcAAAAAyprNqmizE5aEPf7CY6r2DPAEsFDqLPtqffL6nNe1/9ttqMSaHi0Nniodc+WeTmamButkvXmBtGNdJe48AAAAABRfaFbFkujX8QCXeVaVEcBCqcqffRVCFlYVEFtd6vWEdPHbUkK9PR1e/Ln04nHSgklVYCMAAAAAQNFsVkUbSlgc9rh7zzmkOA+t1AhgoVTlz74KIQurCjnoTOm6H6R2PfZ0OnmTNO5i6eOhUvquKrQxAAAAAKCg0KyKF3duXuhwQhs2aPeP+Xtn9/iqjiLuKDWFZV+FPD/neZ3R4gzVrVa8KDN8LLGBNOBtadZo6dO7pMyUYGdm/1f681upzyipWUcfdxAAAAAA9o/fZlWsaASwUGoKy74K2Zq2Vd3e6abD6x2uTo06qXPjzjqqwVGqFl2t1NoAD4mIkDpdKbU6SXrvKmnNnGDjNi+RXjld6naHdMKNUhSHIQAAAABVl99nVSwv/HJEqbBZBnPPPFiYgAKau3GuW1759RVFR0arQ70OLpjVuVFndajfQXFRVbswXaVTr11wlsJvhkvfPiEpIAWypK8elKuPdf5LUt1Wla7bAAAAAIDSQwALpaKo7KvCZGZn6qf1P7llxC8jXPDqyPpH5mRoHZZ0mGKiYkqljahA0bHSqfdIbU+Txg+Wti0PNmbFdGnEidLZj0pHXCyXtQUAAAAAQD4EsLDfLPvKZhksrhoxNXRkgyNd0GpXRt6C3lZHa/ra6W7RHLnhhUc3ONoFtLo07qL2ddu7rC34VIvjpWu/kybdKs0dF+xE+g7pg2ulPyZLvZ6SEqiRBgAAAADIi0gA9ltJs692ZOzQyc1O1jPdn9Hvm37XjLUz3PLz+p+VEir2vZv9PW31NLeYxJhEdWzY0Q03tGGHB9Y5UJERTKbpK/G1pD4vSQeeIU24UUrdFmz+bx9KK2ZI570otTnFV10CAAAAAJQtAljYLyXNvgqxjK3z252vw+sf7pYrD79SGVkZ+nXTr5q+Zrpmrp2pOevnKD07PU/7dmbs1Dcrv3GLqRVXS50adgoOOWzUWW1qt1EEw9D84bC+0gFdpPevkZZ9G2zzjjXS6+dJx/1D6n63FBPvj74AAAAAAMoUASzsl5JmX4WsS16n9xe9r4vaX5Rzm9W6slkJbbnmiGvccMJf1v/isrMsoDV3w1xlBjLztHdb2jZNWT7FLSYpPskFs0JDDpvXaL7fAS1rx9glY93rD64zWLFRsfu1zZBLrWbS5R9JPzwnffFvKTsjeKf9veQrqe8oqeGhbDIAAAAAqOIIYGG/WBZV7za9w77Gpk2b3O1JSUlh74+KjNrruq2gu5udsHFn97jkjGSXlRUacjh/03xlB7LzvMam1E2avGyyW0yDhAbB4Ya7hxw2TWxa4v5akG7kgpHuefVr1Vf/9v1L/BrYi8hIqesQqXU3afwgacOC4IPXz5dGniKddp/UebCUlRr+RTKSg7en562nliMmwVvF4QMB5bQ5P7/1BQAAAADKCQEs7BcLMqmQOFRydDCwkGABhFJgr3N80+PdYnam73SF4ENDDhdsXqCAAnnWtD55vSYsneAWYwEsC2aFhhw2rN5wry2z7KuX572c8xgb+tinXR+ysMpC4w7S1V9LU+6Tpo8IriErTfr0DmnhpD3DDPOpV1Rb7lwtxVYv6lHlx4JUDzUJuz7f9QUAAAAAygkBLPhWYmyiTmp2kluMDSectXZWTobW4q2LC/Rt1c5Ven/x+24xLWu2zAlmWVArqVrebLH8QyQtIGa3kYVVRmKqSWc9IrU7XfrgOmnnuuCKQjWyAAAAAABVEgEsVBpW0P3UFqe6xWxK2aSZ62Zq5pqZLqi1bPuyAn2122x594933X1ta7cN1s9q1MUVl8+dfRVCFlY5aHuadO0P0sdDpAXB7DkAAAAAQNVFAAuVlmVTndnyTLeYdbvWuYDWjDUzXEDLsrHys6wtW8YuCBZtD4csrHJSPUm66A3p59elSbdJmbtrXQEAAAAAqhwCWKgyrN5Vr9a93GIsgGXBLJvh0AJaNjNicZGFVU4iIqSjL5eaHC2N6FpOKwUAAAAAeA0BLFRZVtDdZlG0JRAIaPmO5S6QZUMOv1n5jZL3kvFDFlY5q9tq31e46me52lpekZHilZYAAAAAgG8QwAIkRUREqEXNFm45t825Omv8WXsNYBmrj8WMhD4wpqcPGgkAAAAA2JtINg+QV/6ZBwtjQw5Dxd8BAAAAAEDZIQMLyCU9K93Vtyqux2c9rjNanKH6CfWL+xSUt2pJlmJX3mstXCAgpWzyTnsAAAAAwAcIYAG5FDf7KiQjO0MXfnyh3uz5ppokNmFbetGN86TY6t5pWfou6aF9fK9s/UtqcIh3+gIAAAAA5YQhhMBuJc2+CtmYulEDJg7Q75t+Z1uibL3UTZr6HykzrWzXAwAAAAAeQwAL2K2k2Ve5bUrdpCsmX6Fpq6axPVF2stKkLx+UXjxeWvJl2a0HAAAAADyGIYTAbue3O1+92/QOuz02bQrWLEpKSspz/0dLPtLD0x9WtrLdrIXXf3G97j3uXvdaQJnZtFh6/XzpkPOkHg9JtZqW2aoAAAAAwAvIwAJ2i4uKU0JMQtilWnQ1t+S/v3/7/nru1OfcfSYrkKV7vr9HL8x5QQEr1g2UpmOulCJyHbZ/+0B6rpM07RkpK6M01wQAAAAAnkIGFrCfTmx2ol4981VdP+V6N5TQvPjLi1qza43uOe4exUTG7OcaoJgE6c7VYTfExt3ZcfXyZcflsOd6yf72pePfpIk3SytnBnuVsUv6/G5pzltSz8elll291FsAAAAAKBVkYAGl4NCkQ91MhC1rtsx5tQ8Wf6AbvrhBuyzAgP0TERGcSTDcYgEhWwq7357rJfvbl8ZHSH//TOr9rFSt7p6ebfhd+u/Z0vjB0s71XuoxAAAAAOw3AlhAKWma2FRvnP2Gjm5wdM4rTls9TQMnD9SG5A2ltBZAUmSkdPTl0g2zpY5XSMoVpJs7Tnr2GGnGKCk7i80FAAAAoFIggAWUolpxtTTyjJE6vcXpOa/6++bfdemkS7V069JSXBMgKaGudM7T0lVTpEYd9myStG3SpFukUadIK2exqQAAAAD4HgEsoJRZMfjHTn5Mlx1yWc4rr961Wpd9cplmr5tdymsDJDU7Rrr6a+nsx6S4Wns2yZpfpJdPkz4eKiVvZlMBAAAA8C0CWEAZiIyI1K2dbnVLxO7hXdvTt2vQZ4P06bJPy2CNqPIio6TOg6QbZkkd+ufaHAFp9n+lZztKP70mZWdX+U0FAAAAwH8IYAFlyLKwHu/2uGIjY91aMrIzdMs3t2jM/DEKBAJluGZUWYkNpD4vSVdMkuofvGczpGyWPrpBGt1DWjO3ym4eAAAAAP5EAAsoY1YP6+UeL7v6WCGPzXpMj858VFkU2UZZadlVuuZb6fQHpJjqe9aycoY08mTpk9uk1G1ltXYAAAAAKFUEsIBycFSDo/T6Wa+7mQpD3vj9Df1r6r+UmplaDi1AlRQVI3UdIv1jpnTIeXs2QSBbmj5Ceq6TNPcdiWxAAAAAAB5HAAsoJ61qtdIbZ7+hQ5IOyVnj53997upibU3dWk6tQJVUq6l04Rjp0vFS3TZ7NsHOddL4QdKYc6T1C6rkpgEAAADgDwSwgHJUr1o9vdrjVZ3Q9ISctc7ZMMfNULhyx8pybAmqpLanStf9IJ0yTIqO37MJln0rjegqfX6PlLazSm4aAAAAAN5GAAsoZwkxCXq2+7Pq265vzpqXbV+mSyZdovkb55dza1DlRMdJJ/9Lun66dOBZe7qfnSlNe1p6vov020cMKwQAAADgKQSwgAoQHRmte4+7V/848h85a9+culkDPx2oqSunVkCLUOXUaSkNGCf1HyvVar6n+9tXSu9cJr3ZT9q0pMptFgAAAADeRAALqCAREREafMRgPdj1QUVHRLtWpGSmaMiXQ/S/P/5XQa1CldP+7GA21om3SJExe7q/eIr0wnHSVw9LGSlVbrMAAAAA8BYCWEAFO7ftuXr+tOdVPaa6a0lWIEv3/3C/nv35WQWYHQ7lITZBOvXuYH2s1t32rDErTfpmuPTCsdIfn5VHSwAAAAAgLAJYgAcc3+R4/ffM/6p+tfo5rRk5d6SGTRumjKwMD7QQVUK9dtJlH0j9XpVqNN7T5S3LpLcukMZdIm1dXnk3hQWM03eFXzKS5ZbC7ifYDAAAAJSp4LglABWufd32evPsN3XtlGu1ZFuw9tBHSz7S+uT1erLbk0qMTazwNqIKiIiQDusjtTtd+nq49OOLUiAr2PEFE6TFX0gn3yod9w8pOrZybRALUD3UJGyf6hXV0ztXS7HBLEoAAAAApY8MLMBDGic21pizxuiYhsfktOrHNT/qb5P/pnW71nmopaj04mpIPf5PuuZbqflxe7qbmSJ9cb80oqu09JvgbIVkLQEAAAAoY1U6Ays1NVXx8fH7vYkzMjIUE5Or+DGwH2rF1dJLp7+kYd8N0yfLPnGv9MeWP3TpJ5fqxVNfVNs6bffj1YESanioNPAT6Zdx0mfDpOSNwRfY+If0Wm/pkPOk3z4I+6JkLQEAAAAoLVUuA2vt2rW68MILlZiYqGrVqqlRo0a69dZbXRCqJNLS0nT//ffr4IMPdq+TlJSkHj16aNasWSV5GSCs2KhYDT9puAYeNjDn/rW71uryTy7XzLUz2WooXzas8MiLpRtmSZ2ukhSxZ/2FBK8AAAAAoDRVqQDWkiVL1LVrV7377rtq0KCBevXq5QJX//nPf9S7d2/t2rWrWNs2PT1dJ5xwgu677z6lpKTo3HPP1aGHHqopU6aoS5cuGj9+fLFeB9ibyIhI3dTxJt3Z5U5F7A4Y7MjYocGfD9akpZPYeCh/1epIPR+Xrv5Katqx/NcPAAAAoMqqUgGsgQMHaunSpXrggQfcvx9//LHLyDr77LM1efJkPfzww8V6IwwfPtxlWv3tb3/TokWL9N5772nq1KmaNm2a4uLiNGjQIO3cubNYrwUU5eL2F+vJU55UXFSce2hGdoZu+/Y2jf51tALMfIaK0OQo6copUq+npLhaFdGCksvKDNbqSt4s7VgrN7Pihj+ktfOklbOlZdOCNb0AAAAAeFKVqYE1Z84cffvtt+revbuGDRuWszOsdpVlZDVt2lQvvfSSu6+ouliTJk1SRESEnnrqqTy1r4499lhddtllGjlypGbPnq2TTz7Zkzsd/nNq81P1So9XdMMXN2hL2hbXgSdnP6nVO1frjs53KCoyyn+dgr9FRkrHDJTanCo9ffi+9WXZ91JkhJSZLmWlSZm7l6z03f9PVc7/3W2pYR5rz9l9X+h54V4rNJMiAAAAAF+qMgGsV1991e2gyy+/vMCOSkhIUJ8+fTR69GhNmDBB/fr12+vOtCCVZV/Vrl27wOMaNmzobrPMruKwoYfh2HDHli1bauPG3QWTfWjbtm0+bHV4XuhL04imeua4Z3TbjNu0Onm1a+jbC9/Wyq0rNeyoYYqPKt6EBF7oS2mqTP3xZV8yVHSx9sK8tfdjrZ9s3LRJiknxTZN9+V7z8PG5tFSm/WIqU38qU1/YN95Wmd5r9MW72DfeVRn2TVZWlqKiyibBosoMIVy8eLF7l55yyilh362WmWVCj9ub66+/Xtdee23Yh3zxxRfu9iOPPNK7nwr4VrPqzfTc8c+pfe32OX2Ytm6abvrxJm1N2+rbfgEVIRAZq+zYRGVXq6usxEbKqtmsIpoBAAAAoBiqTAbWypUr3eYIZUjlF7o99Lh9MXbsWH3//ffq2bOnDjrooGK9xPz588M+LpSZVa9ekRPRe15l6EOIF/pST/U0psEY3Tb1Nn298mvXtN+3/q6h04fqxdNeVPOazYv1nvBCX0pTZeqPr/pidaX2Vc2mUnS8FB0nRcXu/n+sZPXe7DZ3u/27+z73mNBtoft331bg9t3P28tr2VDwXPMpBmtkPdRkn3pTLylJiq2+T8+tSL56rxWBvngX+8a72Dfexb7xpsq0X0xl6k9l6ovf901ZZV+ZKhPAWr16tWrUqOGKrIdTv359d/OqVav26Wj5888/6+qrr1bdunU1YsSIfXoNoLgSYhJcYffhM4a7YYRm+Y7lunTSpXru1OfUoX6H4r4UUHH+MdOXQZ+wvn9GOulWiXp0AAAAQJmoMkMIExMTlZKSUuisbbt2BbMIatasWeINbfWqzjrrLKWlpWncuHFq1oxhKCh70ZHRuqvLXRp69NCclVmB9ys/vVJfLf+q7BsAYI+vh0uvnydtX8NWAQAAAMpAlQlgWVApMzNTmzdvDrsZ169f724vafDJirWfccYZWrdunUaNGqXTTz+9DHYTEJ4Ngbrq8Kv08IkPu4CWSc1K1T+//qfeXhDMzAJQTv6cKo3oKv3xaTmtEAAAAKg6qlQAyyxcuDDs3g3dXpIA1tatW9WjRw8tXbpU//nPf9zMhEBF6NW6l0acNkKJMYlu9dmBbD04/UE9Nfsp938A5SR5k/TWhdLkO6TMtHJaKQAAAFD5VZkaWDbLoA3ve+edd3T88ccX2LNvvx3MVunWrVux9roNRzznnHM0d+5c3X333brllluK9TygrHRp3EVjzhqj66Zcp3XJ69xqXvn1Fa3ZtUYPdH1AsVGxSstK09glY919g+sMdrcB2C0mQbpzddjNsXHTJne7K9aeXyAgzXt3d9AqJXjvjy9Iy76T+r0q1Wsb9jUBAAAAFF+VycC65JJLVKdOHY0ZM6ZAFta7777rirDbUMCDDz44Z+tlZGRo1qxZBepm2VDECy64QN99952GDBmif//738Xf4kAZOrDOgXrj7DfUrk67nLVM+nOSrp1yrbanb9f4ReM1csFIt9j/AeQSEREsKh9useCWLeHui0uUjhkoXf211ODQPS+4dq700knSz2/KBbkAAAAA7LMqk4GVkJCgYcOG6eabb3Z1qv71r3/p0EMP1TfffKNHHnlE8fHxLpMqt969e2vy5Mm68cYb9cQTT+Tc9fe//10TJ05UkyZN1L59e7300ksFdkC7du1c1hdQ3hpVb6QxZ47RjV/fqOlrprvVz1g7Q5dNuswFsUJGzRulPu36kIWF/bOvWUvGnluZNGgvDfpS+myYNHNUsGcZu6QPr5OWfiX1fEKKL/lEIQAAAABUdQJY5qabblJsbKyGDh3qMqdCLDPro48+0gknnJDnPbF9e/DHfuhfk5WVpddff939f/Xq1bruuuvCvo8uvfRSAlioMDVia+jFU1/UPd/fowlLJ7h2LN22NE971ievd1lY/dv3r7B2ohIIZS2FE7N7OJ1lLVUVMfFSz8ek1t2kD6+XUrcGe25DDFfOlPqOlpp1rCpbAwAAACg1VSYDK+Qf//iHevbsqc8++0xbtmzRAQcc4P6uXbt2gY1qQa2pU6e6Qu0hkZGRmjAhGBDYm6ZNmxb1EKBMxUTF6KETHlLj6o1dtlU4ZGEBZeTgXlKTI6XxV0t/TQuuZMsyafQZUve7peOHSJFVZhQ/AAAAsN+qXADLtGrVSoMHDy5y4yUlJen888/P87iIiAgX8AL8wN6vQ44eohU7VmjysskFmkwWFlCGajWT/vaxNPUx6Zvhks0Imp0pTblX+vMb6bwRUo2GZdgAAAAAoPLg8i9QydnMgz+t/6nQXloWVnpWeiXfCkAFiYySut0mXTFRqtlsTyOWfCmN6CotnlJBDQMAAAD8hQAWUMlZnSvLtCqM3ffmb29W8q0AVLAWx0vXfCu177WnIbs2SG/0DRZ9zySIDAAAAOwNASygErPMqpfnvVxkD5/++Wn9uuHXIh8HYD8k1JUueiM4G2F0/J4X+v7ZYG2sTUv248UBAACAyo0AFlCJFZV9FZIVyNLlky/Xp8s+rcRbA/AAm7Wx05XSoK+k+u33NGj1z9JLJ0lz3/FAIwEAAADvIYAFVFKWfVXY7IPhZGRn6JZvbtEzPz2jrOysSrpVAI9oeEgwiNVx4J4Gpe+Uxg+S3r9GStvhkYYCAAAA3kAAC6ikipt9lZ8FvYZ8NUTb07dX0i0DeERsgnTOU9KFr0nxtfY06pex0ksny2VlAQAAAHAIYAGVUEmzr/KbunKqLpl4iZZuXVoJtw7gMYecK13znXTAsXsatnmJ9PLp0g/PS9nZHmswAAAAUP4IYAGV0L5mX+W2bPsyDZg0QF+v+LoSbiHAY2o3l66YKJ10q6SIYOOyM6RP75TeulDaucFjDQYAAADKV3T5rg5AeTi/3fnq3aZ32FVt2rTJ3Z6UlFTg/uxAtl799VWNnDfS3bcrY5eGfDlE1x95vQZ1GKTICGLeQJmJipa63yW1OilYC2vHmuCqFn8ujegqnf+S1OaUMls9AAAA4GX8GgUqobioOCXEJIRdqkVXc0u4+xNjE3XD0Tfo6VOeVkJ0gtsyAQX03JzndPPXNys5I7kSbi3AY1qdKF0zTTrwrD0N27lOev18acp9UlaGxxoMAAAAlD0CWAAK6N68u97q+Zaa12iec9+U5VN0yaRLtGL7CrYYUNaqJ0kXj5XOelSKit29toD03ZPS6DOlLcvKugUAAACApxDAAhBWm9ptXBCra9OuOfcv3rpY/Sf21/erv2erAWUtIkLqMlga9KVU78A9a1s1SxpxojTvf2XdAgAAAMAzCGABKFStuFp6vvvz+vthf895zPb07bp2yrX676//VSAQYOsBZa3R4dLVX0tHXbZnTWnbpfeulD68XkrfVdYtAAAAACocASwAexUVGaUbO96o/5z0H8VHxbvHWrH3x2c/rju+u0OpmalsQaCsxVaXzn1O6jdaiqu5Z20/vyG9dLK0Zm5ZtwAAAACoUASwABTLma3O1Otnv64m1ZvkPH7i0om6/JPLtWbn7tnSAJStw/pK13wrNeu0Zz2bFkkvnyr9OEIiKxIAAACVFAEsAMXWvm57je01Vp0a7fnx/Pvm311drFlrZxX7dQDshzotpYGfSCfcJCki+EJZ6dLk26SxF0u7Nu3HiwMAAADeRAALQInUja+rl05/SZccfEnO8zanbtagzwZp3IJx1MUCykNUjHTavdLlH0iJDfes8Y9PpBFdpT+nlkcrAAAAgHJDAAtAicVExuj2zrfr38f/2/3fZAYy9X/T/0/3/XCf0i0bBEDZa91NuvZ7qd0Ze9a1Y400prf0xQNSyrZgkff8S0ay3BLuPruNoYgAAADwmGiPtQeAj5zf7ny1qd1GN351o9anrHctH79ovJZsXaInuz2p+gn1fdQbwKeq15MGvCP9+KL0+T1SdoakgPTtY8EljHpFdfXO1XKF4wEAAACPIAMLwH7pUL+DxvUapyPqH5HzOr9s+EUXTbhIczcwMxpQLiIipOOuk66aItVtUy6rBAAAAMoTASwA+80yrUb3GK2+7frmvNaGlA26YvIVen/R+/v9+gCKqcmR0uCp0hEDivkEAAAAwB8IYAEoFbFRsbr3uHs1rMswRUcERydnZGfonu/v0cPTH3b/B1AO4hKl81+Uej9XDisDAAAAygcBLAClJiIiQhe1v0ijzhjlZisMeWvBWxr8+WA3WyGAcnJYn3JaUTmwovKFFZynID0AAECVQBF3AKXumEbH6O1eb2vIl0P0++bf3evPXDtT/Sf019OnPK2Dkw4u9XUCKEXLp0t1Wkg1GnmjmLsFqR5qEraDFKQHAACoGghgASgTjao30mtnvab7f7hfE5ZOcOtYs2uNLv/kct1//P06u/XZZbJeAKXgjfP3vEhsDalGQymxUTCgZUtiw4L/xteSKyYPAAAAlAECWADKTHx0vB464SG1r9teT8x+QtmBbKVmpeq2b2/Tgi0LNPSooYqKjCqz9QMoBek7pE22LN77i0VXyxXoCgW8cv1bo3EwCJZQl0AXAAAASowAFoAyZXWx/nbo33RgnQN1yze3aHv6dre+V399VX9s/kOPnPSIasXVKtM2ACih6g2k5I1SILv4T8xMkbYsCy57ExmzO4Mrf5ArX3ZX9foSAW4AAADsRgALQLk4rslxGtdrnKuLtXhrMJNj2uppGjBxgKuL1bZO23JpB4BiGDpHio6Xdm2QdqyVdq4L/uv+b/+uy/XvOqkks4zaY7evDC57ExEpF8Sy4Yr2LwAAAKo0AlgAys0BNQ7Qm2e/qWHThunzvz53612+Y7kumXSJHjrxIZ3a/NRyawuAIlj2Uygram+ys6WULbsDWmvyBbdyB7vWSpmpRa11D8v+suCYLQAAAKjyCGABKFcJMQl6/OTHNWreKD3383MKKKDkzGT986t/6tojrtU1R1yjSMu8AOAPkZYplRRcGh5aeJsDASl1255srlBWl/s3X+DL6m6Vlt8nSK1OlGqGn8UQAAAA/kAAC0C5s7pYV3e42tXFuv3b27UrY5drw4u/vKgFmxe4wu+JsYnl3i4AZchmKKxWO7jUP2jvK0rflXfo4pbl0hf37lvj3r86+LyazaQDOknNOksHdJYadZCiY/ftNQEAAFDuCGABqDDdDuimt3q+paFfDtWy7cHCz1+t+MoNKXym+zNqUbNFhbUNQAWKrS4ltQkuxgJa+xrACrGaW/NteT94S1Sc1ORIqVmnYEDLAls1G1dgpwEAALA3BLAAVKjWtVq7IJZlYk1dOdW1Zem2pbp4wsV69ORHdULTEyq0fYBvxSRId64O2/yNmza52+slJYXvnj23srDMq3AF47PSpBXTg8sPuztb64C8Aa1Gh5OlBQAA4BEEsABUuBqxNfTMKc/o+TnPu9pYZkfGDl035ToNPXqo/n7Y392wQwAlYJ8Zy2QKJyYleGth91cm/5ghpW6XVs6UVs6QVsyUVv8sF8DKb9sKuWX++OA9NhNj4yPzDj20wvb7w2qBZSSHf4XQ7ZZxFna/JcjtVwAAgCqIABYAT4iKjNKQo4eofd32bpbClMwUV+D9qZ+ecnWx7j/+flcAHgBKzIYGHtI7uJjMdGntvN0BrRnB4JYFrvKzWRNX/BhcQmo1l5ods2fYYUmztCxI9VD4gvL1iuqYZdRVhaAjAABAGASwAHjKGS3PcLWvhn41VKt2rnJtm7xssv7c9qee7v60miY2zWlvWlaaxi4Z6/4eXGewYqMoyAygGKx4e7OOweXYa4NP2L4mb0Br9ZxCsrSWS7aUZZYWAAAACiCABcBzDqp7kMb1HKdbpt6i6Wumu/Yt3LJQ/Sf01+MnP67OjTu728YvGq+RC0a6/9evVV/92/f3XF8A+ITL0jo3uBiXpTVXchlau4cehqulVViWVs6Mh52CMx5GxfhkQwAAAHgTASwAnlQ7vrZGnDZCT85+Uq/99ppr49a0rbr686v1r07/Ut92ffXyvJdz2m61s/q060MWFlAZVURBepeldUxw0XXBrbp99e6AltXTslpaRWRp/fpe8HlWS6vJUcEC8Y07VMY9BAAAUOYIYAHwrOjIaBessrpY931/n9Kz05UVyNLwGcM1celErU9en9N2+79lZJGFBVRCXilIX7OJdOh5wcVkpgVraRUnS2v5D3ILAAAA9gkBLACed06bc9S6VmtXF2td8jrX3nkb5xVoN1lYAMpVdNzes7QssLXGsrTSy7VZAAAAlREBLAC+cGi9QzWu1zjd/PXN+mn9T2HbTBYWgAoXLktrzdw9BeJXTJd2rKnwZgIAAPhNpN8aDKDqqletnp4/9XlVi65W6EYYOXek0sl2AOAVlqVlhdyPu166cIx0w2yvtAwAAMBXCGAB8JWPl36slMyUQtu8IWWDBkwcoC/++kIZWRm+6hsAAAAAIDyGEALwDcusyj3zYGEWblmof379T9WKq6UzW56p3m166/B6hyvCCkEDAAAAAHyHABYA37BZBnPPPFiUbWnb9PbCt93SsmZLVwy+V+teapLYpKinAgAAAAA8hCGEAHzBsq9slsF9tWz7Mj3787Pq8V4PDZw8UO8vel8703fu68sBAAAAAMoRASwAvlDS7Ctj2VbHNDymQP9mrZule76/R93e6aZbp96q71Z9p8zsTF9sBwAAAACoihhCCMDz9jX7aubamZrUZ5Ir7D5hyQRXAP6v7X/l9DctK02f/PmJW5Lik9SzdU9XL+ugugd5fpsAAAAAQFVCAAuA5+1L9pVZl7zODRW8qP1FGnzEYF3d4WrN2zhPHy35SJOXTXY1skI2pW7Sa7+95pYD6xzoAllntzpb9RPqe377APCRmATpztVhG7xx0yZ3e72kpPAdsucCAABUUQSwAHje+e3OdwGlcDbt/sGXVMgPvqjIqJyn2SyEHep3cMutnW7Vtyu/dVlZ36z8Js8Qwj+2/KHHZj2mJ2Y/oeMaH+eKv3dv3l3Voqt5flsB8DibDTW2evhGxqQEby/sfgAAgCqMABYAz4uLipP2xKHySI5Odn8nlDAzITYqVqe2ONUtW1O3uoysj5d8rLkb5+a8fnYgW9NWT3NLQnSCzmh5hgukdWzYUZERlBAEAAAAgPJCAAtAlVc7vrb6t+/vlj+3/akJSye4mlmrd+0Z5pOcmawPFn/glsbVG7sC8ZaZ1apWqyq//QAAAACgrJFCAAC5WEDqhqNu0Cd9P9HoHqN1ftvzVT0m73CfNbvWaNS8Uer9QW8NmDhAYxeM1ZbULWxHAAAAACgjZGABQBg2RLBTo05uuaPLHfpq+VeuXtb3q793QwtDrCi8LY/OfFQnNT3JZWWd1OwkN0QRAAAAAFA6CGABQBGsePvZrc92y4bkDZr05yRXL2vhloU5z8zMztSXK750S83Ymjqr1VkumNWhXgdXPL4oaVlpGrtkrHvY4DqDCYABAAAAQC4EsACgBOon1NffDv2bWxZuXhisl7V0gjambMx5le3p2/X2wrfd0qJmi5x6WU0Tmxa6pvGLxmvkgpHu/vq16rt6XAAAAACAIGpgAcA+OqjuQbr5mJv1eb/PNeK0ETq71dmKj4rP82p/bf9Lz895Xme+d6aumHyFC1TtSN+R5zGWffXyvJdzbrP6WulZ6fvYKgAAAACofMjAAoD9FB0Zra5Nu7plZ/pOTVk+xQ0xnLF2Rp5Xnr1utlsemv6Quh/QXb3a9NLxTY53Qa31yetzHmv/t9vIwgIAAACAIAJYAFCKEmMTdV7b89yyeudqTVw6UR8t+UjLti/LWYtlXH2y7BO31I2rq9Ss1AItsCysPu36UAsLAAAAABhCCABlp0liEw3qMEgfnfeRxvYcq4vbX6zacbXzrHBz2mYlZyYXaEQoCwsAAAAAQA0sAChzNgvhYfUO051d7tSXF3ypp095Wqc1P01REVF7XTe1sAAAAAAgiCLuAFCOYqJi1L15dz15ypMacvSQva6ZLCwAAAAACCKABQAVwGYZfPP3N4tcs81OyIyEAAAAAKo6AlgAUAHyzzxYmHXJ6/T+ovcroIUAAAAA4B0EsACgnFlGldW3Ki5qYQEAAACo6ghgAUA5K272VQhZWAAAAACqOgJYAFCOSpp9FUIWFgAAAICqjAAWAJSjkmZfhZCFBQAAAKAqi67KnQeA8nZ+u/PVu03vsKvdtGmTuz0pKSns/VGRUeXdXAAAAADwBAJYAFCO4qLipELiUMnRya4lCTEJ5dgiAAAAAPA+hhACAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMiAoFAwNMtrKJq1KihjIwMtWnTxrdbICsry7U9KirKt30IoS/exb7xLvaNd7FvvKky7RdTmfpTmfrCvvG2yvReoy/exb7xrsqwb5YsWaKYmBjt2LGj1Dc0GVgeVb16dbfT/WzZsmVuqQzoi3exb7yLfeNd7Btvqkz7xVSm/lSmvrBvvK0yvdfoi3exb7yrMuwbi2NYPKMskIGFMnPooYe6154/f36ZraO80BfvYt94F/vGu9g33lSZ9oupTP2pTH1h33hbZXqv0RfvYt94V2XaN2WBDCwAAAAAAAB4GgEsAAAAAAAAeBoBLAAAAAAAAHgaASwAAAAAAAB4GgEsAAAAAAAAeBqzEAIAAAAAAMDTyMACAAAAAACApxHAAgAAAAAAgKcRwAIAAAAAAICnEcACAAAAAACApxHAAgAAAAAAgKcRwAIAAAAAAICnEcACAAAAAACApxHAAgAAAAAAgKcRwAIAAAAAAICnEcACAAAAAACApxHAAgAAAAAAgKdFe7p18LW//vpLa9euVUREhDp37uzbvvz++++aN2+eoqKi1KFDB7Vr1863fdm8ebPmzJmj5cuXq3Xr1jrqqKNUo0YN3/YnJD09XT///LP788ADD1SdOnV806dNmzZp8eLFhba3Xr16atOmjW/6E7JgwQLNnj1b0dHROvzww3XIIYf4qg/z58/Xzp07i2xzly5dinyMl2zbts0dA5YuXaoWLVq4Y4CfPi+5ZWZmauHChZo7d64SExPVsWNHNWnSxEubu1Bbt251bTf22Qh3HM7IyNA333zjvkuTkpLUrVs31a5d29P9s++WNWvWuDaG+2zYPrPjgmnevLkaN27suf7Y594+/+aggw4Ku83tc2TfOcuWLVPbtm3d56h69eqe64uxdtp3ZGHfJYFAwH2G7FzHjtd2nmPfo15kbdy+fbv7vB966KFFNtGOcxs2bFBCQoL7HvIa+yzYZ6JBgwZq1apVnubZcTotLa3QJtt7LjY21jNdWrJkiTZu3OjaZG0LJyUlRV999ZX7bWD9tWN2zZo1PdOH3ML1xz73dm5TlKZNm6pZs2ZFPazchM5nbFsffPDBYdf722+/ucdlZ2frsMMOK9bnqyLkPme2Y1W1atUKNMPeh3ZMW7FiheuHPc5LnxVj5/3WRvueL+45su2fn376yf2uts9OYfuySggAZeDFF18MxMfHByS5f/3ozz//DJxxxhmuD7mX8847L7Bq1SpfdSk9PT1w++23BxISEvL0pU6dOoFRo0b5qi/h3HvvvTn9+uCDD3zVnxdeeKHAeyz3++3SSy/1VX82btwYOOeccwr0qUePHoG//vrLN3059thj97pfQvsoMzPTN3165plnArVr187Trxo1agQeeeQR3/QhZObMmYFDDjkkT18iIiICN954YyAlJcXT/fnuu+8CzZs3z2m7/Z3f/Pnz8zzG3m/VqlULvPPOO57t28iRI10bra3R0dEF2mmf/+OPPz6n34899pjn+jJ79uxAu3btcto4YcKEAm189tlnAzVr1szz3qtfv37g9ddf91R/tm/fHrj44otz2hnuu2TatGmBjh07FjjW9erVK7By5UrP9MfOYW655Rb3Gbf3lx2fi7Jhw4ZAvXr13OOPPPLIoh5erjZv3uzOJUPfI9dcc02B9detW3ev30HLli0r1zYXJjs7OzB8+HD3mbf+NGvWLOxD33jjjQLfP9ZHO254yd76M3ny5GKdFwwbNswTXUpNTQ0MGTIkp83dunUr0K5FixYFunfvXqBf9tiFCxd6oh8hn3/+eaBhw4Y5bf3111/ztM/6e8cddwSioqLy9Kdt27aB77//3hN9WbNmTaBv374Ftvepp54aWLJkSdg2pqWlBS666KICz7Fjuh0bqyIysFCq7OrEVVddpf/9738uw2flypWl+vrlJTU1VT179nRXJAYMGKDevXu7q2Tjxo3TBx984K4wf/fdd+5qpR9cd911evnll92V/muvvdZd+ba+Pf744xo0aJDq1q2rPn36+KErBdjVsIcfftiXbTeWXWGuuOIKdyU/P7sS5hd2Jck+N9OnT9cpp5yi888/313xe+eddzRp0iT16tVLP/zwg2czFXIbPHiwa284O3bs0COPPOKu/NmVMD8YPXq0hgwZ4jKU7r77brVv395dAXzsscd02223KS4uTkOHDvVDV9xVyK5du7qsEjs+n3XWWe6759VXX9WTTz7prmp+9tlnioz0VpUEy3Sx941tf7sabMdhy1jKzzJ+LdvKsrSuueYa93/r84svvqj+/fsrOTlZf/vb3zyzrywj5uqrr9bbb7+tli1buuwK+77Mzb43//73v7s+WVZTKPvMS5577jndcsstbj9Zdsiff/5ZoHn2HrvhhhtcdsX999/vHmf7y953l112mcuUs/djRbPMnosuushlkdhnPVzWyK+//qozzzzTZfnYeUH37t3dZ2rs2LGaMGGCOyeYNm1ahZ/n2H6w9/2MGTMK7Us4N998s8vE8Jrvv/9eF198sfvsF7ZvLAvQMubt/XXllVeG7YIXsjHXr1+vyy+/XJ9++ule9817773nPh/WZtsvlj2yaNEiPfXUU+7YYdmLdiyvaEX1x0ZgPPjgg4U288MPP9TMmTM9cY5j29eOAZaBWdj7zM5l7Jztjz/+cO/J0O8AO16/+eabOvvss92xpFatWhW6a7KysnTvvfe6c33LvrTM3VCmb272WbF22/HZjtOWZf7jjz/qhRde0IknnujOC+w4V1GsH7aN7Tz4vPPO0wUXXODOU2x72/en7QvLsMqdVWYZcXb7lClTdMIJJ7jPkb3O66+/rjfeeMMd4+z82i/noqWmKkbtUHb69evnIsQXXHBBYOvWre5qix8zsOwKq/XDrlzkd+GFF7r73n333bLbkKVo8eLFrr2HHXZYYOfOnXle2bIY7L7DDz+8FNdYfuxK2YknnhiIiYlxGT7WF79lYIWukM+bN6/8NlwZeeutt9w+GDhwYCArKyvPWk4++WR33/PPP19Gay8/drXZ+nLzzTeX30r3U8uWLQOxsbEFrqhapqllZiYlJe3nGsqPfeZt+z/99NN5VmpXIs866yx339ixY8uvQcU0YsSInGPxb7/9lvN9mT8Dy74/rQ+WnZnbrFmzAomJiYFGjRp56qpr//79XXv79OkT2LJli8t6yZ2B9fPPP7v77faJEye6zCv720sZWOPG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kyNVJPtM20RgFlQfPny4y4AvjAXlL7roIrePLCMuP/sNYRdXrZSCHzPO90sAKEO1a9cOxMfHl+EaysaOHTsCnTt3DthM84899ljZrKScvPbaa64fhx12WGDt2rV51vrLL78EkpKSAlFRUe7/fnbLLbe4fn7wwQe+6caqVasC0dHRgTp16gTmzp2b0+7s7OzAXXfd5fpz5pln+qY/119/vWvz5ZdfHkhNTc1p92+//RZo1qyZu++rr77yTX/MnXfe6dp99913+6rduX366aeuD23btg2sXr06z33r1q0LHHzwwe7+//3vf77o4wUXXODaO2jQIPdZCZk8eXKgWrVqgZYtWwaysrI835d+/fq5fnz33Xd52jp06FB3+4ABA/L076WXXnK3H3744Z7uW7169dxxrTD2ner179arrrrKtXHChAl5uvHGG28EIiIiAgcddJD77PjBlClTXF8uvfTSPM1t0aKFu93eV7mlpaUFBg8e7O67+OKLPdXFZcuWuXYde+yxxWrXzp073eOPPPLIYj2+vNn5irXvmmuuybPqq6++2t1+3XXXBTIzM3PuW7hwofsutXO26dOnl3dz98raaW229uVm+ywuLs6d58yYMSPnLnv8TTfd5J5z2mmneaovprD+mE2bNgVq1KgRqFmzZmDz5s2ea3t+CxYscNu5W7duee7q1KmTu/3JJ58s8JynnnrKs58de79Yu3/99decds+bN88dm+0cYNGiRTm3p6SkBHr27OkeP3r06ArdV3ZsPf30011b7rjjjmK1xT4z9vimTZsG/vrrr5znLFmyJNCoUSN335w5c4r1WpUJQwiBMCwN3VI2LXXTZoGxJT+rsTJu3DjPbz+rCWOzcLz33nsuJdjSVq1GkaUEW/FZy/SxAtv5h+Kg7FnWmxXPtSt4dmXIhj3ZFSQb8jV//ny3n/xUl+ihhx5ysyXZlS67SmxXke3KkV1htWGQlg1oNbL8wq4+WraFFab3a/aVsc/8dddd51LVLVPBhkJbvQQbPmCFW+2KoKXb21BCP7CMOHufWVHWmTNnus+OzXZpx2yruWLF6nPP5OM3VqTZhjtYcX07FlhB51D/rCitZZmh/FkNxoEDB7psHvveLOzzYvXZQvULvczeX5YdYzWvbOr5Y445xh2nLYvWhra0atVKzz33nJe7UGnZd6llLdsxe8qUKTrhhBNc/Tv7v2WT2BDWzp07+6L/LVq00DPPPOO+g7p27epq/di5jx3jbCZFG/pkoxz8xLJ9rOaaTSbih8zlwti5mmXP33jjjW4CFHtPWSaPfe/MmTPHDY+08il+cNhhh7n9Ycdfy461LCc7D7AZl20mTDu/tnqZFcnOI21Ge9vGoXPk/GyEiZ2XhdgQTzsnePDBB93wx9NOO819/9h5tb0HLRvYbyMbSkVlisbBe+wKX8OGDb3XsCLYVQrLHtvbctRRRxX1Mp6Rnp7urrK2b9/eXbmziL1lxnXt2tVdna0Mhg0b5vbXxIkTfdedDz/80F0hDu2b+vXrBwYOHBjYuHGj7/pimVe33XZboEGDBu59ZpkYHTp0CIwbN853fXnwwQfde8r+9TvLVHr77bfdcSs2Ntbtm5iYGJfNY1mafshYym3FihWBSy65JJCYmOj6YstJJ50UmDlzpm92lWUq2vvrhx9+KNBmywK2jBnLXAj178QTT3QZGF7XunVrl9lbmGeffdb12/71qhtuuMG10bL6Quy7pajzArv/vffe81S3vv76a9cuy+rJz7JjL7zwwkCtWrVy3md2pf/2228PbNu2zVP9MMuXL3d9KW7GjmVg2ePts+NFoffUjTfeWKB5luFnmXCWuRQ6Xtt5gp0veJFlLNm2PuSQQ8I2z45zlvFj3zvWHztHsGPghg0bvNidQvuzdetWl2Vmy5YtWzzZ9vz++OMPt2969epV4D77Lr3yyivdeWfou8ayaO0cNHfGj5ece+65rj92/MrNznMsS/bAAw902VjWH/sust8Hlv1U0fr27Vvkd4j9bg7HfsM1adIkZx/Z++/VV1+t6C5VmAhbc6lEwgD4gtW2sCt5jRo18nWWQmVkNW9sRpvKUozRpve1K3iFFW9FxbC6IzbLnb3PQsX1/cpOYezqqtXzCBU3rkzsmGCF6e0qf2XsH7zDjtd2rA7NGgfvsGOA1SGqDDMsVrbznMrEzj/tO9XPWWUhu3btchlKdp7j54zs3Gzf2O83Y6M1qlzdq1wIYAEAAAAAAMDTmIUQAAAAAAAAnkYACwAAAAAAAJ5GAAsAAAAAAACeRgALAAAAAAAAnkYACwAAAAAAAJ5GAAsAAAAAAACeRgALAAAAAAAAnkYACwAAAAAAAJ5GAAsAAAAAAACeRgALAAAAAAAAnkYACwAAAAAAAJ5GAAsAAAAAAACeRgALAAAAAAAAnkYACwAAAAAAAJ5GAAsAAAAAAACeRgALAAAAAAAAnhbt6dYBAABUYqmpqbr44ouL7OGTTz6pli1bFvm4ivL8889rypQpeuSRR3TggQdWVDMAAEAlFhEIBAKVuH8AAACetWvXLiUmJhbZvjlz5uiII44o8nEVZdCgQXr55Zf1448/qkuXLhXVDAAAUImRgQUAAFDBmjZtqiVLlhTaitjY2ApuIQAAQMUigAUAAFDBIiIiFBcXt8+tyMrKUlRUVLGfn52drcjIkpVCLek6MjMzFR3NqSYAACgdJTtzAQAAQIXq27evGjdu7AJEjz76qFq0aOGCX4cccohuueUWV1crnOTkZN18881uKKI9vnXr1q7+1p9//llofz7//HP16NFD9erVU7Vq1dw6nnjiCaWnp4d9jlWmGDVqlNq0aaOYmBiXWTZkyBDt3LmzQrcZAADwPwJYAAAAPrJ582atXbtW99xzj4YNG+YCWH369NG2bdv0+OOP67jjjtP27dvz9GjlypXq2LGjCz5ZMMmCYHXq1NE777yjI488Up999lmBLfDwww+74NW3337rgl72HFuHBcF69+4dNohlwauhQ4e6Qu7nnXeeq/H17LPPasCAAT7awgAAwIsIYAEAAFQwy1xKS0sLu2RkZIRt3XPPPacvvvhCU6dOdYGopUuXql+/fq7g+2OPPZbnObfeeqsWLFjg/rVaW+PGjdPs2bP1/vvvu0CUFWFPSUnJec68efN09913q3nz5vrll1/cesaOHevWYUXaP/30U73yyisF2jVx4kTNnTtXn3zyiXvt3377zWWLffzxx/r5558reCsDAAA/I4AFAABQwVatWqX4+Piwy4UXXhi2dddff71OPPHEnPtsWODIkSNVvXp1l2kVCnz98ccfLmBlw/+GDx+e57Usk+rqq6/W8uXLNXr06Jz7HnjgAVfzyl6nXbt2edbx2muv6cknn9QZZ5xRoF2333672rZtm3N7kyZNdM0117i/LSgGAACwr6isCQAAUMGsvlTPnj3DtqJTp05hb7chevnZsMDu3bu7jCerbWVD+SzzyTK8rN6VFYvP75JLLtEzzzyTJ0PKnpOQkBB2HfaatoRjwxHzs3pYxoYxAgAA7CsCWAAAABUsKSlJ7777bolaccABB4R9vNXEMosXL3aBJsvAMq1atQr7eCvmbmyIobHMLQt+WeZVSWcqtEBcfqGZCC2IBgAAsK8YQggAAOBDNqtgOFY43dSoUcP9a0MKTWGzE4ZuDz3OAk42HLGwxwMAAFQEAlgAAAA+FMqYym/+/PnuplDtqoMOOsj9/euvv4btZag21cEHH+zut2GGlrllQ/5s1kEAAAAvIIAFAADgQy+++GKBVs+aNUszZsxwQatGjRq5+4899ljVrFlTY8aM0fbt2ws8x+pfmdNPPz3nPivQnpmZqRdeeKHA46dNm+aGHVrBeAAAgPJCAAsAAKCCpaWlucBQYcvWrVsLtPCHH37QkCFDtG7dOle36ssvv3SzCpr/+7//y3m81de66667tGXLFlfgfc6cOcrOztZff/2lq666SpMnT9Zpp52Wp4j8nXfeqXr16umee+7Rs88+655rz/n66681YMAAVyMrlNkFAABQHijiDgAAUME2bNigE044odBWWJCpR48eee5/5ZVXXDDJAkyxsbFKT093w/+GDRumvn375nnsjTfeqLVr1+qpp57SUUcdlfN4Y0Gt1157Lc/ja9WqpQkTJqh///4uSDZ06FD3HAu0RUVFucysk08+uYK3GgAAqEoIYAEAAFQQCwoNHz68yLVbTar8TjrpJP3yyy9uKN+yZctcDaszzzxTXbt2LfDYmJgYPfHEE+rXr5+mTJni6mHZbIVdunRRnz59ws42aPdZttbbb7+t2bNnuywwy7oaOHBggRkN7TXatm0bdmbEDh06uD6eeOKJRfYTAACgMBEB5jQGAADwjVNOOcUN5du4caMbHggAAFAVUAMLAAAAAAAAnkYACwAAAAAAAJ5GDSwAAAAf6dy5s+Lj411dKwAAgKqCGlgAAAAAAADwNIYQAgAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNMIYAEAAAAAAMDTCGABAAAAAADA0whgAQAAAAAAwNP+HyYGglUahNzdAAAAAElFTkSuQmCC)

### Experiment 9

Import the MNIST dataset and apply the required transforms to it:
"""

mnist_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=ptm_transform)
mnist_test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=ptm_transform)

#Split train and validation sets
mnist_train_dataset, mnist_val_dataset = random_split(mnist_train_dataset, [train_size, val_size])

mnist_train_loader = DataLoader(mnist_train_dataset, batch_size=64, shuffle=True)
mnist_val_loader = DataLoader(mnist_val_dataset, batch_size=64, shuffle=False)
mnist_test_loader = DataLoader(mnist_test_dataset, batch_size=64, shuffle=False)

"""Create a new instance of the pre-trained model and apply the modifications from the previous experiment:"""

pretrained_model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)

for param in pretrained_model.features.parameters():
  param.requires_grad = False

pretrained_model.avgpool = nn.Identity()
pretrained_model.classifier = nn.Sequential(
    nn.Linear(1280 * 4 * 4, 256),
    nn.ReLU(),
    nn.Linear(256,10)
)

pretrained_model = pretrained_model.to(device)

"""Train the fully connected layers of the modified version of the pre-trained model and MNIST dataset:"""

start_time = time.time()

pretrained_train_losses = []
pretrained_train_accs = []

# Define the loss function
loss_fn = nn.CrossEntropyLoss()

# Instantiate SGD optimizer
sgd_opt = optim.SGD(pretrained_model.parameters(), lr=0.01, momentum=0.9)

epochs = 10 # might change later depending on observed accuracy

print("Training pre-trained model:")
for e in range(epochs):
  pretrained_model.train()
  pretrained_model.features.eval()
  running_loss = 0.0
  correct=0
  total=0

  for i, (images, labels) in enumerate(mnist_train_loader):
    # Move training data to GPU if active
    images = images.to(device)
    labels = labels.to(device)

    sgd_opt.zero_grad()

    # Forward pass
    predictions = pretrained_model(images)

    # Loss computation
    loss = loss_fn(predictions, labels)

    # Backward pass
    loss.backward()

    # Update weights
    sgd_opt.step()

    # Accumulate loss for each epoch
    running_loss += loss.item()

    # Print progress every 100 batches
    if i % 100 == 99:
        print(f'Epoch [{e+1}/{epochs}], '
              f'Batch [{i+1}/{len(mnist_train_loader)}], '
              f'Loss: {running_loss/100:.4f}')
        running_loss = 0.0

  # Validation Phase
  pretrained_model.eval()
  val_loss = 0.0
  train_loss_epoch = 0.0

  with torch.no_grad():
    for images, labels in mnist_val_loader:
      images = images.to(device)
      labels = labels.to(device)

      val_outputs = pretrained_model(images)
      loss = loss_fn(val_outputs, labels)
      val_loss += loss.item()

    for images, labels in mnist_train_loader:
      images = images.to(device)
      labels = labels.to(device)

      train_outputs = pretrained_model(images)
      loss = loss_fn(train_outputs, labels)
      train_loss_epoch += loss.item()
      pretrained_train_losses.append(loss.item())

      _, predictions = torch.max(train_outputs, dim=1)
      total += labels.size(0)
      correct += (predictions == labels).sum().item()
      train_accuracy = 100 * correct / total
      pretrained_train_accs.append(train_accuracy)

  # Average training and validation loss
  avg_train_loss = train_loss_epoch / len(mnist_train_loader)
  avg_val_loss = val_loss / len(mnist_val_loader)

  print(f'Epoch [{e+1}/{epochs}] - '
          f'Train Loss: {avg_train_loss:.4f}, '
          f'Val Loss: {avg_val_loss:.4f}')


print("Done Training pre-trained model!")

"""Testing the pre-trained model with the MNIST dataset:"""

test_cnn(pretrained_model, mnist_test_loader)

"""EfficientNetV2 has 99.06% of accuracy on the MNIST dataset.

We then decided to test how our best MLP and the PyTorch CNN performed on the MNIST dataset.

#### Best MLP performance with MNIST:

Import the dataset and apply the required transforms:
"""

mmlp_train_dataset = datasets.MNIST(root='./data', train=True, download=True,transform=transform)
mmlp_test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
mmlp_train_dataset, mmlp_val_dataset = random_split(mmlp_train_dataset, [train_size, val_size])

mmlp_train_loader = DataLoader(mmlp_train_dataset, batch_size=64, shuffle=True)
mmlp_val_loader = DataLoader(mmlp_val_dataset, batch_size=64, shuffle=False)
mmlp_test_loader = DataLoader(mmlp_test_dataset, batch_size=64, shuffle=False)

X_train, y_train = dataset_to_numpy(mmlp_train_loader)
X_val, y_val = dataset_to_numpy(mmlp_val_loader)
X_test, y_test = dataset_to_numpy(mmlp_test_loader)

"""Training the MLP with MNIST:"""

best_model = MLP(hidden_layers=[256, 256], activation="relu", seed=42)
mmlp_loss_history, mmlp_acc_history = best_model.fit(
    X_train, y_train,
    learning_rate=0.05,
    epochs=25,
    batch_size=64,
    reg_lambda=0.001,
    reg_type='L2'
)

"""Testing the MLP:"""

mlp_mnist_preds = best_model.predict(X_test)
mlp_mnist_acc = evaluate_acc(y_test, mlp_mnist_preds)
print(f"Best MLP's accuracy on MNIST: {mlp_mnist_acc:.4f}")

"""Our best MLP had an accuracy of 98.22% on MNIST.

#### PyTorch CNN performance with MNIST:

Import MNIST and applied the required transforms to work with the CNN:
"""

mcnn_train_dataset = datasets.MNIST(root='./data', train=True, download=True,transform=cnn_transform)
mcnn_test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=cnn_transform)

#Split train and validation sets
mcnn_train_dataset, mcnn_val_dataset = random_split(mcnn_train_dataset, [train_size, val_size])

mcnn_train_loader = DataLoader(mcnn_train_dataset, batch_size=64, shuffle=True)
mcnn_val_loader = DataLoader(mcnn_val_dataset, batch_size=64, shuffle=False)
mcnn_test_loader = DataLoader(mcnn_test_dataset, batch_size=64, shuffle=False)

"""Training the CNN with MNIST:"""

mcnn = ConvNN().to(device)
train_cnn(mcnn, mcnn_train_loader, mcnn_val_loader)

"""Testing the CNN:"""

test_cnn(mcnn, mcnn_test_loader)

"""The PyTorch CNN had an accuracy of 99.03% on MNIST.

In all three cases (pre-trained model, MLP and CNN), we see that there is a tendency to performing better on MNIST than FashionMNIST.

In a way, we could say that this is due to the fact that the structure of the images in MNIST is simpler, and the patterns and features each model needs to memorize are less complex than for FashionMNIST.

### Plots

#### Plot and compare the results of the 8 trained models
"""

all_models_history = {
    '0-Layer MLP': {'loss': train_losses_0, 'acc': train_accs_0},
    '1-Layer (256)': {'loss': train_losses_1, 'acc': train_accs_1},
    '2-Layer ([256,256])': {'loss': train_losses_2, 'acc': train_accs_2},
    '2-Layer (Tanh)': {'loss': train_losses_tanh, 'acc': train_accs_tanh},
    '2-Layer (Leaky-ReLU)': {'loss': train_losses_leaky_relu, 'acc': train_accs_leaky_relu},
    '2-Layer (L1 Reg)': {'loss': train_losses_l1, 'acc': train_accs_l1},
    '2-Layer (L2 Reg)': {'loss': train_losses_l2, 'acc': train_accs_l2},
    '2-Layer (Unnormalized)': {'loss': train_losses_raw, 'acc': train_accs_raw},
}

# Create comparative plots
plt.figure(figsize=(16, 6))

# Plot Training Loss Curves
plt.subplot(1, 2, 1)
for name, hist in all_models_history.items():
    plt.plot(hist['loss'], label=name, linewidth=1.5)
plt.title('Training Loss Across All 8 Models', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
plt.grid(True, linestyle='--', alpha=0.5)

# Plot Training Accuracy Curves
plt.subplot(1, 2, 2)
for name, hist in all_models_history.items():
    plt.plot(hist['acc'], label=name, linewidth=1.5)
plt.title('Training Accuracy Across All 8 Models', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

"""####

### For creativity, we explored:


*   effect of Leaky Relu vs relu on more layers (12) -  extension of exp 2
*   tune hyperparameter for exp 3
*   our best MLP and CNN with MNIST dataset - extension of exp 9
"""