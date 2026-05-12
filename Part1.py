import numpy as np
import torch


class Neuron():
    def __init__(self):
        pass

    def __call__(self, x, w, b, activation) -> float:
        z = np.dot(w, x) + b
        return activation(z)


class Layer():
    def __init__(self, input_size, output_size, input_structure):
        # input_structure est un masque binaire (output_size x input_size)
        # None = fully connected donc masque de 1 partout
        if input_structure is None:
            self.input_structure = np.ones((output_size, input_size))
        else:
            self.input_structure = np.array(input_structure)

        self.weights = np.random.randn(output_size, input_size) * 0.01
        self.biases = np.zeros(output_size)

        # un euron par neurone de sortie
        self.neurons = [Neuron() for _ in range(output_size)]

    def __call__(self, x, activation):
        x = x.flatten()

        # le masque coupe les connexions qui doivent pas exister
        masked_weights = self.weights * self.input_structure
        z = np.dot(masked_weights, x) + self.biases
        return activation(z)


# ---- fonctions d'activation ----

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def tanh(x):
    return np.tanh(x)


def leaky_ReLu(x, alpha=0.01):
    # version du ReLU qui laisse passer un petit gradient negatif
    # pour eviter les neurones qui s'eteignent completement
    return np.where(x >= 0, x, alpha * x)


def softmax(x):
    x = np.array(x)
    if x.ndim == 1:
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x)
    else:
        # pour un batch 2D, softmax sur chaque ligne separement
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)


# ---- fonctions de perte ----

def MAE(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def MSE(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def log_cosh(y_true, y_pred):
    diff = y_pred - y_true
    return np.mean(np.log(np.cosh(diff)))


def cross_entropy(y_true, y_pred):
    y_true = np.atleast_2d(y_true)
    y_pred = np.atleast_2d(y_pred)
    # somme sur les classes, moyenne sur les exemples du batch
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-10), axis=1))


# ---- entrainement ----

def train(model, epochs, optimizer, criterion, train_loader, test_loader, device):
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    print("Starting training...")

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_accuracy)

        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_test_loss = running_loss / len(test_loader)
        test_accuracy = 100 * correct / total
        test_losses.append(avg_test_loss)
        test_accuracies.append(test_accuracy)

        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | Train Accuracy: {train_accuracy:.2f} | Test Accuracy: {test_accuracy:.2f}%")

    return train_losses, test_losses, train_accuracies, test_accuracies
