import torch
from torch import nn
import numpy as np

from preprocessing_and_metric_functions import load_and_preprocess_data
from model_architecture import IntrusionDetectionModel
from smo_optimizer import hybrid_optimizer

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path="UNR-IDD.csv", device=device)

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    model = IntrusionDetectionModel().to(device)
    loss_fn = nn.CrossEntropyLoss()

    def objective_function(x):
        a = x[0:1024].reshape(32, 32)
        b = x[1024:2048].reshape(32, 32)
        c = x[2048:].reshape(6, 32)

        model.layer1.weight.data = torch.from_numpy(a).float().to(device)
        model.layer1.bias.data = torch.from_numpy(np.array([a[:,1]])).float().to(device).squeeze()
        model.layer2.weight.data = torch.from_numpy(b).float().to(device)
        model.layer2.bias.data = torch.from_numpy(np.array([b[:,1]])).float().to(device).squeeze()
        model.layer3.weight.data = torch.from_numpy(c).float().to(device)
        model.layer3.bias.data = torch.from_numpy(np.array([c[:,1]])).float().to(device).squeeze()
        
        y_logits = model(X_train)
        loss = loss_fn(y_logits, y_train)
        
        y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)
        acc = accuracy_fn(y_true=y_train, y_pred=y_pred)
        print(f"Current Accuracy: {acc:.2f}% | Current Loss: {loss.item():.4f}")
        
        return loss.item()

    bounds = np.array([[-1, 1]] * 2240)
    n_agents = 30
    n_iterations_coa = 10000
    n_iterations_fpa = 500

    params = {
        'alpha': 0.5,
        'beta': 0.5,
        'delta': 0.5,
        'gamma_val': 0.5,
        'lambda_val': 1.4,
        'p': 0.8
    }

    print("\nStarting Hybrid Optimization...")
    best_position, best_score = hybrid_optimizer(
        bounds=bounds,
        n_agents=n_agents,
        n_iterations_coa=n_iterations_coa,
        n_iterations_fpa=n_iterations_fpa,
        objective_function=objective_function,
        **params
    )
    
    print("\nOptimization Finished.")
    print(f"Final Best Score (Loss): {best_score}")