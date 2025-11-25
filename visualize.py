import matplotlib.pyplot as plt
import numpy as np 
from nueron3 import NeuronEnsemble, NeuronPipeline

def plot_data(X, Y, title="Training Data"):
    plt.figure(figsize=(5,5))
    
    for label, marker, color in [(1, 'o', 'blue'), (-1, 'x', 'red')]:
        idx = (Y == label)
        plt.scatter(X[idx, 0], X[idx, 1], marker=marker, color=color, label=f"Class {label}")

    plt.legend()
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.grid(True)
    plt.show()

def plot_accuracy(acc_list, title="Accuracy During Training"):
    plt.figure(figsize=(6,4))
    plt.plot(acc_list, linewidth=2)
    plt.ylim(0, 1)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.grid(True)
    plt.show()

def plot_decision_boundary(model, X, Y, title="Decision Boundary"):
    # works only for 2D features
    if X.shape[1] != 2:
        print("Decision boundary visualization requires 2D input.")
        return

    # plot data points
    plot_data(X, Y, title=None)

    ax = plt.gca()

    # generate line over the feature space
    x_vals = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 100)
    w = model.neuron.w if hasattr(model, "neuron") else None

    # For ensembles or pipelines, visualization is defined only for simple neurons
    if w is None or len(w) != 2:
        plt.title(f"{title}\n(Visualization only for single neurons)")
        plt.show()
        return

    # decision boundary for w0*x + w1*y = 0
    if w[1] == 0:
        y_vals = np.zeros_like(x_vals)
    else:
        y_vals = -(w[0] * x_vals) / (w[1] + 1e-8)

    plt.plot(x_vals, y_vals, 'g--', linewidth=2, label="Decision Boundary")
    plt.legend()
    plt.title(title)
    plt.show()

def visualize_model(model, indent=0):
    prefix = " " * indent
    print(f"model: {model}")

    if hasattr(model, "neurons"):
        print(prefix + f"{type(model).__name__}:")
        for neuron_wrapper in model.neurons:
            name = neuron_wrapper.neuron.__class__.__name__
            print(prefix + f" ├── {name} → output dim = 1")
        print()
    else:
        print(prefix + f"Unknown model type: {type(model).__name__}")
