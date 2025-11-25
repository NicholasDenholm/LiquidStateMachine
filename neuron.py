import numpy as np
import matplotlib.pyplot as plt
import datagen


class Neuron:
    def __init__(self, n_features, eta=1.0):
        self.w = np.zeros(n_features)
        self.eta = eta

    def predict_raw(self, x):
        raise NotImplementedError

    def update_rule(self, x, y, y_hat):
        raise NotImplementedError

    def predict(self, x):
        return np.sign(self.predict_raw(x))

    def fit1(self, X, Y, epochs=20):
        for _ in range(epochs):
            for x, y in zip(X, Y):
                y_hat = self.predict_raw(x)
                if self.should_update(y, y_hat):
                    self.w += self.update_rule(x, y, y_hat)
        return self

    def fit(self, X, Y, epochs=20):
        accuracies = []

        for _ in range(epochs):
            for x, y in zip(X, Y):
                y_hat = self.predict_raw(x)
                if self.should_update(y, y_hat):
                    self.w += self.update_rule(x, y, y_hat)

            # accuracy this epoch
            preds = np.array([self.predict(x) for x in X])
            acc = np.mean(preds == Y)
            accuracies.append(acc)

        return accuracies


    def should_update(self, y, y_hat):
        return y * y_hat <= 0


class NeuronWrapper:
    def __init__(self, neuron_cls, n_features, eta=1.0):
        self.n_features = n_features
        self.neuron = neuron_cls(n_features, eta)

    def ensure_shape(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features:
            raise ValueError(f"Neuron expected {self.n_features} features, got {X.shape[1]}")
        return X

    def fit(self, X, Y):
        X = self.ensure_shape(X)
        self.neuron.fit(X, Y)

    def predict_raw(self, X):
        X = self.ensure_shape(X)
        return np.array([self.neuron.predict_raw(x) for x in X])

    def predict(self, X):
        X = self.ensure_shape(X)
        return np.array([self.neuron.predict(x) for x in X])


# ___________ Ensembler _______________ #
class NeuronEnsemble:
    def __init__(self, neurons):
        self.neurons = neurons

    def fit(self, X, Y):
        for n in self.neurons:
            n.fit(X, Y)

    def predict(self, X):
        preds = np.array([n.predict(X) for n in self.neurons])  
        return np.sign(preds.sum(axis=0))  # majority vote

def random_ensemble(n_features, size=3, eta=1.0):
    neurons = []
    for _ in range(size):
        neuron_cls = np.random.choice(NEURON_TYPES)
        neurons.append(NeuronWrapper(neuron_cls, n_features, eta))
    return NeuronEnsemble(neurons)


# ========== Pipeline ================ #
class NeuronPipelineRandom:
    def __init__(self, neurons):
        self.neurons = neurons

    def fit(self, X, Y):
        current_X = X
        for neuron in self.neurons:
            neuron.fit(current_X, Y)
            current_X = neuron.predict_raw(current_X).reshape(-1, 1)
        return self

    def predict(self, X):
        current_X = X
        for neuron in self.neurons:
            current_X = neuron.predict_raw(current_X).reshape(-1, 1)
        return np.sign(current_X.ravel())

class NeuronPipeline:
    def __init__(self, neurons):
        self.neurons = neurons

    def fit(self, X, Y):
        current_X = X
        for neuron in self.neurons:
            # train this neuron
            neuron.fit(current_X, Y)

            # compute raw output (shape Nx1)
            current_X = neuron.predict_raw(current_X)
            current_X = np.clip(current_X, -10, 10)
            current_X = current_X.reshape(-1, 1)   # next neuron expects 1 feature!

        return self

    def predict(self, X):
        current_X = X
        for neuron in self.neurons:
            current_X = neuron.predict_raw(current_X)
            current_X = np.clip(current_X, -10, 10)
            current_X = current_X.reshape(-1, 1)

        return np.sign(current_X.ravel())



def random_pipeline(n_features, depth=3, eta=0.01):
    neurons = []
    current_features = n_features
    for _ in range(depth):
        neuron_cls = np.random.choice(NEURON_TYPES)
        neurons.append(NeuronWrapper(neuron_cls, current_features, eta))
        current_features = 1
    return NeuronPipeline(neurons)

# ----------- Types of Neurons ----------- #

class Perceptron(Neuron):
    def predict_raw(self, x):
        x = np.asarray(x)
        # If a single sample (1D), reshape to (1, n_features)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        # Check that number of features matches weight vector
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected input with {len(self.w)} features, got {x.shape[1]}")
        # Compute dot product, return 1D array of outputs
        return np.dot(x, self.w).ravel()

    def update_rule(self, x, y, y_hat):
        return self.eta * y * x  # standard perceptron update

class Adaline(Neuron):
    def predict_raw(self, x):
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected input with {len(self.w)} features, got {x.shape[1]}")
        return np.dot(x, self.w).ravel()

    def update_rule(self, x, y, y_hat):
        error = y - y_hat
        return self.eta * error * x

    def should_update(self, y, y_hat):
        return True  # Adaline always updates

class LogisticNeuron(Neuron):
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_raw(self, x):
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected input with {len(self.w)} features, got {x.shape[1]}")
        return self.sigmoid(np.dot(x, self.w)).ravel()

    def update_rule(self, x, y, y_hat):
        error = y - y_hat
        return self.eta * error * x

    def predict(self, x):
        return 1 if self.predict_raw(x) >= 0.5 else -1


#NEURON_TYPES = [Perceptron, Adaline, LogisticNeuron]
NEURON_TYPES = [Perceptron, Adaline]



def score(model, X, Y):
    preds = model.predict(X)
    return np.mean(preds == Y)

def search_best_model(X, Y, trials=20):
    best_score = -1
    best_model = None
    #n_features = X.shape[1]
    n_features = 2


    for _ in range(trials):
        if np.random.rand() < 0.5:
            model = random_ensemble(n_features, size=np.random.randint(2,5))
        else:
            model = random_pipeline(n_features, depth=np.random.randint(2,5))

        model.fit(X, Y)
        s = score(model, X, Y)

        if s > best_score:
            best_score = s
            best_model = model

    return best_model, best_score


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

    if isinstance(model, NeuronEnsemble):
        print(prefix + "Ensemble:")
        for i, neuron_wrapper in enumerate(model.neurons):
            name = neuron_wrapper.neuron.__class__.__name__
            print(prefix + f" ├── {name}")
        print()

    elif isinstance(model, NeuronPipeline):
        print(prefix + "Pipeline:")
        for i, neuron_wrapper in enumerate(model.neurons):
            name = neuron_wrapper.neuron.__class__.__name__
            print(prefix + f" ├── {name} → output dim = 1")
        print()

    else:
        print(prefix + f"Unknown model type: {type(model).__name__}")


def main():
    #X, Y = datagen.make_spiral()
    X, Y = datagen.make_wedges()
    #X, Y = datagen.make_blobs()
    #X, Y = datagen.make_moons() 

    '''
    # Example data
    X = np.array([
        [1, 1],
        [1, -1],
        [-1, 1],
        [-1, -1]
    ])
    Y = np.array([1, -1, -1, 1])
    '''

    # Visualize input data
    plot_data(X, Y, "Initial Training Data")

    print("Searching for best model...")
    model, best_score = search_best_model(X, Y, trials=30)

    print("\nBest score:", best_score)
    print("Best model type:", type(model).__name__)

    print("\nModel structure:")
    visualize_model(model)

    # If model is a pipeline, visualize only the last neuron’s boundary
    if isinstance(model, NeuronPipeline):
        final_neuron = model.neurons[-1]
        plot_decision_boundary(final_neuron, X, Y, "Final Pipeline Output Boundary")

    # If model is single-neuron ensemble members can be shown separately
    if isinstance(model, NeuronEnsemble):
        for i, nw in enumerate(model.neurons):
            plot_decision_boundary(nw, X, Y, f"Ensemble Member {i}")

    # Show training accuracy on the final neuron (example)
    if isinstance(model, NeuronPipeline):
        final = model.neurons[-1]
        acc = final.neuron.fit(X, Y)
        #plot_accuracy(acc, "Pipeline Final Neuron Accuracy")

    print("Done.")


# Entry point
if __name__ == "__main__":
    main()
