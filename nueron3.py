import numpy as np
import matplotlib.pyplot as plt
import datagen, visualize


# ================= Base Neuron ================= #
class Neuron:
    def __init__(self, n_features, eta=1.0):
        self.w = np.zeros(n_features)
        self.eta = eta

    def predict_raw(self, x):
        raise NotImplementedError

    def predict(self, x):
        return np.sign(self.predict_raw(x))

    def update_rule(self, x, y, y_hat):
        raise NotImplementedError

    def should_update(self, y, y_hat):
        return np.sign(y_hat) != y  # default Perceptron rule

    def fit(self, X, Y, epochs=20):
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        for _ in range(epochs):
            for x, y in zip(X, Y):
                y_hat = self.predict_raw(x)
                if self.should_update(y, y_hat):
                    self.w += self.update_rule(x, y, y_hat)
        return self

# ================= Subclasses ================= #
class Perceptron(Neuron):
    def predict_raw(self, x):
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected {len(self.w)} features, got {x.shape[1]}")
        return np.dot(x, self.w).ravel()

    def update_rule(self, x, y, y_hat):
        return self.eta * y * x

class Adaline(Neuron):
    def predict_raw(self, x):
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected {len(self.w)} features, got {x.shape[1]}")
        return np.dot(x, self.w).ravel()

    def update_rule(self, x, y, y_hat):
        error = y - y_hat
        return self.eta * error * x

    def should_update(self, y, y_hat):
        return True  # always update

class LogisticNeuron(Neuron):
    def sigmoid(self, z):
        z = np.clip(z, -10, 10)  # avoid overflow
        return 1 / (1 + np.exp(-z))

    def predict_raw(self, x):
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != len(self.w):
            raise ValueError(f"Expected {len(self.w)} features, got {x.shape[1]}")
        return self.sigmoid(np.dot(x, self.w)).ravel()

    def update_rule(self, x, y, y_hat):
        error = y - y_hat
        return self.eta * error * x

    def predict(self, x):
        return np.where(self.predict_raw(x) >= 0.5, 1, -1)

# ============ Wrapper for Random Initialization ============ #
NEURON_TYPES = [Perceptron, Adaline, LogisticNeuron]

class NeuronWrapper:
    def __init__(self, neuron_cls, n_features, eta=1.0):
        self.neuron = neuron_cls(n_features, eta)

    def fit(self, X, Y, epochs=20):
        self.neuron.fit(X, Y, epochs)
        return self

    def predict_raw(self, X):
        return self.neuron.predict_raw(X)

    def predict(self, X):
        return self.neuron.predict(X)

# ================= Pipeline ================= #
class NeuronPipeline:
    def __init__(self, neurons):
        self.neurons = neurons

    def fit(self, X, Y, epochs=20):
        current_X = X
        for neuron in self.neurons:
            neuron.fit(current_X, Y, epochs)
            # Prepare output for next neuron
            raw = neuron.predict_raw(current_X)
            raw = np.clip(raw, -10, 10)
            current_X = raw.reshape(-1, 1)
        return self

    def predict(self, X):
        current_X = X
        for neuron in self.neurons:
            raw = neuron.predict_raw(current_X)
            raw = np.clip(raw, -10, 10)
            current_X = raw.reshape(-1, 1)
        return np.sign(current_X.ravel())

def random_pipeline(n_features, depth=3, eta=0.01):
    neurons = []
    current_features = n_features
    for _ in range(depth):
        neuron_cls = np.random.choice(NEURON_TYPES)
        neurons.append(NeuronWrapper(neuron_cls, current_features, eta))
        current_features = 1  # after first neuron, output is single feature
    return NeuronPipeline(neurons)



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

# _________________ Visualization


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


NEURON_TYPES = [Perceptron, Adaline, LogisticNeuron]

def main():
    X, Y = datagen.make_spiral()
    #X, Y = datagen.make_wedges()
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
    visualize.plot_data(X, Y, "Initial Training Data")

    print("Searching for best model...")
    model, best_score = search_best_model(X, Y, trials=30)

    print("\nBest score:", best_score)
    print("Best model type:", type(model).__name__)

    print("\nModel structure:")
    visualize.visualize_model(model)

    # If model is a pipeline, visualize only the last neuron’s boundary
    if isinstance(model, NeuronPipeline):
        final_neuron = model.neurons[-1]
        visualize.plot_decision_boundary(final_neuron, X, Y, "Final Pipeline Output Boundary")

    # If model is single-neuron ensemble members can be shown separately
    if isinstance(model, NeuronEnsemble):
        for i, nw in enumerate(model.neurons):
            visualize.plot_decision_boundary(nw, X, Y, f"Ensemble Member {i}")

    # Show training accuracy on the final neuron (example)
    if isinstance(model, NeuronPipeline):
        final = model.neurons[-1]
        acc = final.neuron.fit(X, Y)
        visualize.plot_accuracy(acc, "Pipeline Final Neuron Accuracy")

    print("Done.")


# Entry point
if __name__ == "__main__":
    main()
