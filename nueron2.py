import numpy as np
import datagen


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

def random_pipeline(n_features, depth=3, eta=1.0):
    neurons = []
    current_features = n_features
    for _ in range(depth):
        neuron_cls = np.random.choice(NEURON_TYPES)
        neurons.append(NeuronWrapper(neuron_cls, current_features, eta))
        current_features = 1  # after first neuron, output is single feature
    return NeuronPipeline(neurons)

# ================= Example ================= #
if __name__ == "__main__":
    # XOR data
    X = np.array([
        [1, 1],
        [1, -1],
        [-1, 1],
        [-1, -1]
    ])
    Y = np.array([-1, 1, 1, -1])  # XOR pattern

    X, Y = datagen.make_blobs()

    # Create random pipeline
    pipeline = random_pipeline(n_features=2, depth=3, eta=0.1)
    pipeline.fit(X, Y, epochs=50)
    preds = pipeline.predict(X)

    print("Predictions:", preds)
    print("Targets:    ", Y)
