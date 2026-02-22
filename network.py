
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def cost_derivative(activation, y):
    return activation - y


class Network:
    def __init__(self, sizes):
        rng = np.random.default_rng();
        self.sizes = sizes
        self.num_layers = len(sizes)
        self.biases = [ rng.standard_normal((y, 1)) for y in sizes[1:] ]
        self.weights = [ rng.standard_normal((y, x)) for y, x in zip(sizes[1:], sizes[:-1]) ]


    def feedforward(self, a):
        for w, b in zip(self.weights, self.biases):
            a = sigmoid(np.dot(w, a) + b)
        return a


    def SGD(self, training_data, epochs, minibatch_size, eta, test_data=None):
        n = len(training_data)
        if (test_data): n_test = len(test_data)

        for j in range(epochs):
            np.random.shuffle(training_data)
            minibatches = [ training_data[k:k+minibatch_size] for k in range(0, n, minibatch_size) ]
            for minibatch in minibatches: self.update_minibatch(minibatch, eta)

            if test_data:   print(f"Epoch {j+1}: {self.evaluate(test_data)} / {n_test}")
            else:           print(f"Epocn {j+1} complete")


    def update_minibatch(self, minibatch, eta):
        nabla_b = [ np.zeros(b.shape) for b in self.biases ]
        nabla_w = [ np.zeros(w.shape) for w in self.weights ]

        for x, y in minibatch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [ nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b) ]
            nabla_w = [ nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w) ]

        self.biases = [ b - (eta/len(minibatch)) * nb for b, nb in zip(self.biases, nabla_b) ]
        self.weights = [ w - (eta/len(minibatch)) * nw for w, nw in zip(self.weights, nabla_w) ]

    
    def backprop(self, x, y):
        nabla_b = [ np.zeros(b.shape) for b in self.biases ]
        nabla_w = [ np.zeros(w.shape) for w in self.weights ]

        activation = x
        activations = [activation]
        zs = []

        for w, b in zip(self.weights, self.biases):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)

        delta = cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())

        for l in range(2, self.num_layers):
            delta = np.dot(self.weights[1-l].transpose(), delta) * sigmoid_prime(zs[-l])
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-1-l].transpose())

        return nabla_b, nabla_w


    def evaluate(self, test_data):
        test_results = [ (np.argmax(self.feedforward(x)), y) for x, y in test_data ]
        return sum(int(x==y) for x, y in test_results)
    



   


















