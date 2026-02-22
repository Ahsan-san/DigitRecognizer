import numpy as np



def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1.0 - s)


class QuadraticCost:
    @staticmethod
    def fn(x, y):
        return 0.5 * np.linalg.norm(y-x)**2

    @staticmethod
    def delta(x, y, z):
        return (x - y) * sigmoid_prime(z)


class CrossEntropyCost:
    @staticmethod
    def fn(x, y):
        np.clip(x, 1e-9, 1-1e-9)
        return np.sum(-y*np.log(x) - (1-y)*np.log(1-x))
    @staticmethod
    def delta(x, y, z):
        return x - y



class Network:
    def __init__(self, sizes, cost=QuadraticCost):
        self.sizes = sizes
        self.num_layers = len(sizes)
        self.biases = [ np.random.randn(y, 1) for y in sizes[1:] ]
        self.weights = [ np.random.randn(y, x) / np.sqrt(x) for y, x in zip(sizes[1:], sizes[:-1]) ]
        self.cost = cost;


    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a


   


    def update_minibatch(self, minibatch, eta, lmbda, n):
        nabla_b = [ np.zeros(b.shape) for b in self.biases ]
        nabla_w = [ np.zeros(w.shape) for w in self.weights ]

        for x, y in minibatch: 
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [ nb+dnb for nb, dnb in zip(nabla_b, delta_nabla_b) ]
            nabla_w = [ nw+dnw for nw,dnw in zip(nabla_w, delta_nabla_w) ]

        self.biases = [ b - (eta/len(minibatch)) * nb  for b, nb in zip(self.biases, nabla_b) ]
        self.weights = [w * (1 - eta*(lmbda/n)) - (eta/len(minibatch)) * nw  for w, nw in zip(self.weights, nabla_w) ]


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

        delta = self.cost.delta(activations[-1], y, zs[-1])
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



        
