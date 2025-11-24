import numpy as np
from .layer import Layer

class Linear(Layer):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # He initialization
        self.params["W"] = np.random.randn(input_dim, output_dim) * np.sqrt(2. / input_dim)
        self.params["b"] = np.zeros(output_dim)
        self.grads["W"] = np.zeros((input_dim, output_dim))
        self.grads["b"] = np.zeros(output_dim)
        self.inputs = None

    def forward(self, inputs):
        self.inputs = inputs
        return inputs @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        # grad is dL/dY
        # dL/dW = X^T * dL/dY
        # dL/db = sum(dL/dY, axis=0)
        # dL/dX = dL/dY * W^T
        
        self.grads["W"] = self.inputs.T @ grad
        self.grads["b"] = np.sum(grad, axis=0)
        return grad @ self.params["W"].T
