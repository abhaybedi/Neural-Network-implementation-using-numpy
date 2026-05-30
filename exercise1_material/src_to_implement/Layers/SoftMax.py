import numpy as np
from .Base import BaseLayer

class SoftMax(BaseLayer): #inherits from base layer
    def __init__(self):
        super().__init__() #This ensures the parent class is initialized properly.
        self.prediction = None

    def forward(self, input_tensor):
        # Shift input by subtracting the max for numerical stability 
        shifted_input = input_tensor - np.max(input_tensor, axis=1, keepdims=True) #Finds the maximum value in each row
        exp_tensor = np.exp(shifted_input)
        
        # Calculate probabilities
        self.prediction = exp_tensor / np.sum(exp_tensor, axis=1, keepdims=True)
        return self.prediction

    def backward(self, error_tensor):
        # E(n-1) = y_hat x (En - sum(E(n,j) * y_hat_j))
        error_sum = np.sum(error_tensor * self.prediction, axis=1, keepdims=True)
        return self.prediction * (error_tensor - error_sum)