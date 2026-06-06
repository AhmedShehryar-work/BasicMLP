# Simple Neural Network in C++ from scratch

This project is a from-scratch implementation of a feedforward neural network written entirely in C++. It is designed for educational purposes to demonstrate how neural networks work internally without relying on external machine learning libraries. The system includes a fully connected architecture, backpropagation, and momentum-based gradient descent. It is structured around a Neuron class, which represents individual processing units, a Layer type which is simply a vector of neurons, a Net class that manages the full network, and a Connection struct that stores weights and their delta updates for learning stability.

The network uses the hyperbolic tangent function (tanh) as its activation function, which maps inputs into a range between -1 and 1, helping the model learn non-linear relationships. Its derivative is computed as 1 minus the square of the neuron’s output, which is used during backpropagation to calculate gradients efficiently.

Training works in a standard loop: inputs are passed forward through each layer, each neuron computes a weighted sum and applies the activation function, then error is calculated using mean squared error between predicted outputs and target values. Backpropagation then computes gradients starting from the output layer and propagates them backward through hidden layers. Finally, weights are updated using learning rate (eta) and momentum (alpha), improving stability and convergence.

The model is trained on a simple binary dataset where it learns patterns such as mapping inputs like [0,1] or [1,0] to output 1, and [0,0] to output 0, effectively learning basic logical behavior. During training, the program prints each iteration showing inputs, target output, prediction, and error, allowing real-time observation of learning progress.

After training, the program enters an interactive mode where users can input custom values, receive predictions, and further train the network based on new examples. This makes it both a demonstration and a learning tool.

## Parameters

- Learning rate (eta): 1.5  
- Momentum (alpha): 0.5  

These values can be tuned to improve performance depending on the task.

## Notes

This is a lightweight CPU-based implementation intended for learning purposes. It does not use GPU acceleration or external libraries. The focus is on clarity and understanding of neural network fundamentals rather than performance.

## Possible Improvements

- Add ReLU, sigmoid, or softmax activation functions  
- Save and load trained models  
- Support dataset loading from CSV files  
- Add loss visualization over training  
- Improve performance with multithreading  
- Add GPU support using CUDA or OpenCL  

## Goal

To demonstrate how intelligence can emerge from simple weighted connections, iterative learning, and error correction in a neural network.