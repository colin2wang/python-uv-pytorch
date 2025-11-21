# MNIST Classification with PyTorch

This project demonstrates how to train a neural network to classify handwritten digits from the MNIST dataset using PyTorch.

## Project Overview

The MNIST dataset is a classic in the machine learning community, consisting of 70,000 28x28 grayscale images of handwritten digits (0-9). This repository contains code to:

1. Load and preprocess the MNIST dataset
2. Define a convolutional neural network architecture
3. Train the model using PyTorch
4. Evaluate model performance
5. Make predictions on new data

## Prerequisites

- Python 3.8+
- PyTorch 1.8+
- NumPy
- Matplotlib (for visualization)
- TorchVision

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/mnist-pytorch.git
   cd mnist-pytorch
   ```

2. Set up a virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:
   - Windows: `.\.venv\Scripts\activate`
   - macOS/Linux: `source .venv/bin/activate`

4. Install the required packages:
   ```bash
   pip install torch torchvision numpy matplotlib
   ```

## Usage

### Training the Model

To train the model, run the training script:

```bash
python mnist_under_pytorch_train.py
```

You can customize the training parameters using command-line arguments:

- `--batch-size`: Input batch size for training (default: 64)
- `--test-batch-size`: Input batch size for testing (default: 1000)
- `--epochs`: Number of epochs to train (default: 10)
- `--lr`: Learning rate (default: 1.0)
- `--gamma`: Learning rate step gamma (default: 0.7)
- `--no-cuda`: Disables CUDA training
- `--dry-run`: Quick test run with only a single batch
- `--seed`: Random seed (default: 1)
- `--log-interval`: Batches between logging training status (default: 10)
- `--save-model`: Save the trained model

### Evaluating the Model

The training script includes evaluation on the test dataset after each epoch. The final model will achieve approximately 98-99% accuracy on the MNIST test set.

### Making Predictions

To use the trained model for predictions on new images, you can load the saved model state and preprocess your input images to match the MNIST format (28x28 grayscale).

## Model Architecture

The model uses a convolutional neural network (CNN) with the following architecture:

1. Convolutional layer 1: 1 input channel, 32 output channels, 3x3 kernel
2. Activation function: ReLU
3. Convolutional layer 2: 32 input channels, 64 output channels, 3x3 kernel
4. Activation function: ReLU
5. Max pooling layer: 2x2
6. Dropout layer: 0.25
7. Fully connected layer 1: 9216 input features, 128 output features
8. Activation function: ReLU
9. Dropout layer: 0.5
10. Fully connected layer 2: 128 input features, 10 output features (for 10 digit classes)
11. Log softmax activation

## Training Process

The model is trained using:
- Loss function: Negative log likelihood loss
- Optimizer: Adadelta
- Learning rate scheduler: StepLR with gamma=0.7
- Gradient clipping to prevent exploding gradients

## Results

After training, the model typically achieves:
- Training accuracy: >99%
- Test accuracy: ~98-99%

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- The PyTorch team for providing excellent documentation and tutorials
- The MNIST dataset creators
- All contributors to this project