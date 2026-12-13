# MNIST Digit Recognition using Java and DL4J

## Project Overview

This project implements a handwritten digit recognition system using Java and DeepLearning4J (DL4J).

The application trains a neural network on the MNIST dataset, which contains handwritten digits from 0 to 9. It evaluates the trained network using a separate test dataset and reports the classification accuracy.

## Objectives

- Load the MNIST handwritten digit dataset.
- Build a neural network using DL4J.
- Train the network to recognize handwritten digits.
- Evaluate the model using unseen test images.
- Calculate and display test accuracy.

## Technologies Used

- Java
- DeepLearning4J (DL4J)
- ND4J
- Maven

## Neural Network Architecture

The project uses a fully connected neural network consisting of:

- Input layer: 784 neurons.
- First hidden layer: 128 neurons with ReLU activation.
- Second hidden layer: 64 neurons with ReLU activation.
- Output layer: 10 neurons with Softmax activation.

## Dataset

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9.

Each image has a resolution of 28 × 28 pixels, resulting in 784 input features.

## Project Structure

```text
MNIST-Digit-Recognition/
├── pom.xml
├── README.md
└── src/
    └── main/
        └── java/
            └── MNISTClassifier.java
```

## How to Run

### 1. Compile the project

```bash
mvn clean compile
```

### 2. Run the application

```bash
mvn exec:java -Dexec.mainClass="MNISTClassifier" -Dexec.classpathScope=runtime -Dexec.cleanupDaemonThreads=false
```

## Model Evaluation

The trained model is evaluated on the MNIST test dataset.

The application reports:

- Test accuracy.
- Precision.
- Recall.
- F1-score.
- Classification evaluation statistics.

## Conclusion

This project demonstrates how Java and DeepLearning4J can be used to build and train a neural network for handwritten digit recognition. It also demonstrates model evaluation using a separate test dataset.
