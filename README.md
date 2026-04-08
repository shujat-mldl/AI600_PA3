# Project Overview
This repository contains the implementation for Assignment 3 of AI600 Deep Learning. The project focuses on building Convolutional Neural Networks (CNNs) from scratch, investigating the vulnerabilities of modern architectures to spurious correlations (Shortcut Learning), and leveraging Transfer Learning. Finally, it explores model interpretability by using Gradient-weighted Class Activation Mapping (GradCAM) to visually diagnose network decision-making processes.

## The Datasets
This project leverages three distinct image datasets to evaluate different neural network behaviors:
* **Standard MNIST:** Grayscale 28x28 images of handwritten digits (0-9) used to establish a baseline CNN architecture.
* **Colored-MNIST (C-MNIST):** A modified dataset injecting spurious background color correlations. Provided as PyTorch `.pt` tensors and split into `train_biased`, `test_biased`, and `test_unbiased` sets.
* **STL-10:** A more complex dataset of 96x96 RGB images across 10 classes, utilized to evaluate the feature-extraction power of pre-trained models.

# Installation & Setup

## 1. Environment Configuration
The training code in this repository is optimized for execution on **Google Colab** to leverage free GPU acceleration (T4), which drastically reduces training time for the ResNet-18 fine-tuning. 

However, if you are running this locally on a Linux environment (like Fedora), it is highly recommended to use a virtual environment:

```bash
# Create the environment
python3 -m venv .venv

# Activate the environment
source .venv/bin/activate
```

## 2. Dependencies
If running locally without a dedicated NVIDIA GPU, install the CPU-only version of PyTorch. 

```bash
# Install core dependencies and CPU-only Torch
pip install matplotlib numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install GradCAM for visualization (Required for Colab as well)
pip install grad-cam
```
*(Note: If running on Google Colab, `torch` and `torchvision` are already pre-installed in the environment).*

🚀 Repository Structure
* `AI600_PA3.ipynb`: The primary Colab notebook containing the end-to-end PyTorch implementations, dataset loaders, and training loops.
* `cmnist.zip`: The zipped archive of the Colored-MNIST `.pt` dataset files.
* `Report/`: Contains the structured LaTeX source and the final PDF report detailing the mathematical proofs, analytical derivations, and visual findings.

# Key Implementation Details

## Task 1: Custom CNNs & Shortcut Learning
* **Architecture Constraints:** Designed a custom PyTorch CNN from scratch strictly adhering to a maximum of 3 Conv layers, 2 Linear layers, and under 50,000 total trainable parameters. 
* **Filter Visualization:** Extracted and visualized the learned 3x3 weight matrices from the first convolutional layer to demonstrate foundational edge and corner detection.
* **Shortcut Learning Analysis:** Trained the model on the Biased C-MNIST dataset and evaluated it against an Unbiased test set. Observed a massive >12% accuracy drop, proving the Adam optimizer's mathematical preference to greedily descend gradients related to uniform background colors rather than complex spatial shapes.

## Task 2: Transfer Learning & Interpretability
* **ResNet-18 Fine-tuning:** Loaded a pre-trained ResNet-18 model (ImageNet weights) via `torchvision`. Froze the entire massive convolutional backbone (`requires_grad = False`) to act as a structural regularizer and swapped the final fully connected layer to output 10 classes for STL-10. Achieved ~94% accuracy in just 5 epochs.
* **GradCAM Visualizations:** Unfroze the final convolutional block (`layer4[-1]`) and utilized the `pytorch-grad-cam` library to project gradients back onto the original images. 
    * *Correct Predictions:* Verified the network successfully focuses on primary semantic objects (e.g., a horse's torso, a monkey's face).
    * *Incorrect Predictions:* Visualized failures (e.g., misclassifying a resting deer as a cat) to diagnose that the model was occasionally tricked by highly localized features rather than background distractions.

## Author 
**Shujat Khan** - Roll No: 25280086  
MS-AI Candidate, LUMS
