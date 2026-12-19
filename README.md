# CodeAlpha Handwritten Character Recognition

A handwritten digit recognition project built using **Python, PyTorch, and Convolutional Neural Networks (CNNs)**. The model is trained on the MNIST dataset and can recognize handwritten digits (0–9) from uploaded images or drawings through an interactive Streamlit application.

## Project Overview

This project demonstrates an end-to-end deep learning workflow, including:

- MNIST dataset loading and preprocessing.
- CNN model development using PyTorch.
- Model training with and without data augmentation.
- Model evaluation and error analysis.
- Image preprocessing for real-world handwritten inputs.
- An interactive Streamlit application for digit recognition.

## Technologies Used

- Python
- PyTorch and Torchvision
- NumPy
- Pillow
- Matplotlib
- Scikit-learn
- Streamlit
- Streamlit Drawable Canvas

## CNN Architecture

The project uses a Convolutional Neural Network designed for 28 × 28 grayscale images.

| Layer | Configuration |
|---|---|
| Input | 1 × 28 × 28 |
| Convolution 1 | 1 → 32 channels |
| ReLU + Max Pooling | 28 × 28 → 14 × 14 |
| Convolution 2 | 32 → 64 channels |
| ReLU + Max Pooling | 14 × 14 → 7 × 7 |
| Flatten | 64 × 7 × 7 = 3136 |
| Fully Connected 1 | 3136 → 128 |
| Fully Connected 2 | 128 → 10 classes |

**Total trainable parameters:** 421,642

The output represents ten classes corresponding to digits 0–9.

## Model Performance

The models were trained and evaluated using the MNIST dataset.

| Model | Test Accuracy |
|---|---:|
| Baseline CNN | 98.34% |
| CNN with Data Augmentation | 98.77% |

Data augmentation used random affine transformations, including rotation and translation, during training.

The augmented model achieved the better test accuracy.

## Experiments and Error Analysis

An additional experiment investigated geometric centering versus centre-of-mass centering.

The experiment evaluated both methods on the 10,000-image MNIST test dataset using the same trained augmented CNN.

| Metric | Geometric Centering | Centre-of-Mass Centering |
|---|---:|---:|
| Correct predictions | 9,877 | 9,870 |
| Incorrect predictions | 123 | 130 |
| Accuracy | 98.77% | 98.70% |
| Average confidence | 98.11% | 98.02% |

Although centre-of-mass centering improved the alignment of the digits, it did not improve classification accuracy in this experiment.

Geometric centering therefore remained the preferred method for this particular evaluation.

Additional analysis included:
- Comparing predictions across individual handwritten samples.
- Comparing confusion matrices.
- Examining predictions changed by centering.
- Visualizing examples where centering introduced classification errors.

## Streamlit Application

The project includes an interactive application with two input methods:

### 1. Upload Image
- Upload a handwritten digit image.
- Preview the uploaded image.
- Generate a prediction.

### 2. Draw Digit
- Draw a digit using the drawing canvas.
- Adjust the drawing stroke width.
- Generate a prediction.
- Reset the canvas when needed.

### Prediction Results
- Displays the predicted digit.
- Shows prediction confidence.
- Visualizes class probabilities for all ten digits.
- Provides exact probability percentages.

**Limitation:** The model is trained to classify digits from 0 to 9. It does not include a separate class for non-digit or unrelated images, so it may assign a digit prediction to an invalid input.

## Project Structure

```text
CodeAlpha_Handwritten-Character-Recognition/
│
├── app/
│   └── app.py
│
├── data/
│   └── .gitkeep
│
├── experiments/
│   ├── batch_compare_centering.py
│   ├── compare_centering.py
│   ├── mnist_centering_evaluation.py
│   ├── visualize_mnist_centering_errors.py
│   └── output/
│
├── models/
│   ├── cnn.py
│   └── .gitkeep
│
├── sample_images/
│
├── data_loader.py
├── data_loader_augmented.py
├── evaluate.py
├── evaluate_augmented.py
├── predict.py
├── preprocess_input.py
├── preprocess_mnist.py
├── test_model.py
├── train.py
├── train_augmented.py
├── verify_mnist.py
├── visualize_errors.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Tannu-345/CodeAlpha_Handwritten-Character-Recognition.git
cd CodeAlpha_Handwritten-Character-Recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train the augmented model

The trained model checkpoint is not included in the repository.

Generate it by running:

```bash
python train_augmented.py
```

This downloads the MNIST dataset if necessary, trains the CNN, and saves the augmented model checkpoint under:

```text
models/digit_cnn_augmented.pth
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app/app.py
```

Open the local URL displayed in your terminal to use the application.

## Dataset and Model Files

The project uses the MNIST handwritten digit dataset, which is downloaded through Torchvision when required.

The downloaded dataset and trained model checkpoints are excluded from GitHub to avoid committing large generated files.

The augmented model checkpoint must be generated locally before launching the Streamlit application.

## Results

The final augmented CNN achieved **98.77% test accuracy** on the MNIST test dataset.

This project provided practical experience with:
- Deep learning and CNN architecture.
- Data preprocessing and augmentation.
- Training, validation, and testing.
- Model evaluation and error analysis.
- Image inference and preprocessing.
- Building an interactive machine learning application.

---

**Project:** CodeAlpha Handwritten Character Recognition  
**Framework:** PyTorch  
**Dataset:** MNIST  
**Application:** Streamlit