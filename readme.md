# Real-Time Object Classification using CNN

## Objective

Build a CNN model to classify handwritten digits using the MNIST dataset and perform real-time prediction using a webcam.

## Dataset

* MNIST Dataset
* 60,000 training images
* 10,000 testing images
* Image size: 28×28 grayscale

## Technologies Used

* Python
* TensorFlow/Keras
* OpenCV
* NumPy
* Matplotlib
* Streamlit (Optional)

## Model Architecture

1. Conv2D (32 filters)
2. MaxPooling2D
3. Conv2D (64 filters)
4. MaxPooling2D
5. Flatten
6. Dense (128)
7. Dense (10 Softmax)

## Training Results

* Test Accuracy: ~98%–99%
* Loss Function: Categorical Crossentropy
* Optimizer: Adam

## Setup Instructions

Install dependencies:

pip install -r requirements.txt

Train the model:

python model.py

Run webcam inference:

python main.py

Run web application:

streamlit run app.py

## Results

Add screenshots of:

* Training accuracy graph
* Loss graph
* Webcam prediction window
* Streamlit interface

## Future Improvements

* Custom object dataset
* Mobile deployment
* Real-time detection of multiple objects
* Transfer learning using MobileNetV2
