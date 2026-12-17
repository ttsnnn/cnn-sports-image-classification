# Sports Image Classification with CNNs and Transfer Learning

## Overview

This project focuses on image classification using Convolutional Neural Networks (CNNs) built with TensorFlow and Keras.

The task is to classify sports images into five categories selected from the **100 Sports Image Classification** dataset. Several CNN architectures and training configurations are tested, followed by transfer learning with a pre-trained MobileNetV2 model.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pandas
- KaggleHub

## Dataset

The project uses a subset of the [100 Sports Image Classification dataset](https://www.kaggle.com/datasets/gpiosenka/sports-classificatio) available on Kaggle.

Five classes were selected:

- Air Hockey
- Ampute Football
- Archery
- Arm Wrestling
- Axe Throwing

The original training data is split into training and validation subsets using an 80/20 ratio. The original validation and test images are combined into a separate evaluation dataset.

Images are resized to the selected input dimensions (64×64, 128×128, or 224×224), depending on the experiment. The batch size is 32.

## Features

- Image loading and preprocessing with TensorFlow
- Training and validation dataset preparation
- Custom CNN architecture implementation
- Experiments with convolutional filters and kernel sizes
- Dropout and Global Average Pooling experiments
- Image resolution comparison
- Data augmentation using random flipping, rotation, and zoom
- Transfer learning with pre-trained MobileNetV2
- Fine-tuning of the last 30 MobileNetV2 layers
- Training history visualization and model evaluation

## Experiments

### 1. Custom CNN Architecture

A baseline CNN was built using three convolutional blocks with Conv2D and MaxPooling2D layers, followed by Flatten and Dense layers.

The following modifications were explored:

- Adding Dropout (0.5) to reduce overfitting.
- Replacing Flatten with GlobalAveragePooling2D.
- Increasing the number of convolutional filters from 16/32/64 to 32/64/128.
- Increasing convolution kernel sizes from 3×3 to 5×5.
- Comparing image resolutions of 64×64, 128×128, and 224×224.
- Applying data augmentation with RandomFlip, RandomRotation, and RandomZoom.
- Comparing training durations of 20 and 50 epochs.
- Testing stronger augmentation settings.

### 2. Transfer Learning

MobileNetV2 pre-trained on ImageNet was used as a feature extractor.

The original model weights were initially frozen, and a new classification head was trained for the five sports categories.

### 3. Fine-tuning

The last 30 layers of MobileNetV2 were unfrozen and fine-tuned using a lower learning rate of 1e-5.

## Results and Observations

### Custom CNN Experiments

| Experiment | Best validation accuracy | Minimum validation loss |
|---|---:|---:|
| Baseline CNN | 77.88% | 0.8373 |
| CNN + Dropout | 74.34% | 0.7599 |
| Global Average Pooling | 54.87% | 1.0349 |
| Global Average Pooling (60 epochs) | 69.91% | 0.8083 |
| Increased filters (32/64/128) | 82.30% | 0.4856 |
| 5×5 convolution kernels | 74.34% | 0.7253 |
| 224×224 input images | 79.65% | 0.6292 |
| 64×64 input images | 82.30% | 0.5706 |
| Data augmentation (20 epochs) | 78.76% | 0.6818 |
| Data augmentation (50 epochs) | 83.19% | 0.6188 |
| No augmentation (50 epochs) | 82.30% | 0.5841 |
| Stronger data augmentation | 79.65% | 0.6028 |

Increasing the number of convolutional filters improved the custom CNN's validation accuracy. Data augmentation also helped maintain performance during longer training, although stronger augmentation did not produce better results.

### Transfer Learning Results

| Model | Best validation accuracy | Minimum validation loss |
|---|---:|---:|
| MobileNetV2 (frozen base model) | 98.83% | 0.0718 |
| MobileNetV2 (fine-tuned) | 98.23% | 0.0718 |

The pre-trained MobileNetV2 significantly outperformed the custom CNN architectures. Fine-tuning did not improve validation accuracy further, but the model was also evaluated on the separate evaluation dataset.

**Reported final test accuracy: 100%.**

## Conclusion

The experiments demonstrate the difference between training a CNN from scratch and using a pre-trained image classification model.

The custom CNN achieved its best validation accuracy of 83.19% with data augmentation and 50 training epochs. Transfer learning with MobileNetV2 achieved substantially higher validation accuracy, reaching 98.83% before fine-tuning.

The final fine-tuned model achieved a reported test accuracy of 100% on the selected five-class dataset.

## Running the Project

The notebook was developed in Google Colab.

1. Clone the repository:

   ```bash
   git clone https://github.com/ttsnnn/cnn-sports-image-classification.git
   cd cnn-sports-image-classification
   ```

2. Install the required dependencies:

   ```bash
   pip install tensorflow numpy matplotlib pandas kagglehub
   ```

3. Open the notebook in Google Colab or a local Jupyter environment.

4. Download the dataset through KaggleHub and run the notebook cells in order.

## Academic Context

This project was completed as part of a university laboratory assignment on deep learning and convolutional neural networks.
