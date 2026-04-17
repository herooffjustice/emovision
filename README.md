# EmoVision

A CNN-based facial emotion classifier trained on FER-2013. Built this to understand how convolutional networks learn facial features and how Grad-CAM can be used to interpret what the model is actually looking at.

## What it does

Takes a 48x48 grayscale face image and classifies it into one of 7 emotions: angry, disgust, fear, happy, neutral, sad, surprise.

The interesting part was dealing with the class imbalance — "happy" has almost 8x more samples than "disgust", so I used class-weighted loss to stop the model from just predicting happy all the time.

Added Grad-CAM at the end to visualize which parts of the face the model focuses on per emotion. Turns out it looks at the mouth region for happy/sad and the eye region for fear/surprise, which makes intuitive sense.

## Dataset

FER-2013 from Kaggle — ~35k images across 7 emotion classes. The dataset is genuinely hard, human accuracy on it is only around 65%.

## Results

Got to 62.87% test accuracy with early stopping at epoch 45. Not far off human performance on this dataset.

![Grad-CAM Visualization](gradcam_visualization.png)
![Training Curves](training_curves.png)

## Stack

Python, TensorFlow 2.13, OpenCV, NumPy, Matplotlib, scikit-learn

## How to run

```bash
pip install tensorflow opencv-python matplotlib numpy scikit-learn seaborn
# Download FER-2013 from Kaggle, place train/test folders in archive/
jupyter notebook EmoVision.ipynb
```
