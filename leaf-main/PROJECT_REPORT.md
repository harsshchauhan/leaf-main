# Project Report

## Title

Leaf Disease Detection and Treatment Recommendation System Using CNN and Few-Shot Learning

## Objective

The aim of this project is to build an intelligent system that can identify plant leaf diseases from images and recommend treatment actions. The system uses deep learning for image classification and few-shot learning to improve performance when some disease classes have only a small number of training samples.

## Problem Statement

Plant diseases reduce crop quality and productivity. Manual inspection is time-consuming and may not be accurate in early stages. Farmers and agriculture students need a simple digital tool that can analyze leaf images and provide disease information with treatment suggestions.

## Proposed Solution

The project uses a CNN-based image classifier to learn disease patterns from a labeled dataset. A few-shot prototype module is added to represent each disease class using support embeddings. During prediction, the uploaded image is processed by both the CNN branch and the few-shot branch, and the outputs are blended to produce the final disease prediction.

## Main Modules

### 1. Data Preprocessing Module

- Reads leaf images from folder-based datasets
- Resizes images
- Applies augmentation for training
- Converts images into tensors

### 2. CNN Classification Module

- Extracts image features using convolution layers
- Learns discriminative disease patterns
- Produces class logits for all disease categories

### 3. Few-Shot Learning Module

- Builds support prototypes from a few examples per class
- Encodes the query image into embedding space
- Measures similarity between query and class prototypes

### 4. Fusion Module

- Combines CNN probability and prototype similarity
- Produces a final disease confidence score

### 5. Recommendation Module

- Maps the predicted disease to treatment suggestions
- Displays management and prevention advice

### 6. Web Application Module

- Lets the user upload a leaf image
- Shows the uploaded image
- Displays disease name, confidence, top predictions, and treatment advice

## Technology Stack

- Python
- PyTorch
- Torchvision
- Streamlit
- PIL
- NumPy

## Input

- Leaf image in JPG, JPEG, or PNG format

## Output

- Predicted disease class
- Confidence score
- Top candidate predictions
- Disease summary
- Treatment recommendations

## Methodology

1. Collect and organize the dataset into train and validation folders.
2. Train the CNN model on labeled leaf images.
3. Save the best model based on validation accuracy.
4. Build few-shot prototypes from support examples.
5. Save model weights, class names, metadata, and prototypes.
6. Use the Streamlit app to upload a new image and perform prediction.
7. Display recommendations for the predicted disease.

## Advantages

- Supports image-based disease detection
- Includes treatment recommendation
- Uses few-shot logic for low-sample classes
- User-friendly web interface
- Suitable for academic demonstration

## Limitations

- Recommendation data is rule-based and limited
- Accuracy depends on dataset quality
- Current CNN is lightweight and can be improved further
- Few-shot branch uses prototype inference and is not yet episodically trained

## Future Scope

- Use transfer learning with ResNet or EfficientNet
- Add more crop and disease classes
- Add multilingual support
- Add Grad-CAM visualization for explainability
- Deploy online for real-time farmer access

## Conclusion

This project demonstrates how deep learning and few-shot learning can be combined to create a practical plant leaf disease detection and treatment recommendation system. It offers both classification performance and a usable web interface, making it suitable for demonstration, learning, and further development.
