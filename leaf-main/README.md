# Leaf Disease Detection and Treatment Recommendation System

This is a complete college-project style implementation of a plant leaf disease detection system that combines:

- CNN-based deep learning for image classification
- few-shot learning using prototype embeddings
- treatment and prevention recommendation generation
- a Streamlit web app for image upload and result display

The system predicts the disease from a leaf image, shows confidence scores, and recommends actions for treatment and crop care.

## Features

- Train a CNN model on plant leaf datasets
- Use few-shot prototype matching for low-data support
- Blend CNN and few-shot predictions for final output
- Recommend disease management actions
- Run predictions from command line
- Test the model in a web app with image upload

## Project Structure

```text
ai_sem4/
|-- app.py
|-- leaf.py
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- leaf_disease/
    |-- __init__.py
    |-- config.py
    |-- data.py
    |-- engine.py
    |-- models.py
    `-- recommendations.py
```

## Dataset Structure

Arrange your dataset like this:

```text
dataset/
|-- train/
|   |-- Tomato___Late_blight/
|   |-- Tomato___Healthy/
|   |-- Potato___Early_blight/
|   `-- Apple___Apple_scab/
`-- val/
    |-- Tomato___Late_blight/
    |-- Tomato___Healthy/
    |-- Potato___Early_blight/
    `-- Apple___Apple_scab/
```

This folder structure works directly with `torchvision.datasets.ImageFolder`.

## Suggested Dataset

You can use the PlantVillage dataset or any leaf disease image dataset organized by disease class.

Common classes include:

- Tomato___Late_blight
- Tomato___Healthy
- Potato___Early_blight
- Potato___Late_blight
- Pepper__bell___Bacterial_spot
- Corn___Common_rust
- Grape___Black_rot
- Apple___Apple_scab

## Installation

Create a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python leaf.py train --data-dir dataset --epochs 10 --batch-size 16
```

Training saves these reusable files inside `artifacts/`:

- `cnn_model.pt`
- `class_names.json`
- `model_metadata.json`
- `few_shot_prototypes.pt`

These artifacts let the web app run without needing the training dataset at prediction time.

## Predict from Command Line

```bash
python leaf.py predict --image path/to/leaf.jpg --artifacts-dir artifacts
```

## Run the Web App

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

## Working Principle

### CNN branch

The CNN encoder and classifier learn disease patterns from labeled training images.

### Few-shot branch

After training, the system builds class prototypes from a few support samples per class. During inference, the query image embedding is compared with those prototypes.

### Final decision

The final disease prediction is a weighted blend of:

- CNN softmax probability
- few-shot prototype similarity score

### Recommendation engine

Once the class is predicted, the system fetches treatment and prevention advice from the recommendation module.

## Example Workflow

1. Prepare the dataset in `dataset/train` and `dataset/val`.
2. Train the model using `leaf.py`.
3. Start the Streamlit app using `app.py`.
4. Upload a leaf image.
5. View the disease name, confidence, top predictions, and treatment advice.

## Future Improvements

- replace the custom CNN with ResNet50 or EfficientNet
- train the few-shot branch with Siamese or Prototypical Networks
- add Grad-CAM visualization for explainability
- connect recommendations to a database or expert system
- deploy the app to Streamlit Cloud, Hugging Face Spaces, or Render
