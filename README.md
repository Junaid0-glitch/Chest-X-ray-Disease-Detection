# Chest X-ray Disease Detection

This project predicts whether a chest X-ray image is NORMAL or shows signs of PNEUMONIA using a deep learning model (MedicalCNN). It provides both a Jupyter Notebook for model training and a Streamlit app for interactive predictions.

## Features
- Train a CNN model on chest X-ray images
- Evaluate model performance (accuracy, confusion matrix, classification report)
- Save and load trained model weights
- Streamlit web app for image upload and disease prediction

## Files
- `Disease_Detection.ipynb`: Jupyter Notebook for data loading, training, and evaluation
- `app.py`: Streamlit app for interactive predictions
- `Disease_Detection_model.pth`: Trained model weights
- `requirements.txt`: Python dependencies

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app
```bash
streamlit run app.py
```

### 3. Train the model (optional)
Open `Disease_Detection.ipynb` in Jupyter and follow the steps to train and evaluate the model. The trained weights will be saved as `Disease_Detection_model.pth`.

## Usage
- Upload a chest X-ray image (JPG, JPEG, PNG) in the Streamlit app
- The app will predict NORMAL or PNEUMONIA and show confidence/probability chart

## Dataset
- [Chest X-ray Pneumonia Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## License
This project is for educational purposes.
# Junaid0-glitch-Chest-X-ray-Disease-Detection
