# Olist Sentiment Classifier

A Streamlit application for classifying Brazilian Portuguese e-commerce reviews into three sentiment categories: negative, neutral, and positive.

**Live application:** [Open the Image Classifier](https://olist-sentiment-classifier.streamlit.app/)

## Models

This project compares two machine-learning approaches:

- **BERTimbau:** A Portuguese BERT model fine-tuned for sentiment classification.
- **TF-IDF + Logistic Regression:** A traditional machine-learning baseline.

## Features

- Single-review sentiment classification.
- Comparison between both models.
- Prediction probabilities.
- LIME-based prediction explanations.
- Batch classification using CSV files.
- Downloadable classification results.

## Technologies

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- LIME

## Model Hosting

The trained models are hosted separately on Hugging Face.

## Running Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Configure the Hugging Face repository identifier using the `HF_REPO` environment variable.

Then run:

```bash
streamlit run app.py
```

## Dataset

The project uses the Brazilian E-Commerce Public Dataset by Olist.

## Academic Project

Developed as part of an introductory Artificial Intelligence course.
