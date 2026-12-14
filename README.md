# Olist Sentiment Classifier

A web application for sentiment analysis of Brazilian Portuguese e-commerce reviews using Natural Language Processing (NLP) and Machine Learning.

The project uses the Brazilian E-Commerce Public Dataset by Olist to classify customer reviews into three sentiment categories:

- **Negative**
- **Neutral**
- **Positive**

**Live application:** [Open the Sentiment Classifier](https://olist-sentiment-classifier.streamlit.app/)

## Application

The application was developed with Streamlit and provides an interactive interface for analyzing individual customer reviews and processing multiple reviews through CSV files.

### Features

- Individual review sentiment classification.
- Comparison between two machine-learning models.
- Prediction probabilities for each sentiment category.
- LIME-based explanations of model predictions.
- Batch classification of reviews using CSV files.
- Downloadable classification results.

## Machine Learning Models

The project compares two approaches:

**1. BERTimbau (Fine-tuning)**

A Portuguese BERT model fine-tuned for three-class sentiment classification.

**2. TF-IDF + Logistic Regression**

A traditional machine-learning baseline using TF-IDF text representation and Logistic Regression.

## Notebooks

The repository includes two Jupyter notebooks:

| Notebook | Description |
|---|---|
| `Projeto_IA_Unidade3_Tema1_Olist.ipynb` | Main project notebook, containing the data preparation, experiments, model development, and evaluation. |
| `exportar_modelo.ipynb` | Notebook responsible for training and exporting the models and generating the artifacts required by the Streamlit application. |

## Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- BERTimbau
- LIME
- Streamlit

## Model Hosting and Deployment

The trained model artifacts are hosted on **Hugging Face**, keeping the large model files separate from the application source code.

The application source code is maintained on **GitHub** and deployed through **Streamlit Community Cloud**.

The application retrieves the trained models from Hugging Face when it starts.

## Running Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd olist-sentiment-classifier
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Configure the Hugging Face repository identifier:

```powershell
$env:HF_REPO="YOUR_HUGGING_FACE_USERNAME/olist-sentimento"
```

Run the application:

```bash
streamlit run app.py
```

## Dataset

The project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), which contains information about orders, products, customers, and customer reviews.

## Academic Context

This project was developed as part of an undergraduate Artificial Intelligence course, under the theme **Embeddings, Transformers, and Fine-Tuning**.
