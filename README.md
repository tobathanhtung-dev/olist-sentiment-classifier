# App de sentimento (Olist)

Modelo principal: BERTimbau com fine-tuning. Comparação: TF-IDF + Regressão Logística.

## 1. Gerar os modelos
Abra `exportar_modelo.ipynb` no Google Colab (GPU T4), execute tudo e baixe `modelo_streamlit.zip`.
Extraia o ZIP nesta pasta, substituindo o `requirements.txt`:

    app.py
    requirements.txt
    modelo/
      bertimbau/
      tfidf_logreg.joblib
      metadata.json

## 2. Rodar localmente
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Se a versão do Python local não tiver os pacotes nas versões fixadas, use a mesma versão do Python do Colab.

## 3. Hospedar (opcional)
Envie os pesos ao Hugging Face (seção 6 do notebook) e defina `HF_REPO=seu-usuario/olist-sentimento`
(e `HF_TOKEN`, se o repositório for privado) nas variáveis ou *secrets* do serviço. Não envie a pasta `modelo/` ao GitHub.
O modelo ocupa centenas de MB de memória; planos gratuitos podem não comportar.
