"""App Streamlit: análise de sentimento em avaliações da Olist."""
import json
import os
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negativo", "neutro", "positivo"]
ICONES = {"negativo": "🔴", "neutro": "🟡", "positivo": "🟢"}
BERT = "BERTimbau (fine-tuning)"
TFIDF = "TF-IDF + Regressão Logística"

st.set_page_config(page_title="Sentimento Olist", page_icon="🛒")


def limpar(texto):
    """Mesma normalização usada no treino."""
    return re.sub(r"\s+", " ", str(texto)).strip()


def pasta_modelo():
    """Pasta local com os artefatos, ou download de um repositório do Hugging Face."""
    repo = os.environ.get("HF_REPO")
    if repo:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo, token=os.environ.get("HF_TOKEN")))
    return Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "modelo"))


@st.cache_resource(show_spinner="Carregando modelos...")
def carregar():
    pasta = pasta_modelo()
    meta = json.loads((pasta / "metadata.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(pasta / "bertimbau")
    bert = AutoModelForSequenceClassification.from_pretrained(pasta / "bertimbau").float().eval()
    tfidf = joblib.load(pasta / "tfidf_logreg.joblib")
    return meta, tok, bert, tfidf


def proba_bert(textos, lote=32):
    saidas = []
    textos = [limpar(t) for t in textos]
    for i in range(0, len(textos), lote):
        b = tok(textos[i:i + lote], padding=True, truncation=True,
                max_length=meta["max_len"], return_tensors="pt")
        with torch.no_grad():
            saidas.append(torch.softmax(bert(**b).logits, dim=-1))
    return torch.cat(saidas).numpy()


def proba_tfidf(textos):
    return tfidf.predict_proba([limpar(t) for t in textos])


try:
    meta, tok, bert, tfidf = carregar()
except Exception as erro:
    st.error(f"Não foi possível carregar os modelos: {erro}")
    st.info("Gere a pasta `modelo/` com o notebook `exportar_modelo.ipynb` e coloque-a ao lado do app.py.")
    st.stop()

FUNCOES = {BERT: proba_bert, TFIDF: proba_tfidf}

st.title("🛒 Sentimento em avaliações de e-commerce")
st.caption("Classifica comentários em português como negativo, neutro ou positivo (base pública da Olist).")

aba_um, aba_lote, aba_sobre = st.tabs(["Um comentário", "Vários (CSV)", "Sobre os modelos"])

with aba_um:
    exemplos = ["O produto chegou rasgado",
                "Demorou um pouco, mas a compra foi tranquila e o produto entregue no prazo.",
                "Na foto o cabo está com os conectores instalados mas vieram faltando.",
                "Excelente produto, recomendo a todos"]
    escolha = st.selectbox("Exemplos", ["(escrever meu próprio texto)"] + exemplos)
    texto = st.text_area("Comentário", value="" if escolha.startswith("(") else escolha)
    explicar = st.checkbox("Explicar a previsão com LIME (mais lento)")

    if st.button("Analisar", type="primary"):
        if len(limpar(texto)) < 5:
            st.warning("Escreva pelo menos 5 caracteres, como nos dados de treino.")
        else:
            previsoes = {}
            for coluna, (nome, fn) in zip(st.columns(2), FUNCOES.items()):
                p = fn([texto])[0]
                k = int(p.argmax())
                previsoes[nome] = k
                with coluna:
                    st.subheader(nome)
                    st.markdown(f"### {ICONES[LABELS[k]]} {LABELS[k].capitalize()}")
                    for rotulo, valor in zip(LABELS, p):
                        st.progress(float(valor), text=f"{rotulo}: {valor:.1%}")
            if len(set(previsoes.values())) > 1:
                st.info("Os dois modelos discordam neste comentário.")
            if explicar:
                st.subheader("Palavras que mais pesaram (LIME)")
                st.caption("Peso positivo favorece a classe prevista; negativo vai contra ela.")
                explainer = LimeTextExplainer(class_names=LABELS, random_state=42)
                for nome, fn in FUNCOES.items():
                    k = previsoes[nome]
                    with st.spinner(f"Explicando {nome}..."):
                        exp = explainer.explain_instance(
                            limpar(texto), fn, num_features=8, num_samples=300, labels=[k])
                    pesos = pd.DataFrame(exp.as_list(label=k), columns=["palavra", "peso"])
                    pesos["palavra"] = pesos["palavra"].astype(str)
                    st.markdown(f"**{nome}**, classe {LABELS[k]}")
                    st.bar_chart(pesos, x="palavra", y="peso", horizontal=True)

with aba_lote:
    arquivo = st.file_uploader("Envie um CSV com uma coluna de comentários", type="csv")
    if arquivo:
        try:
            dados = pd.read_csv(arquivo)
        except Exception as erro:
            st.error(f"Não consegui ler o CSV: {erro}")
            st.stop()
        coluna = st.selectbox("Coluna com o texto", dados.columns)
        modelo = st.radio("Modelo", list(FUNCOES), horizontal=True)
        limite = 2000
        if st.button("Classificar arquivo"):
            validos = dados.dropna(subset=[coluna])
            validos = validos[validos[coluna].map(lambda t: len(limpar(t)) >= 5)].head(limite).copy()
            if validos.empty:
                st.warning("Nenhum comentário válido nessa coluna.")
            else:
                with st.spinner(f"Classificando {len(validos)} comentários..."):
                    p = FUNCOES[modelo](validos[coluna].tolist())
                validos["sentimento"] = [LABELS[i] for i in p.argmax(axis=1)]
                validos["confianca"] = p.max(axis=1).round(3)
                st.caption(f"{len(validos)} comentários classificados (máximo de {limite}).")
                st.bar_chart(validos["sentimento"].value_counts().reindex(LABELS, fill_value=0))
                st.dataframe(validos)
                st.download_button("Baixar resultado", validos.to_csv(index=False).encode("utf-8"),
                                   "sentimentos.csv", "text/csv")

with aba_sobre:
    st.subheader("Desempenho no conjunto de teste")
    st.dataframe(pd.DataFrame(meta["metricas"]).T)
    st.subheader("Arquitetura e parâmetros")
    st.json({"arquitetura": meta["arquitetura"], "treinamento": meta["treinamento"]})
    st.warning("Limitação: a classe neutra é a mais difícil e a que mais gera erros. "
               "As probabilidades não foram calibradas.")
