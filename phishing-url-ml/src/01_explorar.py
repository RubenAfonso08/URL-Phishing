"""
01_explorar.py — Compreensão dos dados (CRISP-DM, fase 2).
 
Reproduz a Tabela 3 da proposta e gera duas figuras.
Executar a partir da pasta raiz do projeto:
    python src/01_explorar.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
 
from config import DADOS_BRUTOS, PASTA_FIGURAS, PASTA_RESULTADOS
 
PASTA_FIGURAS.mkdir(exist_ok=True)
PASTA_RESULTADOS.mkdir(exist_ok=True)
 
# 1) Ler os dados -------------------------------------------------------
df = pd.read_csv(DADOS_BRUTOS, encoding="utf-8-sig")
print(f"Linhas: {df.shape[0]:,} | Colunas: {df.shape[1]}")
print(f"Valores em falta: {df.isna().sum().sum()}")
 
# No ficheiro original: 1 = legítimo, 0 = phishing
df["classe"] = df["label"].map({1: "Legítimo", 0: "Phishing"})
print("\nDistribuição das classes:")
print(df["classe"].value_counts())
 
# 2) Duplicados e domínios repetidos -----------------------------------
print(f"\nURLs repetidos: {df['URL'].duplicated().sum()}")
dominios = df.groupby("Domain")["label"].agg(["size", "nunique"])
print(f"Domínios que aparecem mais de uma vez: {(dominios['size'] > 1).sum():,}")
print(f"Domínios com URLs das duas classes: {(dominios['nunique'] > 1).sum()}")
 
# 3) Os dois atalhos encontrados ---------------------------------------
formato = df["URL"].str.match(r"^https://www\.[^/]+/?$")
usi_100 = df["URLSimilarityIndex"] == 100
 
tabela = pd.DataFrame({
    "URL com HTTPS": df.groupby("classe")["IsHTTPS"].mean(),
    "Formato https://www.dominio": formato.groupby(df["classe"]).mean(),
    "URLSimilarityIndex = 100": usi_100.groupby(df["classe"]).mean(),
}).T * 100
print("\nPercentagem por classe (%):")
print(tabela.round(1))
tabela.round(2).to_csv(PASTA_RESULTADOS / "exploracao_atalhos.csv")
 
acerto_formato = (formato == (df["label"] == 1)).mean()
acerto_usi = (usi_100 == (df["label"] == 1)).mean()
print(f"\nAcerto da regra do formato: {acerto_formato:.2%}")
print(f"Acerto da regra URLSimilarityIndex = 100: {acerto_usi:.2%}")
 
# 4) Figuras ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.2))
df["classe"].value_counts().plot.bar(ax=ax, color=["#17A398", "#E4572E"])
ax.set_ylabel("Número de URLs")
ax.set_xlabel("")
ax.set_title("Distribuição das classes no PhiUSIIL")
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "01_classes.png", dpi=150)
plt.close(fig)
 
fig, ax = plt.subplots(figsize=(6.5, 3.4))
tabela.plot.barh(ax=ax, color=["#17A398", "#E4572E"])
ax.set_xlabel("% de URLs da classe")
ax.set_title("Características dos URLs por classe")
ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "01_atalhos.png", dpi=150)
plt.close(fig)
print("\nFiguras guardadas em figures/")