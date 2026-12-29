"""
03_baselines.py — Referências (baselines) — experiência E1.
 
Três referências, avaliadas no conjunto de TESTE:
  * Regra 1: "formato https://www.dominio => legítimo"  (sem ML)
  * Regra 2: "URLSimilarityIndex = 100 => legítimo"      (sem ML)
  * Regressão logística em cada cenário (baseline de ML)
 
Para a regressão logística, o limiar de decisão é escolhido na VALIDAÇÃO
(máximo recall com taxa de falsos positivos ≤ 2%) e só depois é aplicado
ao teste, uma única vez.
 
Executar:
    python src/03_baselines.py
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
from config import CENARIOS, DADOS_PREPARADOS, PASTA_FIGURAS, PASTA_RESULTADOS
from metricas import calcular_metricas, desenhar_matriz, escolher_limiar
 
PASTA_RESULTADOS.mkdir(exist_ok=True)
PASTA_FIGURAS.mkdir(exist_ok=True)
 
df = pd.read_pickle(DADOS_PREPARADOS)
treino = df[df["conjunto"] == "treino"]
val = df[df["conjunto"] == "validacao"]
teste = df[df["conjunto"] == "teste"]
 
linhas = []
 
# ---------------- Regras simples (não aprendem nada) -------------------
regras = {
    "Regra formato https://www": (~teste["URL"].str.match(r"^https://www\.[^/]+/?$")).astype(int),
    "Regra URLSimilarityIndex=100": (teste["URLSimilarityIndex"] < 100).astype(int),
}
for nome, pred in regras.items():
    m = calcular_metricas(teste["y"], pred.values, limiar=0.5)
    linhas.append({"modelo": nome, "cenario": "—", "limiar": None, **m})
 
# ---------------- Regressão logística por cenário ----------------------
for cenario, colunas in CENARIOS.items():
    modelo = make_pipeline(StandardScaler(),
                           LogisticRegression(max_iter=2000))
    modelo.fit(treino[colunas], treino["y"])
 
    limiar = escolher_limiar(val["y"], modelo.predict_proba(val[colunas])[:, 1])
    prob_teste = modelo.predict_proba(teste[colunas])[:, 1]
    m = calcular_metricas(teste["y"], prob_teste, limiar)
    linhas.append({"modelo": "Regressão logística", "cenario": cenario,
                   "limiar": round(limiar, 4), **m})
    desenhar_matriz(m, f"Regressão logística — cenário {cenario}",
                    PASTA_FIGURAS / f"03_matriz_LR_{cenario}.png")
    print(f"Regressão logística, cenário {cenario:<3} feita")
 
res = pd.DataFrame(linhas)
res.to_csv(PASTA_RESULTADOS / "baselines.csv", index=False)
pd.set_option("display.width", 140)
print("\nResultados no conjunto de TESTE:")
print(res[["modelo", "cenario", "limiar", "precision", "recall", "f1",
           "roc_auc", "fpr"]].round(4).to_string(index=False))