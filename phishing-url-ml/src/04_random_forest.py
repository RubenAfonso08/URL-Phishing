"""
04_random_forest.py — Random Forest nos cinco cenários — experiências E2 a E5.
 
Para cada cenário:
  1) afina os hiperparâmetros com validação cruzada de 5 partições
     numa amostra de 40 000 linhas do TREINO (para ser rápido);
  2) treina o melhor modelo em todo o TREINO;
  3) escolhe o limiar na VALIDAÇÃO (máximo recall com ≤ 2% de falsos positivos);
  4) avalia uma única vez no TESTE;
  5) guarda métricas, matriz de confusão, importância dos atributos e o modelo.
 
Executar (demora alguns minutos):
    python src/04_random_forest.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
 
from config import (CENARIOS, DADOS_PREPARADOS, PASTA_FIGURAS, PASTA_MODELOS,
                    PASTA_RESULTADOS, RECALL_MINIMO, SEMENTE)
from metricas import calcular_metricas, desenhar_matriz, escolher_limiar
 
for pasta in (PASTA_RESULTADOS, PASTA_FIGURAS, PASTA_MODELOS):
    pasta.mkdir(exist_ok=True)
 
df = pd.read_pickle(DADOS_PREPARADOS)
treino = df[df["conjunto"] == "treino"]
val = df[df["conjunto"] == "validacao"]
teste = df[df["conjunto"] == "teste"]
amostra = treino.sample(n=40_000, random_state=SEMENTE)   # para afinar
 
# Grelha pequena de hiperparâmetros (4 combinações)
GRELHA = {
    "max_depth": [None, 20],
    "min_samples_leaf": [1, 3],
}
 
linhas = []
for cenario, colunas in CENARIOS.items():
    print(f"\n=== Cenário {cenario} ({len(colunas)} atributos) ===")
 
    # 1) Afinação com validação cruzada
    procura = GridSearchCV(
        RandomForestClassifier(n_estimators=200, max_features="sqrt",
                               random_state=SEMENTE, n_jobs=-1),
        GRELHA, scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE),
    )
    procura.fit(amostra[colunas], amostra["y"])
    print("Melhores hiperparâmetros:", procura.best_params_,
          f"| F1 médio na CV: {procura.best_score_:.4f}")
 
    # 2) Treino final em todo o treino
    modelo = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                    random_state=SEMENTE, n_jobs=-1,
                                    **procura.best_params_)
    modelo.fit(treino[colunas], treino["y"])
 
    # 3) Limiar escolhido na validação
    limiar = escolher_limiar(val["y"], modelo.predict_proba(val[colunas])[:, 1])
 
    # 4) Avaliação no teste
    prob_teste = modelo.predict_proba(teste[colunas])[:, 1]
    m = calcular_metricas(teste["y"], prob_teste, limiar)
    m["cumpre_OE4"] = bool(m["recall"] >= RECALL_MINIMO and m["fpr"] <= 0.02)
    linhas.append({"modelo": "Random Forest", "cenario": cenario,
                   "limiar": round(limiar, 4), **procura.best_params_, **m})
    print(f"Limiar: {limiar:.3f} | F1: {m['f1']:.4f} | Recall: {m['recall']:.4f}"
          f" | FPR: {m['fpr']:.4f} | Cumpre OE4: {m['cumpre_OE4']}")
 
    # 5) Guardar figuras e modelo
    desenhar_matriz(m, f"Random Forest — cenário {cenario}",
                    PASTA_FIGURAS / f"04_matriz_RF_{cenario}.png")
    imp = pd.Series(modelo.feature_importances_, index=colunas).nlargest(10)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    imp.sort_values().plot.barh(ax=ax, color="#3B4A8C")
    ax.set_title(f"Random Forest — 10 atributos mais importantes ({cenario})", fontsize=10)
    ax.set_xlabel("Importância (redução média de impureza)")
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / f"04_importancia_{cenario}.png", dpi=150)
    plt.close(fig)
    imp.round(4).to_csv(PASTA_RESULTADOS / f"importancia_{cenario}.csv")
    joblib.dump({"modelo": modelo, "colunas": colunas, "limiar": limiar},
                PASTA_MODELOS / f"rf_{cenario}.joblib", compress=3)
 
res = pd.DataFrame(linhas)
res.to_csv(PASTA_RESULTADOS / "random_forest.csv", index=False)
print("\nResultados no conjunto de TESTE:")
print(res[["cenario", "limiar", "precision", "recall", "f1", "roc_auc", "fpr",
           "cumpre_OE4"]].round(4).to_string(index=False))