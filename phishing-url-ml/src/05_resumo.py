"""
05_resumo.py — Junta todos os resultados e verifica as hipóteses H1 a H4.
 
Executar (depois dos scripts 03 e 04):
    python src/05_resumo.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
 
from config import PASTA_FIGURAS, PASTA_RESULTADOS
 
base = pd.read_csv(PASTA_RESULTADOS / "baselines.csv")
rf = pd.read_csv(PASTA_RESULTADOS / "random_forest.csv")
colunas = ["modelo", "cenario", "limiar", "precision", "recall", "f1", "roc_auc", "fpr"]
tabela = pd.concat([base[colunas], rf[colunas]], ignore_index=True)
tabela.round(4).to_csv(PASTA_RESULTADOS / "resumo_resultados.csv", index=False)
print("TABELA-RESUMO (conjunto de teste)")
print(tabela.round(4).to_string(index=False))
 
f1_rf = rf.set_index("cenario")["f1"]
f1_lr = base[base["modelo"] == "Regressão logística"].set_index("cenario")["f1"]
 
def pp(x):                       # diferença em pontos percentuais
    return f"{x * 100:+.2f} p.p."
 
print("\nVERIFICAÇÃO DAS HIPÓTESES (F1-score)")
print(f"H1  RF vs. regressão logística, cenário A: {pp(f1_rf['A'] - f1_lr['A'])}"
      f"  (no cenário A-H: {pp(f1_rf['A-H'] - f1_lr['A-H'])})")
print(f"H2  C - A (efeito da página):              {pp(f1_rf['C'] - f1_rf['A'])}"
      f"  -> {'confirmada' if f1_rf['C'] - f1_rf['A'] < 0.10 else 'rejeitada'} (< 10 p.p.)")
print(f"H3  B - C (efeito dos derivados suspeitos): {pp(f1_rf['B'] - f1_rf['C'])}")
print(f"H4  A-R - A-H (efeito do formato do URL):   {pp(f1_rf['A-R'] - f1_rf['A-H'])}")
 
# Figura: F1 por cenário, Random Forest vs. regressão logística
ordem = ["A", "A-R", "A-H", "C", "B"]
fig, ax = plt.subplots(figsize=(7, 4))
largura = 0.38
x = range(len(ordem))
ax.bar([i - largura / 2 for i in x], f1_lr[ordem], largura,
       label="Regressão logística (baseline)", color="#9AA3C7")
ax.bar([i + largura / 2 for i in x], f1_rf[ordem], largura,
       label="Random Forest", color="#3B4A8C")
regra = base.loc[base["modelo"].str.startswith("Regra formato"), "f1"].iloc[0]
ax.axhline(regra, color="#E4572E", linestyle="--", linewidth=1.2,
           label=f"Regra simples sem ML (F1 = {regra:.3f})")
for i, c in enumerate(ordem):
    ax.text(i + largura / 2, f1_rf[c] + 0.01, f"{f1_rf[c]:.3f}", ha="center", fontsize=8)
ax.set_xticks(list(x), ordem)
ax.set_xlabel("Cenário")
ax.set_ylabel("F1-score (teste)")
ax.set_ylim(0.5, 1.05)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
ax.set_title("F1-score por cenário")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "05_f1_por_cenario.png", dpi=150)
plt.close(fig)
print("\nFigura guardada em figures/05_f1_por_cenario.png")