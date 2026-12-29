"""
metricas.py — Funções de avaliação usadas por todos os modelos.
 
  escolher_limiar(...)  -> escolhe o limiar de decisão no conjunto de VALIDAÇÃO
  calcular_metricas(...) -> calcula as métricas da Tabela 4 da proposta
  desenhar_matriz(...)  -> guarda a matriz de confusão como imagem
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # permite gravar figuras sem abrir janelas
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
 
from config import FPR_MAXIMO
 
 
def escolher_limiar(y_val, prob_val, fpr_maximo=FPR_MAXIMO):
    """
    Escolhe o limiar que dá o MAIOR recall possível sem ultrapassar a
    taxa de falsos positivos máxima (2%). Usa apenas a validação.
    """
    fpr, tpr, limiares = roc_curve(y_val, prob_val)
    validos = np.where(fpr <= fpr_maximo)[0]
    melhor = validos[np.argmax(tpr[validos])]
    limiar = float(min(limiares[melhor], 1.0))   # roc_curve pode devolver 'inf'
    return limiar
 
 
def calcular_metricas(y, prob, limiar):
    """Métricas no conjunto indicado, com a classe positiva = phishing (1)."""
    pred = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "fpr": fp / (fp + tn),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
 
 
def desenhar_matriz(m, titulo, caminho):
    """Guarda a matriz de confusão (valores absolutos) num ficheiro PNG."""
    matriz = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matriz, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matriz[i, j]:,}".replace(",", " "), ha="center",
                    va="center", fontsize=12,
                    color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Legítimo", "Phishing"])
    ax.set_yticks([0, 1], ["Legítimo", "Phishing"])
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)