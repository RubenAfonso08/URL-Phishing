"""
06_prever.py — Protótipo inicial: classifica um URL introduzido pelo utilizador.
 
Usa os dois modelos que só precisam do texto do URL:
  * A-R — atributos calculados a partir do URL completo
  * A-H — atributos calculados só a partir do nome de domínio
 
Exemplos:
    python src/06_prever.py "https://github.com/scikit-learn/scikit-learn/issues"
    python src/06_prever.py            (pede o URL no terminal)
"""
import sys
 
import joblib
import pandas as pd
 
from atributos import extrair_atributos, obter_dominio
from config import PASTA_MODELOS
 
MODELOS = {
    "A-R (URL completo)": ("rf_A-R.joblib", False, "R_"),
    "A-H (só domínio)":   ("rf_A-H.joblib", True, "H_"),
}
 
 
def classificar(url: str):
    print(f"\nURL: {url}")
    print(f"Domínio: {obter_dominio(url)}")
    for nome, (ficheiro, so_dominio, prefixo) in MODELOS.items():
        pacote = joblib.load(PASTA_MODELOS / ficheiro)
        modelo, colunas, limiar = pacote["modelo"], pacote["colunas"], pacote["limiar"]
 
        valores = extrair_atributos(url, so_dominio=so_dominio)
        x = pd.DataFrame([valores]).add_prefix(prefixo)[colunas]
        prob = modelo.predict_proba(x)[0, 1]
        decisao = "PHISHING" if prob >= limiar else "legítimo"
 
        # Os 3 atributos mais importantes do modelo e o valor deste URL
        imp = pd.Series(modelo.feature_importances_, index=colunas).nlargest(3)
        fatores = ", ".join(f"{c[len(prefixo):]}={x.iloc[0][c]:.2f}" for c in imp.index)
 
        print(f"  Modelo {nome:<19} prob. phishing = {prob:6.1%}"
              f"  (limiar {limiar:.2f})  ->  {decisao}")
        print(f"      principais fatores do modelo: {fatores}")
 
 
if __name__ == "__main__":
    urls = sys.argv[1:] or [input("Introduza um URL: ")]
    for u in urls:
        classificar(u)