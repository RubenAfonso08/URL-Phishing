"""
02_preparar.py — Preparação dos dados (CRISP-DM, fase 3).
 
O que faz:
  1) remove os URLs repetidos;
  2) cria o alvo y (1 = phishing, 0 = legítimo);
  3) calcula os atributos próprios (cenários A-R e A-H);
  4) divide os dados em treino (70%), validação (15%) e teste (15%);
  5) guarda tudo num único ficheiro em data/processed/.
 
Executar:
    python src/02_preparar.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split
 
from atributos import extrair_atributos
from config import DADOS_BRUTOS, DADOS_PREPARADOS, SEMENTE
 
# 1) Ler e remover duplicados ------------------------------------------
df = pd.read_csv(DADOS_BRUTOS, encoding="utf-8-sig")
antes = len(df)
df = df.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
print(f"Removidos {antes - len(df)} URLs repetidos -> {len(df):,} linhas")
 
# 2) Alvo: phishing passa a ser a classe positiva -----------------------
df["y"] = (df["label"] == 0).astype(int)
 
# 3) Atributos próprios (demora cerca de 1 minuto) ----------------------
print("A calcular atributos a partir do URL completo (A-R)...")
r = pd.DataFrame([extrair_atributos(u) for u in df["URL"]]).add_prefix("R_")
print("A calcular atributos só a partir do domínio (A-H)...")
h = pd.DataFrame([extrair_atributos(u, so_dominio=True) for u in df["URL"]]).add_prefix("H_")
df = pd.concat([df, r, h], axis=1)
 
# 4) Divisão estratificada 70 / 15 / 15 --------------------------------
idx = df.index
treino, resto = train_test_split(idx, test_size=0.30, stratify=df["y"],
                                 random_state=SEMENTE)
validacao, teste = train_test_split(resto, test_size=0.50,
                                    stratify=df.loc[resto, "y"],
                                    random_state=SEMENTE)
df["conjunto"] = "treino"
df.loc[validacao, "conjunto"] = "validacao"
df.loc[teste, "conjunto"] = "teste"
 
resumo = df.groupby("conjunto")["y"].agg(linhas="size", pct_phishing="mean")
resumo["pct_phishing"] = (resumo["pct_phishing"] * 100).round(1)
print("\nDivisão dos dados:")
print(resumo.loc[["treino", "validacao", "teste"]])
 
# 5) Guardar ------------------------------------------------------------
DADOS_PREPARADOS.parent.mkdir(parents=True, exist_ok=True)
df.to_pickle(DADOS_PREPARADOS)
print(f"\nGuardado em {DADOS_PREPARADOS}")