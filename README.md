# Classificação de URLs de phishing — IA e Machine Learning (Tema 11)
 
Rúben Alves Afonso (a22605044) · Mestrado em Engenharia Informática · ISLA Gaia · 2026-2027
 
Compara modelos que usam **apenas o URL** com modelos que usam também **atributos da página**,
no conjunto PhiUSIIL, com controlo de atalhos e de fuga de informação. Modelo principal:
Random Forest. Baseline: regressão logística e duas regras simples sem ML.
 
## Requisitos
 
- Python 3.12 ou 3.13
- Bibliotecas em `requirements.txt`
 
## Instalação (Windows, PowerShell)
 
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
 
## Dados
 
Descarregar o PhiUSIIL em https://archive.ics.uci.edu/dataset/967 (licença CC BY 4.0)
e colocar o ficheiro em `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`.
 
## Execução (pela ordem, a partir da pasta raiz)
 
| Script | O que faz | Tempo aprox. |
|---|---|---|
| `python src/01_explorar.py` | Exploração dos dados e atalhos | < 10 s |
| `python src/02_preparar.py` | Remove duplicados, calcula atributos próprios, divide 70/15/15 | ~ 15 s |
| `python src/03_baselines.py` | Regras simples e regressão logística (E1) | < 10 s |
| `python src/04_random_forest.py` | Random Forest nos 5 cenários (E2–E5) | 2–5 min |
| `python src/05_resumo.py` | Tabela-resumo e verificação das hipóteses | < 5 s |
| `python src/06_prever.py "URL"` | Protótipo: classifica um URL | < 5 s |
 
## Cenários
 
| Cenário | Atributos |
|---|---|
| A | 19 atributos lexicais do URL (do conjunto) |
| A-R | os mesmos, recalculados pelo nosso extrator no URL completo |
| A-H | os mesmos, recalculados só a partir do nome de domínio |
| C | A + 28 atributos da página (47) |
| B | C + 3 derivados suspeitos (50) |
 
## Estrutura
 
```
data/raw/          dados originais (não versionados)
data/processed/    dados preparados (gerados pelo 02)
src/               código
results/           tabelas de resultados (CSV)
figures/           figuras (PNG)
models/            modelos treinados (gerados pelo 04)
```
 
## Referência dos dados
 
Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Conjunto de dados].
UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/967