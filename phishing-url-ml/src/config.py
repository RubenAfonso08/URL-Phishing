"""
config.py — Configuração central do projeto.
 
Todos os outros scripts importam daqui os caminhos, a semente aleatória
e as listas de atributos de cada cenário. Assim, se for preciso mudar
alguma coisa, muda-se num só sítio.
"""
from pathlib import Path
 
# ------------------------------------------------------------------
# Caminhos (relativos à pasta raiz do projeto)
# ------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
DADOS_BRUTOS = RAIZ / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
DADOS_PREPARADOS = RAIZ / "data" / "processed" / "dados_preparados.pkl"
PASTA_RESULTADOS = RAIZ / "results"
PASTA_FIGURAS = RAIZ / "figures"
PASTA_MODELOS = RAIZ / "models"
 
# Semente aleatória: garante que os resultados são sempre os mesmos
SEMENTE = 42
 
# Critérios do OE4 (usados para escolher o limiar de decisão)
FPR_MAXIMO = 0.02      # taxa de falsos positivos ≤ 2%
RECALL_MINIMO = 0.95   # recall da classe phishing ≥ 95%
 
# ------------------------------------------------------------------
# Grupos de atributos do PhiUSIIL (Tabela 2 da proposta)
# ------------------------------------------------------------------
# 19 atributos lexicais do URL
LEXICAIS = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
    "CharContinuationRate",
]
 
# 3 atributos derivados suspeitos (cálculo não documentado)
SUSPEITOS = ["URLSimilarityIndex", "URLCharProb", "TLDLegitimateProb"]
 
# 28 atributos do conteúdo da página
CONTEUDO = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]
 
# Atributos que nós próprios calculamos a partir do texto (ver atributos.py)
NOMES_PROPRIOS = [
    "comprimento", "comp_dominio", "dominio_ip", "comp_tld", "n_subdominios",
    "tem_ofuscacao", "n_ofuscados", "ratio_ofuscacao",
    "n_letras", "ratio_letras", "n_digitos", "ratio_digitos",
    "n_igual", "n_interrogacao", "n_ecomercial",
    "n_outros_especiais", "ratio_especiais", "https", "continuidade",
]
RECALCULADOS_URL = ["R_" + n for n in NOMES_PROPRIOS]    # a partir do URL completo
RECALCULADOS_HOST = ["H_" + n for n in NOMES_PROPRIOS]   # só a partir do domínio
 
# ------------------------------------------------------------------
# Cenários (secção 4.4 da proposta)
# ------------------------------------------------------------------
CENARIOS = {
    "A":   LEXICAIS,                          # 19 atributos do URL (do conjunto)
    "A-R": RECALCULADOS_URL,                  # os mesmos, recalculados por nós no URL completo
    "A-H": RECALCULADOS_HOST,                 # os mesmos, recalculados só no domínio
    "C":   LEXICAIS + CONTEUDO,               # 47 = URL + página, sem suspeitos
    "B":   LEXICAIS + SUSPEITOS + CONTEUDO,   # 50 = tudo
}