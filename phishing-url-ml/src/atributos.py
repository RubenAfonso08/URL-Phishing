"""
atributos.py — Extrator próprio de atributos lexicais de um URL.
 
Porque é que precisamos disto?
  1) O PhiUSIIL não documenta exatamente como calculou os seus atributos,
     por isso não conseguimos reproduzi-los num URL novo (protótipo).
  2) Para o cenário A-H precisamos de calcular os atributos SÓ a partir do
     nome de domínio (sem https, sem www e sem o caminho).
 
A mesma função serve para os dois casos:
  extrair_atributos(url, so_dominio=False)  -> cenário A-R
  extrair_atributos(url, so_dominio=True)   -> cenário A-H
"""
import re
from urllib.parse import urlsplit
 
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_OFUSCADO = re.compile(r"%[0-9a-fA-F]{2}")   # caracteres codificados, ex.: %20
 
 
def obter_dominio(url: str) -> str:
    """Devolve o nome de domínio em minúsculas, sem o prefixo 'www.'."""
    texto = url.strip()
    if "://" not in texto:               # se faltar o esquema, acrescenta-se
        texto = "http://" + texto
    try:
        host = urlsplit(texto).hostname or ""
    except ValueError:                   # URL mal formado
        host = ""
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    return host
 
 
def _maior_sequencia(texto: str, teste) -> int:
    """Comprimento da maior sequência seguida de caracteres que passam no teste."""
    melhor = atual = 0
    for c in texto:
        if teste(c):
            atual += 1
            melhor = max(melhor, atual)
        else:
            atual = 0
    return melhor
 
 
def extrair_atributos(url: str, so_dominio: bool = False) -> dict:
    """Calcula 19 atributos lexicais a partir de um URL."""
    dominio = obter_dominio(url)
    texto = dominio if so_dominio else url.strip()
    n = max(len(texto), 1)                       # evita divisão por zero
 
    rotulos = [r for r in dominio.split(".") if r]
    tld = rotulos[-1] if rotulos else ""
 
    n_letras = sum(c.isalpha() for c in texto)
    n_digitos = sum(c.isdigit() for c in texto)
    n_igual = texto.count("=")
    n_interrogacao = texto.count("?")
    n_ecomercial = texto.count("&")
    n_outros = sum((not c.isalnum()) and c not in "=?&" for c in texto)
    n_ofuscados = len(_OFUSCADO.findall(texto))
 
    continuidade = (
        _maior_sequencia(texto, str.isalpha)
        + _maior_sequencia(texto, str.isdigit)
        + _maior_sequencia(texto, lambda c: not c.isalnum())
    ) / n
 
    return {
        "comprimento": len(texto),
        "comp_dominio": len(dominio),
        "dominio_ip": int(bool(_IPV4.match(dominio))),
        "comp_tld": len(tld),
        "n_subdominios": max(len(rotulos) - 2, 0),
        "tem_ofuscacao": int(n_ofuscados > 0),
        "n_ofuscados": n_ofuscados,
        "ratio_ofuscacao": n_ofuscados / n,
        "n_letras": n_letras,
        "ratio_letras": n_letras / n,
        "n_digitos": n_digitos,
        "ratio_digitos": n_digitos / n,
        "n_igual": n_igual,
        "n_interrogacao": n_interrogacao,
        "n_ecomercial": n_ecomercial,
        "n_outros_especiais": n_outros,
        "ratio_especiais": n_outros / n,
        "https": int((not so_dominio) and texto.lower().startswith("https://")),
        "continuidade": continuidade,
    }
 
 
if __name__ == "__main__":
    # Teste rápido: python src/atributos.py
    for u in ["https://www.southbankmosaics.com",
              "http://att-103731-107123.weeblysite.com/"]:
        print(u)
        print("  URL completo:", extrair_atributos(u))
        print("  Só domínio:  ", extrair_atributos(u, so_dominio=True))