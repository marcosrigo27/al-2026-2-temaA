import subprocess
import sys
import time
from pathlib import Path


# Pasta principal do projeto
RAIZ = Path(__file__).resolve().parent

PASTA_DADOS = RAIZ / "data" / "raw"
MANIFESTO = RAIZ / "data" / "MANIFEST.txt"
PASTA_RESULTADOS = RAIZ / "results"
PASTA_TABELAS = PASTA_RESULTADOS / "tabelas"
PASTA_FIGURAS = PASTA_RESULTADOS / "figuras"


def conferir_dados():
    # Verifica se os dados necessarios estao disponiveis.
    if not PASTA_DADOS.is_dir():
        raise FileNotFoundError(
            "Pasta data/raw nao encontrada."
        )

    arquivos = list(PASTA_DADOS.glob("*.csv"))

    if len(arquivos) != 78:
        raise ValueError(
            f"Esperados 78 arquivos CSV em data/raw. "
            f"Encontrados: {len(arquivos)}."
        )

    if not MANIFESTO.is_file():
        raise FileNotFoundError(
            "Arquivo data/MANIFEST.txt nao encontrado."
        )

    populacao = RAIZ / "data" / "populacao_censo_2022.csv"

    if not populacao.is_file():
        raise FileNotFoundError(
            "Arquivo de populacao do Censo 2022 nao encontrado."
        )


def executar_etapa(numero):
    # Executa a etapa usando o mesmo Python do ambiente atual.
    print()
    print("=" * 60)
    print(f"INICIANDO ETAPA {numero}")
    print("=" * 60)

    inicio = time.perf_counter()

    subprocess.run(
        [sys.executable, "-m", f"src.etapa{numero}"],
        cwd=RAIZ,
        check=True,
    )

    duracao = time.perf_counter() - inicio

    print()
    print(
        f"Etapa {numero} concluida em "
        f"{duracao:.2f} segundos."
    )


def executar():
    # Confere os dados e prepara as pastas de saida.
    print("PROJETO DE ALGEBRA LINEAR - TEMA A")
    print("Cadeias de Markov e alertas de dengue")
    print()

    conferir_dados()

    PASTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_TABELAS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_FIGURAS.mkdir(
        parents=True,
        exist_ok=True
    )

    inicio_total = time.perf_counter()

    # Executa as oito etapas na ordem correta.
    for numero in range(1, 9):
        executar_etapa(numero)

    duracao_total = time.perf_counter() - inicio_total

    print()
    print("=" * 60)
    print("TODAS AS OITO ETAPAS FORAM CONCLUIDAS")
    print("=" * 60)
    print(f"Tempo total: {duracao_total:.2f} segundos")
    print("Tabelas: results/tabelas/")
    print("Figuras: results/figuras/")
    print("Auditoria: results/e1_auditoria.csv")


if __name__ == "__main__":
    try:
        executar()

    except (FileNotFoundError, ValueError) as erro:
        print(f"\nERRO NOS DADOS: {erro}")
        sys.exit(1)

    except subprocess.CalledProcessError as erro:
        print(
            f"\nERRO: a etapa executada pelo modulo "
            f"{erro.cmd[-1]} falhou."
        )
        sys.exit(1)