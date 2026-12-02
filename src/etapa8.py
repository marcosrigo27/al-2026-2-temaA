# [IA] ChatGPT – 02/12/2026 – Etapa 8: sazonalidade,
# cadeia de segunda ordem e comparação municipal

from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import linalg
from scipy.stats import chi2, chi2_contingency

from src.etapa1 import (
    ler_dados,
    gerar_semanas_esperadas,
    conferir_calendario,
)

from src.markov import (
    matriz_contagens,
    distribuicao_estacionaria,
    verificar_estocastica,
    calcular_autovalores,
)

from src.etapa4 import potencia_quadrados

from src.etapa5 import primeira_passagem_sistemas


# --------------------------------------------------
# CONFIGURAÇÕES
# --------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent

PASTA_DADOS = RAIZ / "data"
PASTA_RAW = PASTA_DADOS / "raw"

PASTA_TABELAS = RAIZ / "results" / "tabelas"
PASTA_FIGURAS = RAIZ / "results" / "figuras"

SERRA = "3205002"
VILA_VELHA = "3205200"

NIVEIS = [1, 2, 3, 4]

ALFA = 0.5
TOLERANCIA = 1e-10
TOLERANCIA_G2 = 1e-8

ESTADOS_SEGUNDA_ORDEM = [
    (i, j)
    for i in NIVEIS
    for j in NIVEIS
]


# --------------------------------------------------
# LEITURA E SEGMENTAÇÃO
# --------------------------------------------------

def carregar_segmentos_detalhados(codigo, calendario):
    # Lê um município preservando as datas e semanas SE.
    # Não modifica o CSV original.

    caminho = PASTA_RAW / f"{codigo}.csv"

    if not caminho.is_file():
        raise FileNotFoundError(
            f"CSV não encontrado: {caminho}"
        )

    dados = ler_dados(caminho)

    conferir_calendario(
        dados,
        calendario,
        caminho.name
    )

    # Remove todas as cópias de semanas duplicadas.
    duplicadas = dados["data_iniSE"].duplicated(
        keep=False
    )

    dados = dados.loc[~duplicadas].copy()

    # Remove níveis inválidos sem alterar as datas.
    dados = dados[
        dados["nivel"].isin(NIVEIS)
    ].copy()

    dados["nivel"] = dados["nivel"].astype(int)

    dados = dados.sort_values(
        "data_iniSE"
    ).reset_index(drop=True)

    segmentos = []
    atual = []
    data_anterior = None

    for _, linha in dados.iterrows():

        data = linha["data_iniSE"]

        consecutiva = (
            data_anterior is not None
            and data - data_anterior == pd.Timedelta(days=7)
        )

        if not consecutiva and atual:
            segmentos.append(pd.DataFrame(atual))
            atual = []

        atual.append({
            "data_iniSE": data,
            "SE": int(linha["SE"]),
            "nivel": int(linha["nivel"]),
            "codigo_ibge": codigo,
        })

        data_anterior = data

    if atual:
        segmentos.append(pd.DataFrame(atual))

    return segmentos


def carregar_todos_municipios():
    # Carrega os 78 municípios mantendo suas séries separadas.

    calendario = gerar_semanas_esperadas()

    arquivos = sorted(
        caminho
        for caminho in PASTA_RAW.glob("*.csv")
        if re.fullmatch(r"\d{7}", caminho.stem)
    )

    if len(arquivos) != 78:
        raise ValueError(
            "São esperados 78 arquivos municipais com "
            f"códigos IBGE. Encontrados: {len(arquivos)}."
        )

    resultados = {}

    for arquivo in arquivos:

        codigo = arquivo.stem

        resultados[codigo] = carregar_segmentos_detalhados(
            codigo,
            calendario
        )

    if SERRA not in resultados or VILA_VELHA not in resultados:
        raise ValueError(
            "Serra ou Vila Velha não foram encontrados."
        )

    return resultados


# --------------------------------------------------
# CONTAGENS E MATRIZES DE TRANSIÇÃO
# --------------------------------------------------

def contar_transicoes(segmentos, sazonalidade=None):
    # Calcula contagens 4x4 de semanas consecutivas.
    #
    # sazonalidade:
    # A: semana de origem entre SE 1 e SE 26
    # B: semana de origem a partir da SE 27
    # None: todas as transições

    if sazonalidade not in (None, "A", "B"):
        raise ValueError(
            "Sazonalidade deve ser A, B ou None."
        )

    transicoes = []

    for segmento in segmentos:

        for i in range(len(segmento) - 1):

            origem = segmento.iloc[i]
            destino = segmento.iloc[i + 1]

            diferenca = (
                destino["data_iniSE"]
                - origem["data_iniSE"]
            )

            if diferenca != pd.Timedelta(days=7):
                raise ValueError(
                    "Transição atravessando uma lacuna."
                )

            semana = int(origem["SE"]) % 100

            if sazonalidade == "A" and semana > 26:
                continue

            if sazonalidade == "B" and semana <= 26:
                continue

            transicoes.append((
                int(origem["nivel"]),
                int(destino["nivel"])
            ))

    return matriz_contagens(transicoes)


def estimar_probabilidades(C, alpha=ALFA):
    # Estima P com suavização de Laplace.
    # O teste G2 NÃO utiliza esta matriz suavizada.

    C = np.asarray(C)

    if C.shape != (4, 4):
        raise ValueError("A matriz de contagens deve ser 4x4.")

    if np.any(C < 0):
        raise ValueError("Contagens negativas são inválidas.")

    if alpha <= 0:
        raise ValueError("Alpha deve ser positivo.")

    suavizada = C.astype(float) + alpha

    P = suavizada / suavizada.sum(
        axis=1,
        keepdims=True
    )

    if not verificar_estocastica(P):
        raise ValueError("Matriz suavizada não estocástica.")

    return P


def probabilidades_mle(C):
    # Calcula estimativas não suavizadas de máxima verossimilhança.
    # Linhas sem contagens ficam zeradas, pois não são estimáveis.

    C = np.asarray(C, dtype=float)

    P = np.zeros_like(C)

    somas = C.sum(axis=1)

    validas = somas > 0

    P[validas] = (
        C[validas]
        / somas[validas, None]
    )

    return P


def estacionaria(P):
    # Para matrizes 4x4, reaproveita markov.py.
    # Para a cadeia 16x16, resolve o sistema estacionário.

    P = np.asarray(P, dtype=float)

    if P.shape == (4, 4):
        return distribuicao_estacionaria(P)

    n = P.shape[0]

    if P.shape != (n, n):
        raise ValueError("Matriz não quadrada.")

    A = np.vstack([
        P.T - np.eye(n),
        np.ones(n),
    ])

    b = np.zeros(n + 1)
    b[-1] = 1.0

    pi, _, posto, _ = np.linalg.lstsq(
        A,
        b,
        rcond=None
    )

    if posto != n:
        raise ValueError(
            "Distribuição estacionária não única."
        )

    if np.any(pi < -TOLERANCIA):
        raise ValueError(
            "Distribuição estacionária negativa."
        )

    pi = np.maximum(pi, 0)
    pi = pi / pi.sum()

    if not np.allclose(
        pi @ P,
        pi,
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "Falha na equação estacionária."
        )

    return pi


# --------------------------------------------------
# PARTE A — SAZONALIDADE DO ESPÍRITO SANTO
# --------------------------------------------------

def teste_homogeneidade_g2(C_A, C_B):
    # Testa H0: as probabilidades condicionais são iguais.
    #
    # G2 = 2 * soma n_ij * ln(n_ij / esperado_ij)
    #
    # Apenas contagens positivas entram no logaritmo.
    # Os graus de liberdade são calculados por linha.

    C_A = np.asarray(C_A, dtype=float)
    C_B = np.asarray(C_B, dtype=float)

    if C_A.shape != (4, 4) or C_B.shape != (4, 4):
        raise ValueError("As contagens devem ser 4x4.")

    if np.any(C_A < 0) or np.any(C_B < 0):
        raise ValueError("Contagens negativas.")

    C_total = C_A + C_B

    P_0 = probabilidades_mle(C_total)
    P_A_mle = probabilidades_mle(C_A)
    P_B_mle = probabilidades_mle(C_B)

    G2 = 0.0
    G2_scipy = 0.0
    graus_liberdade = 0

    linhas = []

    for i in range(4):

        observadas = np.vstack([
            C_A[i],
            C_B[i],
        ])

        total_A = C_A[i].sum()
        total_B = C_B[i].sum()

        positivas = C_total[i] > 0
        c_i = int(positivas.sum())

        # Sem observações nas duas estações, a linha não
        # permite testar duas distribuições condicionais.
        comparavel = (
            total_A > 0
            and total_B > 0
            and c_i >= 2
        )

        gl_linha = c_i - 1 if comparavel else 0

        graus_liberdade += gl_linha

        estatistica_linha = 0.0
        estatistica_scipy = 0.0

        if comparavel:

            esperadas = np.outer(
                observadas.sum(axis=1),
                P_0[i]
            )

            mascara = observadas > 0

            estatistica_linha = float(
                2 * np.sum(
                    observadas[mascara]
                    * np.log(
                        observadas[mascara]
                        / esperadas[mascara]
                    )
                )
            )

            # Implementação independente pelo SciPy.
            # Colunas totalmente nulas são retiradas.
            tabela_reduzida = observadas[:, positivas]

            estatistica_scipy, _, gl_scipy, _ = (
                chi2_contingency(
                    tabela_reduzida,
                    correction=False,
                    lambda_="log-likelihood"
                )
            )

            if gl_scipy != gl_linha:
                raise ValueError(
                    "Graus de liberdade divergentes."
                )

        G2 += estatistica_linha
        G2_scipy += estatistica_scipy

        linhas.append({
            "nivel_origem": i + 1,
            "transicoes_A": int(total_A),
            "transicoes_B": int(total_B),
            "c_i_entradas_positivas": c_i,
            "linha_comparavel": comparavel,
            "graus_liberdade": gl_linha,
            "G2_direto": estatistica_linha,
            "G2_scipy": estatistica_scipy,
        })

    discrepancia = abs(G2 - G2_scipy)

    if not np.isclose(
        G2,
        G2_scipy,
        atol=TOLERANCIA_G2,
        rtol=TOLERANCIA
    ):
        raise ValueError(
            "As duas implementações de G2 divergem."
        )

    if graus_liberdade > 0:

        critico = float(
            chi2.ppf(0.95, graus_liberdade)
        )

        p_valor = float(
            chi2.sf(G2, graus_liberdade)
        )

        rejeitar = bool(G2 > critico)

        conclusao = (
            "Rejeitar H0: evidência de sazonalidade"
            if rejeitar
            else "Não rejeitar H0: evidência insuficiente"
        )

    else:

        critico = np.nan
        p_valor = np.nan
        rejeitar = None

        conclusao = (
            "Teste não aplicável: graus de liberdade zero"
        )

    return {
        "G2": float(G2),
        "G2_scipy": float(G2_scipy),
        "discrepancia": float(discrepancia),
        "graus_liberdade": graus_liberdade,
        "valor_critico_95": critico,
        "p_valor": p_valor,
        "rejeitar_H0": rejeitar,
        "conclusao": conclusao,
        "linhas": pd.DataFrame(linhas),
        "P_A_mle": P_A_mle,
        "P_B_mle": P_B_mle,
        "P_0_mle": P_0,
    }


def salvar_matriz(nome, matriz, rotulos=None):
    # Salva matrizes numéricas com precisão adequada.

    matriz = np.asarray(matriz)

    if rotulos is None:
        rotulos = [
            f"nivel_{i}"
            for i in range(1, matriz.shape[0] + 1)
        ]

    colunas = (
        rotulos
        if matriz.shape[1] == len(rotulos)
        else [
            f"coluna_{i + 1}"
            for i in range(matriz.shape[1])
        ]
    )

    pd.DataFrame(
        matriz,
        index=rotulos,
        columns=colunas
    ).to_csv(
        PASTA_TABELAS / f"e8_{nome}.csv",
        float_format="%.15g"
    )


def grafico_sazonalidade(P_A, P_B):
    # Compara as matrizes sazonais em escala de cinza.

    fig, eixos = plt.subplots(
        1, 2,
        figsize=(11, 5),
        sharex=True,
        sharey=True
    )

    for eixo, matriz, titulo in zip(
        eixos,
        [P_A, P_B],
        ["SE 1–26", "SE 27 em diante"]
    ):

        imagem = eixo.imshow(
            matriz,
            cmap="Greys",
            vmin=0,
            vmax=1
        )

        eixo.set_title(titulo)
        eixo.set_xticks(range(4), NIVEIS)
        eixo.set_yticks(range(4), NIVEIS)

        eixo.set_xlabel("Nível de destino")
        eixo.set_ylabel("Nível de origem")

        for i in range(4):
            for j in range(4):

                valor = matriz[i, j]

                eixo.text(
                    j, i,
                    f"{valor:.3f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if valor > 0.55
                        else "black"
                    )
                )

    fig.colorbar(
        imagem,
        ax=eixos,
        shrink=0.75,
        label="Probabilidade"
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.88,
        bottom=0.12,
        top=0.88,
        wspace=0.22
    )

    fig.savefig(
        PASTA_FIGURAS / "e8_sazonalidade_matrizes.png",
        dpi=300
    )

    plt.close(fig)


def analisar_sazonalidade(dados_municipios):
    # Agrega contagens sem conectar municípios.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    for segmentos in dados_municipios.values():

        C_A += contar_transicoes(segmentos, "A")
        C_B += contar_transicoes(segmentos, "B")

    C_total = C_A + C_B

    P_A = estimar_probabilidades(C_A)
    P_B = estimar_probabilidades(C_B)
    P_agregada = estimar_probabilidades(C_total)

    teste = teste_homogeneidade_g2(
        C_A,
        C_B
    )

    # Um ciclo anual: primeiro 26 semanas A, depois 26 B.
    A = (
        potencia_quadrados(P_A, 26)
        @ potencia_quadrados(P_B, 26)
    )

    pi_anual = estacionaria(A)
    pi_agregada = estacionaria(P_agregada)

    distancia_l1 = float(
        np.linalg.norm(
            pi_anual - pi_agregada,
            ord=1
        )
    )

    # Confere todas as matrizes de modelagem.
    for P in [P_A, P_B, P_agregada, A]:

        if not verificar_estocastica(P):
            raise ValueError(
                "Uma matriz da Parte A não é estocástica."
            )

    matrizes = {
        "sazonal_C_A": C_A,
        "sazonal_C_B": C_B,
        "sazonal_C_total": C_total,
        "sazonal_P_A": P_A,
        "sazonal_P_B": P_B,
        "sazonal_P_agregada": P_agregada,
        "sazonal_A_anual": A,
        "sazonal_P_A_mle": teste["P_A_mle"],
        "sazonal_P_B_mle": teste["P_B_mle"],
        "sazonal_P_0_mle": teste["P_0_mle"],
    }

    for nome, matriz in matrizes.items():
        salvar_matriz(nome, matriz)

    teste["linhas"].to_csv(
        PASTA_TABELAS / "e8_sazonalidade_graus_liberdade.csv",
        index=False
    )

    pd.DataFrame([{
        "G2": teste["G2"],
        "G2_scipy": teste["G2_scipy"],
        "discrepancia": teste["discrepancia"],
        "graus_liberdade": teste["graus_liberdade"],
        "valor_critico_95": teste["valor_critico_95"],
        "p_valor": teste["p_valor"],
        "rejeitar_H0": teste["rejeitar_H0"],
        "conclusao": teste["conclusao"],
        "transicoes_A": int(C_A.sum()),
        "transicoes_B": int(C_B.sum()),
        "alpha_modelagem": ALFA,
        "suavizacao_no_teste_G2": False,
    }]).to_csv(
        PASTA_TABELAS / "e8_sazonalidade_teste_g2.csv",
        index=False
    )

    pd.DataFrame({
        "nivel": NIVEIS,
        "pi_anual": pi_anual,
        "pi_agregada": pi_agregada,
        "diferenca": pi_anual - pi_agregada,
    }).to_csv(
        PASTA_TABELAS / "e8_sazonalidade_estacionarias.csv",
        index=False,
        float_format="%.15g"
    )

    grafico_sazonalidade(P_A, P_B)

    print()
    print("=" * 65)
    print("PARTE A — SAZONALIDADE DO ES")
    print("=" * 65)

    print(f"Transições A: {C_A.sum()}")
    print(f"Transições B: {C_B.sum()}")

    print(f"G2: {teste['G2']:.8f}")
    print(f"G2 SciPy: {teste['G2_scipy']:.8f}")

    print(
        f"Graus de liberdade: {teste['graus_liberdade']}"
    )

    print(
        f"Valor crítico de 95%: "
        f"{teste['valor_critico_95']:.8f}"
    )

    print(f"p-valor: {teste['p_valor']:.8g}")
    print(teste["conclusao"])

    print(
        f"Distância L1 entre estacionárias: "
        f"{distancia_l1:.10f}"
    )

    return {
        "G2": teste["G2"],
        "graus_liberdade": teste["graus_liberdade"],
        "p_valor": teste["p_valor"],
        "rejeitar_H0": teste["rejeitar_H0"],
        "distancia_l1_estacionarias": distancia_l1,
    }


# --------------------------------------------------
# PARTE B — CADEIA DE SEGUNDA ORDEM DE SERRA
# --------------------------------------------------

def indice_par(i, j):
    # Converte (i,j) em índice de 0 a 15.

    if i not in NIVEIS or j not in NIVEIS:
        raise ValueError("Níveis inválidos.")

    return (i - 1) * 4 + (j - 1)


def contar_trincas(segmentos):
    # Cada sequência de três semanas consecutivas
    # gera uma transição (i,j) -> (j,k).

    C = np.zeros((16, 16), dtype=int)
    contagem_trincas = np.zeros((4, 4, 4), dtype=int)

    for segmento in segmentos:

        niveis = segmento["nivel"].to_numpy(dtype=int)

        for posicao in range(len(niveis) - 2):

            i, j, k = map(
                int,
                niveis[posicao:posicao + 3]
            )

            origem = indice_par(i, j)
            destino = indice_par(j, k)

            C[origem, destino] += 1
            contagem_trincas[i - 1, j - 1, k - 1] += 1

    return C, contagem_trincas


def estimar_segunda_ordem(C, alpha=ALFA):
    # Aplica Laplace somente às quatro transições permitidas.
    #
    # (i,j) -> (j,1), (j,2), (j,3), (j,4)
    #
    # Todas as outras probabilidades permanecem zero.

    if C.shape != (16, 16):
        raise ValueError("C deve ser 16x16.")

    if alpha <= 0:
        raise ValueError("Alpha deve ser positivo.")

    P = np.zeros((16, 16), dtype=float)

    for i in NIVEIS:
        for j in NIVEIS:

            origem = indice_par(i, j)

            destinos = [
                indice_par(j, k)
                for k in NIVEIS
            ]

            contagens = C[origem, destinos].astype(float)

            suavizadas = contagens + alpha

            P[origem, destinos] = (
                suavizadas / suavizadas.sum()
            )

    verificar_segunda_ordem(P)

    return P


def verificar_segunda_ordem(P):
    # Confere estocasticidade e estrutura obrigatória.

    if P.shape != (16, 16):
        raise ValueError("P deve ser 16x16.")

    if not np.all(np.isfinite(P)):
        raise ValueError("P contém valores inválidos.")

    if np.any(P < -TOLERANCIA):
        raise ValueError("P contém valores negativos.")

    if not np.allclose(
        P.sum(axis=1),
        np.ones(16),
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "Existem linhas que não somam 1."
        )

    proibidas = 0

    for i in NIVEIS:
        for j in NIVEIS:

            origem = indice_par(i, j)

            destinos_permitidos = {
                indice_par(j, k)
                for k in NIVEIS
            }

            for destino in range(16):

                if destino not in destinos_permitidos:

                    proibidas += 1

                    if abs(P[origem, destino]) > TOLERANCIA:
                        raise ValueError(
                            "Transição estruturalmente proibida."
                        )

    return proibidas


def log_verossimilhanca(C):
    # Calcula a log-verossimilhança máxima sem suavização.
    # Contagens nulas não contribuem para a soma.

    C = np.asarray(C, dtype=float)

    total_linhas = C.sum(axis=1)

    logL = 0.0

    for i in range(C.shape[0]):

        if total_linhas[i] <= 0:
            continue

        positivas = C[i] > 0

        probabilidades = (
            C[i, positivas] / total_linhas[i]
        )

        logL += np.sum(
            C[i, positivas] * np.log(probabilidades)
        )

    return float(logL)


def comparar_bic(trincas):
    # Compara os modelos usando EXATAMENTE as mesmas trincas.
    #
    # Primeira ordem: usa a transição j -> k de cada trinca.
    # Segunda ordem: usa a transição (i,j) -> (j,k).

    C1 = np.zeros((4, 4), dtype=int)
    C2 = np.zeros((16, 4), dtype=int)

    for i in range(4):
        for j in range(4):
            for k in range(4):

                n = int(trincas[i, j, k])

                C1[j, k] += n
                C2[i * 4 + j, k] += n

    n = int(trincas.sum())

    if n <= 0:
        raise ValueError(
            "Não existem trincas para calcular o BIC."
        )

    logL1 = log_verossimilhanca(C1)
    logL2 = log_verossimilhanca(C2)

    # Parâmetros livres nominais:
    # Primeira ordem: 4 contextos * (4 - 1) = 12
    # Segunda ordem: 16 contextos * (4 - 1) = 48
    k1 = 12
    k2 = 48

    BIC1 = -2 * logL1 + k1 * np.log(n)
    BIC2 = -2 * logL2 + k2 * np.log(n)

    contextos1 = int(np.sum(C1.sum(axis=1) > 0))
    contextos2 = int(np.sum(C2.sum(axis=1) > 0))

    tabela = pd.DataFrame([
        {
            "modelo": "primeira_ordem",
            "log_verossimilhanca": logL1,
            "parametros_livres": k1,
            "contextos_observados": contextos1,
            "contextos_possiveis": 4,
            "observacoes": n,
            "BIC": BIC1,
        },
        {
            "modelo": "segunda_ordem",
            "log_verossimilhanca": logL2,
            "parametros_livres": k2,
            "contextos_observados": contextos2,
            "contextos_possiveis": 16,
            "observacoes": n,
            "BIC": BIC2,
        },
    ])

    vencedor = (
        "primeira_ordem"
        if BIC1 < BIC2
        else "segunda_ordem"
        if BIC2 < BIC1
        else "empate"
    )

    return tabela, vencedor


def grafico_bic(tabela):
    # Compara os dois critérios BIC em escala de cinza.

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.bar(
        tabela["modelo"],
        tabela["BIC"],
        color=["lightgray", "dimgray"],
        edgecolor="black"
    )

    ax.set_ylabel("BIC (menor é melhor)")
    ax.set_title("Serra — primeira ordem x segunda ordem")

    ax.grid(
        axis="y",
        linestyle=":",
        alpha=0.35
    )

    fig.tight_layout()

    fig.savefig(
        PASTA_FIGURAS / "e8_serra_comparacao_bic.png",
        dpi=300
    )

    plt.close(fig)


def analisar_segunda_ordem(segmentos):
    # Estima as cadeias de primeira e segunda ordem de Serra.

    C1 = contar_transicoes(segmentos)

    P1 = estimar_probabilidades(C1)

    C16, trincas = contar_trincas(segmentos)

    P16 = estimar_segunda_ordem(C16)

    proibidas = verificar_segunda_ordem(P16)

    pi1 = estacionaria(P1)
    pi16 = estacionaria(P16)

    # Marginaliza a distribuição dos pares pelo estado atual j.
    marginal = np.zeros(4)

    for i in NIVEIS:
        for j in NIVEIS:

            marginal[j - 1] += pi16[
                indice_par(i, j)
            ]

    marginal = marginal / marginal.sum()

    distancia_l1 = float(
        np.linalg.norm(
            marginal - pi1,
            ord=1
        )
    )

    bic, vencedor = comparar_bic(trincas)

    rotulos16 = [
        f"({i},{j})"
        for i, j in ESTADOS_SEGUNDA_ORDEM
    ]

    salvar_matriz(
        "serra_segunda_ordem_C16",
        C16,
        rotulos16
    )

    salvar_matriz(
        "serra_segunda_ordem_P16",
        P16,
        rotulos16
    )

    salvar_matriz(
        "serra_primeira_ordem_P",
        P1
    )

    bic.to_csv(
        PASTA_TABELAS / "e8_serra_comparacao_bic.csv",
        index=False,
        float_format="%.15g"
    )

    pd.DataFrame({
        "estado_par": rotulos16,
        "probabilidade_estacionaria": pi16,
    }).to_csv(
        PASTA_TABELAS / "e8_serra_estacionaria_16.csv",
        index=False,
        float_format="%.15g"
    )

    pd.DataFrame({
        "nivel_atual": NIVEIS,
        "pi_primeira_ordem": pi1,
        "pi_marginal_segunda_ordem": marginal,
        "diferenca": marginal - pi1,
    }).to_csv(
        PASTA_TABELAS / "e8_serra_comparacao_estacionarias.csv",
        index=False,
        float_format="%.15g"
    )

    grafico_bic(bic)

    print()
    print("=" * 65)
    print("PARTE B — SEGUNDA ORDEM: SERRA")
    print("=" * 65)

    print(f"Transições de primeira ordem: {C1.sum()}")
    print(f"Trincas válidas: {trincas.sum()}")
    print(f"Transições proibidas verificadas: {proibidas}")

    print()
    print(bic.to_string(index=False))

    print()
    print(f"Menor BIC: {vencedor}")

    print(
        "Distância L1 entre estacionárias: "
        f"{distancia_l1:.10f}"
    )

    return {
        "transicoes_primeira_ordem": int(C1.sum()),
        "trincas_validas": int(trincas.sum()),
        "transicoes_proibidas_verificadas": proibidas,
        "modelo_menor_BIC": vencedor,
        "distancia_l1_estacionarias": distancia_l1,
    }


# --------------------------------------------------
# PARTE C — POPULAÇÃO DO CENSO 2022
# --------------------------------------------------

def normalizar_nome_coluna(nome):
    # Remove acentos e padroniza nomes de colunas.

    nome = unicodedata.normalize(
        "NFKD",
        str(nome)
    )

    nome = "".join(
        caractere
        for caractere in nome
        if not unicodedata.combining(caractere)
    )

    nome = nome.lower().strip()

    return re.sub(r"[^a-z0-9]+", "_", nome).strip("_")


def converter_inteiro_brasileiro(valor):
    # Converte números inteiros com separadores de milhar.

    texto = str(valor).strip()

    texto = texto.replace(" ", "").replace("\xa0", "")

    if re.fullmatch(r"\d{1,3}(\.\d{3})+", texto):
        texto = texto.replace(".", "")

    elif re.fullmatch(r"\d+[,]0+", texto):
        texto = texto.split(",")[0]

    elif re.fullmatch(r"\d+[.]0+", texto):
        texto = texto.split(".")[0]

    if not re.fullmatch(r"\d+", texto):
        return None

    return int(texto)


def ler_populacao_censo2022():
    # Procura uma tabela identificável como Censo 2022.
    # Não inventa valores quando o arquivo não existe.

    candidatos = []

    for extensao in ("*.csv", "*.xlsx"):

        for arquivo in PASTA_DADOS.rglob(extensao):

            nome = normalizar_nome_coluna(arquivo.stem)

            # Não utiliza dados de results ou arquivos municipais.
            if "raw" in arquivo.parts:
                continue

            if "2022" in nome and (
                "censo" in nome
                or "popul" in nome
            ):
                candidatos.append(arquivo)

    # Nomes de colunas aceitos.
    codigos_possiveis = [
        "codigo_ibge",
        "cod_ibge",
        "codigo_municipio",
        "cod_municipio",
        "cd_mun",
        "municipio_ibge",
    ]

    populacoes_possiveis = [
        "populacao_2022",
        "pop_2022",
        "populacao_censo_2022",
        "populacao_residente",
        "populacao",
    ]

    for arquivo in sorted(candidatos):

        try:

            if arquivo.suffix.lower() == ".xlsx":
                tabela = pd.read_excel(
                    arquivo,
                    dtype=str
                )

            else:
                tabela = pd.read_csv(
                    arquivo,
                    sep=None,
                    engine="python",
                    dtype=str,
                    encoding="utf-8-sig"
                )

            tabela.columns = [
                normalizar_nome_coluna(coluna)
                for coluna in tabela.columns
            ]

            coluna_codigo = next(
                (
                    coluna
                    for coluna in codigos_possiveis
                    if coluna in tabela.columns
                ),
                None
            )

            coluna_populacao = next(
                (
                    coluna
                    for coluna in populacoes_possiveis
                    if coluna in tabela.columns
                ),
                None
            )

            if (
                coluna_codigo is None
                or coluna_populacao is None
            ):
                continue

            # Se houver coluna de ano, exige Censo 2022.
            if "ano" in tabela.columns:

                tabela = tabela[
                    tabela["ano"].astype(str).str.strip()
                    == "2022"
                ].copy()

            registros = []

            for _, linha in tabela.iterrows():

                codigo = converter_inteiro_brasileiro(
                    linha[coluna_codigo]
                )

                populacao = converter_inteiro_brasileiro(
                    linha[coluna_populacao]
                )

                if codigo is None or populacao is None:
                    continue

                codigo = str(codigo)

                if len(codigo) != 7:
                    continue

                if populacao <= 0:
                    continue

                registros.append({
                    "codigo_ibge": codigo,
                    "populacao_2022": populacao,
                })

            resultado = pd.DataFrame(registros)

            if resultado.empty:
                continue

            if resultado["codigo_ibge"].duplicated().any():
                continue

            print(
                "Arquivo de população identificado: "
                f"{arquivo}"
            )

            return resultado

        except (
            OSError,
            ValueError,
            ImportError,
            UnicodeError,
            pd.errors.ParserError
        ) as erro:

            print(
                f"Não foi possível utilizar {arquivo.name}: {erro}"
            )

    print()
    print(
        "AVISO: tabela de população do Censo 2022 "
        "não identificada no projeto."
    )

    print(
        "É necessário obter os dados oficiais do IBGE, "
        "com código municipal e população residente."
    )

    return None


# --------------------------------------------------
# PARTE C — INDICADORES MUNICIPAIS
# --------------------------------------------------

def calcular_indicadores_municipio(codigo, segmentos):
    # Estima uma cadeia individual e calcula os indicadores.

    C = contar_transicoes(segmentos)

    quantidade = int(C.sum())

    if quantidade == 0:
        return None

    P = estimar_probabilidades(C)

    pi = estacionaria(P)

    autovalores = calcular_autovalores(P)

    modulos = sorted(
        np.abs(autovalores),
        reverse=True
    )

    lambda2 = float(modulos[1])

    M = primeira_passagem_sistemas(
        P,
        pi
    )

    m14 = float(M[0, 3])

    return {
        "codigo_ibge": codigo,
        "transicoes_validas": quantidade,
        "pi4": float(pi[3]),
        "lambda2_modulo": lambda2,
        "m14": m14,
    }


def grafico_populacao(tabela):
    # Gráfico de dispersão em escala de cinza.

    dados = tabela.dropna(
        subset=["populacao_2022", "pi4"]
    ).copy()

    if dados.empty:
        return False

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.scatter(
        dados["populacao_2022"],
        dados["pi4"],
        color="gray",
        edgecolor="black",
        s=28,
        alpha=0.65,
        label="Demais municípios"
    )

    destaques = {
        SERRA: ("Serra", "s"),
        VILA_VELHA: ("Vila Velha", "^"),
    }

    for codigo, (nome, marcador) in destaques.items():

        selecionado = dados[
            dados["codigo_ibge"] == codigo
        ]

        if selecionado.empty:
            continue

        x = float(selecionado["populacao_2022"].iloc[0])
        y = float(selecionado["pi4"].iloc[0])

        ax.scatter(
            [x],
            [y],
            marker=marcador,
            color="black",
            s=100,
            label=nome,
            zorder=5
        )

        ax.annotate(
            nome,
            (x, y),
            xytext=(7, 7),
            textcoords="offset points"
        )

    ax.set_xlabel(
        "População residente — Censo 2022 (IBGE)"
    )

    ax.set_ylabel(
        "Probabilidade estacionária do nível 4"
    )

    ax.set_title(
        "Municípios do ES — π4 e população"
    )

    ax.grid(
        True,
        linestyle=":",
        alpha=0.3
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        PASTA_FIGURAS / "e8_municipios_pi4_populacao.png",
        dpi=300
    )

    plt.close(fig)

    return True


def analisar_municipios(dados_municipios):
    # Calcula indicadores para todos os municípios elegíveis.

    registros = []

    sem_transicoes = []

    for codigo, segmentos in dados_municipios.items():

        resultado = calcular_indicadores_municipio(
            codigo,
            segmentos
        )

        if resultado is None:
            sem_transicoes.append(codigo)
            continue

        registros.append(resultado)

    tabela = pd.DataFrame(registros)

    if tabela.empty:
        raise ValueError(
            "Nenhum município apresentou transições válidas."
        )

    populacao = ler_populacao_censo2022()

    if populacao is not None:

        tabela = tabela.merge(
            populacao,
            on="codigo_ibge",
            how="left",
            validate="one_to_one"
        )

    else:

        tabela["populacao_2022"] = np.nan

    tabela = tabela.sort_values(
        "codigo_ibge"
    ).reset_index(drop=True)

    tabela.to_csv(
        PASTA_TABELAS / "e8_municipios_indicadores.csv",
        index=False,
        float_format="%.15g"
    )

    # Seleciona os dez municípios de maior π4.
    top10 = tabela.sort_values(
        ["pi4", "codigo_ibge"],
        ascending=[False, True]
    ).head(10)

    top10.to_csv(
        PASTA_TABELAS / "e8_municipios_top10_pi4.csv",
        index=False,
        float_format="%.15g"
    )

    grafico_gerado = grafico_populacao(tabela)

    if sem_transicoes:

        pd.DataFrame({
            "codigo_ibge": sem_transicoes,
            "motivo": "Sem transições válidas",
        }).to_csv(
            PASTA_TABELAS / "e8_municipios_inelegiveis.csv",
            index=False
        )

    print()
    print("=" * 65)
    print("PARTE C — COMPARAÇÃO MUNICIPAL")
    print("=" * 65)

    print(
        f"Municípios elegíveis: {len(tabela)}"
    )

    print(
        f"Municípios sem transições: {len(sem_transicoes)}"
    )

    print()
    print("Dez municípios com maior π4:")
    print(
        top10[
            [
                "codigo_ibge",
                "transicoes_validas",
                "pi4",
                "lambda2_modulo",
                "m14",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    if not grafico_gerado:

        print()
        print(
            "Gráfico π4 x população não gerado: "
            "faltam dados oficiais de população."
        )

    return {
        "municipios_elegiveis": len(tabela),
        "municipios_inelegiveis": len(sem_transicoes),
        "municipios_com_populacao": int(
            tabela["populacao_2022"].notna().sum()
        ),
        "grafico_populacao_gerado": grafico_gerado,
    }


# --------------------------------------------------
# EXECUÇÃO COMPLETA
# --------------------------------------------------

def executar():
    # Executa as três partes da Etapa 8.

    PASTA_TABELAS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_FIGURAS.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 65)
    print("ETAPA 8 — DINÂMICA NO ESPAÇO E NO TEMPO")
    print("=" * 65)

    print()
    print("Carregando séries municipais...")

    dados_municipios = carregar_todos_municipios()

    # Parte A
    resumo_A = analisar_sazonalidade(
        dados_municipios
    )

    # Parte B
    resumo_B = analisar_segunda_ordem(
        dados_municipios[SERRA]
    )

    # Parte C
    resumo_C = analisar_municipios(
        dados_municipios
    )

    resumo = {
        **{
            f"parte_A_{chave}": valor
            for chave, valor in resumo_A.items()
        },
        **{
            f"parte_B_{chave}": valor
            for chave, valor in resumo_B.items()
        },
        **{
            f"parte_C_{chave}": valor
            for chave, valor in resumo_C.items()
        },
    }

    pd.DataFrame([resumo]).to_csv(
        PASTA_TABELAS / "e8_resumo.csv",
        index=False,
        float_format="%.15g"
    )

    print()
    print("=" * 65)
    print("ETAPA 8 CONCLUÍDA")
    print("=" * 65)

    print()
    print("Resultados em:")
    print("results/tabelas/")
    print("results/figuras/")


if __name__ == "__main__":
    executar()


# [/IA]