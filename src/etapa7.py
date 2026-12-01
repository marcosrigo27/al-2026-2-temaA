# [IA] ChatGPT – 01/12/2026 – Etapa 7: validação temporal

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.etapa1 import (
    ler_dados,
    conferir_calendario,
    gerar_semanas_esperadas,
)

from src.markov import (
    matriz_contagens,
    verificar_estocastica,
    distribuicao_estacionaria,
)

from src.etapa4 import potencia_quadrados


# Caminhos
RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "data" / "raw"
PASTA_TABELAS = RAIZ / "results" / "tabelas"
PASTA_FIGURAS = RAIZ / "results" / "figuras"

# Municípios avaliados
LOCALIDADES = {
    "serra": "3205002",
    "vila_velha": "3205200",
}

NOMES = {
    "serra": "Serra",
    "vila_velha": "Vila Velha",
}

# Períodos epidemiológicos
TREINO_INICIAL = 2015
TREINO_FINAL = 2022

TESTE_INICIAL = 2023
TESTE_FINAL = 2025

ANO_GRAFICO = 2024

# Parâmetros
NIVEIS = [1, 2, 3, 4]
HORIZONTES = [1, 4, 8]

ALFA = 0.5
PISO_LOG = 1e-6
TOLERANCIA = 1e-12

METODOS = [
    "markov",
    "persistencia",
    "climatologia",
]


def validar_distribuicao(p):
    # Verifica uma distribuição de probabilidades.

    p = np.asarray(p, dtype=float)

    if p.shape != (4,):
        raise ValueError(
            "A distribuição deve possuir quatro valores."
        )

    if not np.all(np.isfinite(p)):
        raise ValueError(
            "A distribuição contém valores não finitos."
        )

    if np.any(p < -TOLERANCIA):
        raise ValueError(
            "A distribuição contém probabilidades negativas."
        )

    if np.any(p > 1 + TOLERANCIA):
        raise ValueError(
            "A distribuição contém probabilidades maiores que 1."
        )

    if not np.isclose(
        p.sum(),
        1.0,
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "A distribuição não soma 1."
        )

    return p


def carregar_serie(codigo):
    # Lê o CSV original e confere o calendário epidemiológico.
    # Não altera o arquivo de origem.

    caminho = PASTA_DADOS / f"{codigo}.csv"

    if not caminho.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {caminho}"
        )

    dados = ler_dados(caminho)

    calendario = gerar_semanas_esperadas()

    conferir_calendario(
        dados,
        calendario,
        caminho.name
    )

    # Atribui o ano epidemiológico, não o ano civil da data.
    mapa_anos = calendario.set_index("data")["ano"]

    dados["ano_epidemiologico"] = (
        dados["data_iniSE"].map(mapa_anos)
    )

    if dados["ano_epidemiologico"].isna().any():
        raise ValueError(
            f"Ano epidemiológico não identificado: {codigo}"
        )

    # Semanas duplicadas são ambíguas e não são aproveitadas.
    duplicadas = dados["data_iniSE"].duplicated(
        keep=False
    )

    dados = dados.loc[~duplicadas].copy()

    # Níveis ausentes ou inválidos são descartados.
    # Isso cria lacunas que serão respeitadas depois.
    dados = dados[
        dados["nivel"].isin(NIVEIS)
    ].copy()

    dados["nivel"] = dados["nivel"].astype(int)

    dados = dados.sort_values(
        "data_iniSE"
    ).reset_index(drop=True)

    return dados


def separar_segmentos(dados):
    # Agrupa somente semanas consecutivas e válidas.
    # Uma diferença maior que sete dias inicia outro segmento.

    if dados.empty:
        return []

    dados = dados.sort_values(
        "data_iniSE"
    ).reset_index(drop=True)

    segmentos = []
    segmento_atual = []

    data_anterior = None

    for _, linha in dados.iterrows():

        data = linha["data_iniSE"]

        consecutiva = (
            data_anterior is not None
            and data - data_anterior == pd.Timedelta(days=7)
        )

        if not consecutiva and segmento_atual:
            segmentos.append(
                pd.DataFrame(segmento_atual)
            )
            segmento_atual = []

        segmento_atual.append(
            linha.to_dict()
        )

        data_anterior = data

    if segmento_atual:
        segmentos.append(
            pd.DataFrame(segmento_atual)
        )

    return segmentos


def separar_treino_teste(dados):
    # Faz a divisão exclusivamente pelo ano epidemiológico.

    treino = dados[
        dados["ano_epidemiologico"].between(
            TREINO_INICIAL,
            TREINO_FINAL
        )
    ].copy()

    teste = dados[
        dados["ano_epidemiologico"].between(
            TESTE_INICIAL,
            TESTE_FINAL
        )
    ].copy()

    # Verifica a separação dos períodos.
    if not treino.empty:
        if treino["ano_epidemiologico"].max() > TREINO_FINAL:
            raise ValueError(
                "Vazamento de dados de teste para o treino."
            )

    if not teste.empty:
        if teste["ano_epidemiologico"].min() < TESTE_INICIAL:
            raise ValueError(
                "Dados de treino foram incluídos no teste."
            )

    datas_treino = set(treino["data_iniSE"])
    datas_teste = set(teste["data_iniSE"])

    if datas_treino & datas_teste:
        raise ValueError(
            "Existem semanas compartilhadas entre treino e teste."
        )

    return treino, teste


def estimar_matriz_treino(treino):
    # Estima a matriz somente com transições de 2015 a 2022.

    if treino.empty:
        raise ValueError(
            "Não existem registros válidos de treinamento."
        )

    if not treino["ano_epidemiologico"].between(
        TREINO_INICIAL,
        TREINO_FINAL
    ).all():
        raise ValueError(
            "O treinamento contém dados fora de 2015-2022."
        )

    segmentos = separar_segmentos(treino)

    transicoes = []

    for segmento in segmentos:

        niveis = segmento["nivel"].to_numpy(dtype=int)

        for i in range(len(niveis) - 1):
            transicoes.append((
                int(niveis[i]),
                int(niveis[i + 1])
            ))

    if not transicoes:
        raise ValueError(
            "Nenhuma transição válida encontrada no treinamento."
        )

    # Usa a função de contagens existente no projeto.
    C = matriz_contagens(transicoes)

    if int(C.sum()) != len(transicoes):
        raise ValueError(
            "A soma das contagens não confere."
        )

    # Suavização de Laplace, usando apenas as contagens de treino.
    C_suave = C.astype(float) + ALFA

    P_treino = (
        C_suave
        / C_suave.sum(axis=1, keepdims=True)
    )

    if not verificar_estocastica(
        P_treino,
        tolerancia=TOLERANCIA
    ):
        raise ValueError(
            "A matriz de treinamento não é estocástica."
        )

    # Distribuição estacionária calculada somente de P_treino.
    pi_treino = distribuicao_estacionaria(
        P_treino
    )

    validar_distribuicao(pi_treino)

    return {
        "C": C,
        "P_treino": P_treino,
        "pi_treino": pi_treino,
        "transicoes_treino": len(transicoes),
        "segmentos_treino": len(segmentos),
    }


def calcular_potencias_treino(P_treino):
    # Calcula P^h a partir da matriz estimada no treino.
    # Reaproveita os quadrados sucessivos da Etapa 4.

    potencias = {}

    for h in HORIZONTES:

        potencia = potencia_quadrados(
            P_treino,
            h
        )

        if not np.allclose(
            potencia.sum(axis=1),
            np.ones(4),
            atol=TOLERANCIA,
            rtol=0
        ):
            raise ValueError(
                f"A matriz P_treino^{h} não é estocástica."
            )

        potencias[h] = potencia

    return potencias


def prever_distribuicao(
    nivel_atual,
    horizonte,
    metodo,
    potencias,
    pi_treino
):
    # Calcula a previsão dos três métodos.

    if nivel_atual not in NIVEIS:
        raise ValueError(
            "O nível atual deve estar entre 1 e 4."
        )

    if horizonte not in HORIZONTES:
        raise ValueError(
            "Horizonte de previsão inválido."
        )

    estado = np.zeros(4)
    estado[nivel_atual - 1] = 1.0

    if metodo == "markov":
        p = estado @ potencias[horizonte]

    elif metodo == "persistencia":
        p = estado.copy()

    elif metodo == "climatologia":
        p = np.asarray(pi_treino, dtype=float).copy()

    else:
        raise ValueError(
            f"Método de previsão desconhecido: {metodo}"
        )

    return validar_distribuicao(p)


def calcular_pontuacoes(p, nivel_observado):
    # Calcula Brier multicategoria e pontuação logarítmica.

    p = validar_distribuicao(p)

    if nivel_observado not in NIVEIS:
        raise ValueError(
            "O nível observado deve estar entre 1 e 4."
        )

    observado = np.zeros(4)
    observado[nivel_observado - 1] = 1.0

    # Brier multicategoria: soma dos quatro erros quadráticos.
    brier = np.sum(
        (p - observado) ** 2
    )

    # O piso é utilizado somente no cálculo do logaritmo.
    prob_observada = p[nivel_observado - 1]

    log_score = -np.log(
        max(float(prob_observada), PISO_LOG)
    )

    return float(brier), float(log_score)


def gerar_previsoes(teste, potencias, pi_treino):
    # Gera previsões para h = 1, 4 e 8.
    # Todos os h+1 registros precisam ser consecutivos.

    if not teste.empty:
        if not teste["ano_epidemiologico"].between(
            TESTE_INICIAL,
            TESTE_FINAL
        ).all():
            raise ValueError(
                "A avaliação contém dados fora de 2023-2025."
            )

    segmentos = separar_segmentos(teste)

    registros = []

    for segmento in segmentos:

        segmento = segmento.sort_values(
            "data_iniSE"
        ).reset_index(drop=True)

        for h in HORIZONTES:

            if len(segmento) <= h:
                continue

            for inicio in range(len(segmento) - h):

                origem = segmento.iloc[inicio]
                alvo = segmento.iloc[inicio + h]

                data_previsao = origem["data_iniSE"]
                data_alvo = alvo["data_iniSE"]

                # Confere a distância exata de h semanas.
                if (
                    data_alvo - data_previsao
                    != pd.Timedelta(weeks=h)
                ):
                    raise ValueError(
                        "Foi identificado um par não consecutivo."
                    )

                nivel_atual = int(origem["nivel"])
                nivel_observado = int(alvo["nivel"])

                for metodo in METODOS:

                    p = prever_distribuicao(
                        nivel_atual,
                        h,
                        metodo,
                        potencias,
                        pi_treino
                    )

                    brier, log_score = calcular_pontuacoes(
                        p,
                        nivel_observado
                    )

                    registros.append({
                        "horizonte": h,
                        "metodo": metodo,
                        "data_previsao": data_previsao,
                        "data_alvo": data_alvo,
                        "ano_previsao": int(
                            origem["ano_epidemiologico"]
                        ),
                        "ano_alvo": int(
                            alvo["ano_epidemiologico"]
                        ),
                        "nivel_atual": nivel_atual,
                        "nivel_observado": nivel_observado,
                        "p_nivel_1": p[0],
                        "p_nivel_2": p[1],
                        "p_nivel_3": p[2],
                        "p_nivel_4": p[3],
                        "soma_probabilidades": float(p.sum()),
                        "brier": brier,
                        "log_score": log_score,
                    })

    colunas = [
        "horizonte",
        "metodo",
        "data_previsao",
        "data_alvo",
        "ano_previsao",
        "ano_alvo",
        "nivel_atual",
        "nivel_observado",
        "p_nivel_1",
        "p_nivel_2",
        "p_nivel_3",
        "p_nivel_4",
        "soma_probabilidades",
        "brier",
        "log_score",
    ]

    return pd.DataFrame(
        registros,
        columns=colunas
    )


def verificar_previsoes(previsoes):
    # Confere probabilidades, datas e ausência de vazamento.

    if previsoes.empty:
        raise ValueError(
            "Não existem pares válidos para avaliação."
        )

    probabilidades = previsoes[
        [
            "p_nivel_1",
            "p_nivel_2",
            "p_nivel_3",
            "p_nivel_4",
        ]
    ].to_numpy(dtype=float)

    if not np.all(np.isfinite(probabilidades)):
        raise ValueError(
            "Existem probabilidades previstas não finitas."
        )

    if np.any(probabilidades < -TOLERANCIA):
        raise ValueError(
            "Existem probabilidades negativas."
        )

    if not np.allclose(
        probabilidades.sum(axis=1),
        np.ones(len(previsoes)),
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "Existem previsões que não somam 1."
        )

    if not previsoes["ano_previsao"].between(
        TESTE_INICIAL,
        TESTE_FINAL
    ).all():
        raise ValueError(
            "Existem previsões fora do período de teste."
        )

    if not previsoes["ano_alvo"].between(
        TESTE_INICIAL,
        TESTE_FINAL
    ).all():
        raise ValueError(
            "Existem semanas-alvo fora do período de teste."
        )

    diferenca_semanas = (
        previsoes["data_alvo"]
        - previsoes["data_previsao"]
    ) / pd.Timedelta(days=7)

    if not np.allclose(
        diferenca_semanas.to_numpy(dtype=float),
        previsoes["horizonte"].to_numpy(dtype=float),
        atol=0,
        rtol=0
    ):
        raise ValueError(
            "Existem previsões com horizontes incorretos."
        )

    return True


def resumir_pontuacoes(previsoes):
    # Calcula as médias por horizonte e método.

    tabela = (
        previsoes
        .groupby(
            ["horizonte", "metodo"],
            as_index=False
        )
        .agg(
            previsoes_validas=("brier", "size"),
            brier_medio=("brier", "mean"),
            log_score_medio=("log_score", "mean"),
        )
    )

    tabela = tabela.sort_values(
        ["horizonte", "metodo"]
    ).reset_index(drop=True)

    return tabela


def comparar_metodos(tabela):
    # Compara Markov com persistência e climatologia.
    # Pontuações menores representam previsões melhores.

    registros = []

    for h in HORIZONTES:

        dados = tabela[
            tabela["horizonte"] == h
        ]

        if set(dados["metodo"]) != set(METODOS):
            raise ValueError(
                f"Faltam métodos no horizonte {h}."
            )

        resultados = {
            linha["metodo"]: linha
            for _, linha in dados.iterrows()
        }

        markov = resultados["markov"]

        for referencia in [
            "persistencia",
            "climatologia",
        ]:

            outro = resultados[referencia]

            if (
                markov["previsoes_validas"]
                != outro["previsoes_validas"]
            ):
                raise ValueError(
                    "Os métodos não usaram os mesmos pares."
                )

            delta_brier = (
                markov["brier_medio"]
                - outro["brier_medio"]
            )

            delta_log = (
                markov["log_score_medio"]
                - outro["log_score_medio"]
            )

            registros.append({
                "horizonte": h,
                "referencia": referencia,
                "previsoes_validas": int(
                    markov["previsoes_validas"]
                ),
                "delta_brier_markov_menos_referencia": delta_brier,
                "delta_log_markov_menos_referencia": delta_log,
                "markov_melhor_brier": bool(delta_brier < 0),
                "markov_melhor_log": bool(delta_log < 0),
            })

    return pd.DataFrame(registros)


def salvar_matriz(nome, descricao, matriz):
    # Salva uma matriz 4x4 com os rótulos do projeto.

    tabela = pd.DataFrame(
        matriz,
        index=[
            f"origem_{i}"
            for i in NIVEIS
        ],
        columns=[
            f"destino_{i}"
            for i in NIVEIS
        ]
    )

    tabela.to_csv(
        PASTA_TABELAS / f"e7_{nome}_{descricao}.csv",
        float_format="%.15g"
    )


def salvar_distribuicao_treino(nome, pi):
    # Salva a climatologia estimada com dados de treino.

    tabela = pd.DataFrame({
        "nivel": NIVEIS,
        "pi_treino": pi,
    })

    tabela.to_csv(
        PASTA_TABELAS / f"e7_{nome}_pi_treino.csv",
        index=False,
        float_format="%.15g"
    )


def grafico_2024(nome, previsoes):
    # Mostra a probabilidade prevista de nível 4 para h=4.
    # O eixo inferior representa a data-alvo.
    # O eixo superior representa a data da previsão.

    dados = previsoes[
        (previsoes["metodo"] == "markov")
        & (previsoes["horizonte"] == 4)
        & (previsoes["ano_previsao"] == ANO_GRAFICO)
        & (previsoes["ano_alvo"] == ANO_GRAFICO)
    ].copy()

    if dados.empty:
        print(
            f"Sem previsões válidas de 2024 para {nome}."
        )
        return False

    dados = dados.sort_values("data_alvo")

    datas_alvo = pd.to_datetime(
        dados["data_alvo"]
    )

    probabilidades = dados[
        "p_nivel_4"
    ].to_numpy(dtype=float)

    observados = (
        dados["nivel_observado"].to_numpy(dtype=int) == 4
    ).astype(int)

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    ax.plot(
        datas_alvo,
        probabilidades,
        linestyle="-",
        marker="o",
        color="black",
        linewidth=1.5,
        markersize=4,
        label="Probabilidade prevista do nível 4",
    )

    ax.step(
        datas_alvo,
        observados,
        where="mid",
        linestyle="--",
        color="gray",
        linewidth=1.6,
        label="Nível 4 observado (0 ou 1)",
    )

    ax.scatter(
        datas_alvo,
        observados,
        marker="s",
        s=20,
        color="gray",
    )

    ax.set_title(
        f"Previsão do alerta vermelho em 2024 - {NOMES[nome]}"
    )

    ax.set_xlabel(
        "Semana-alvo: data em que o nível foi observado"
    )

    ax.set_ylabel(
        "Probabilidade prevista / ocorrência observada"
    )

    ax.set_ylim(-0.05, 1.05)

    ax.xaxis.set_major_locator(
        mdates.MonthLocator(interval=2)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m/%Y")
    )

    # Eixo superior: a previsão foi emitida 28 dias antes.
    # Matplotlib representa datas como números em dias.
    eixo_previsao = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: x - 28,
            lambda x: x + 28,
        )
    )

    eixo_previsao.set_xlabel(
        "Data da previsão: 4 semanas antes da semana-alvo"
    )

    eixo_previsao.xaxis.set_major_locator(
        mdates.MonthLocator(interval=2)
    )

    eixo_previsao.xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m/%Y")
    )

    ax.grid(
        True,
        linestyle=":",
        alpha=0.35
    )

    ax.legend(loc="upper right")

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        PASTA_FIGURAS / f"e7_{nome}_previsao_2024_h4.png",
        dpi=300
    )

    plt.close(fig)

    return True


def calcular_meia_vida_treino(P_treino):
    # Calcula a meia-vida espectral da matriz de treino.

    autovalores = np.linalg.eigvals(P_treino)

    modulos = np.sort(
        np.abs(autovalores)
    )[::-1]

    lambda2 = float(modulos[1])

    if lambda2 <= 0:
        meia_vida = 0.0

    elif lambda2 >= 1:
        meia_vida = np.inf

    else:
        meia_vida = float(
            np.log(0.5) / np.log(lambda2)
        )

    return lambda2, meia_vida


def analisar_localidade(nome, codigo):
    # Executa treinamento e avaliação sem vazamento temporal.

    print()
    print("=" * 65)
    print(f"ETAPA 7 - {NOMES[nome].upper()}")
    print("=" * 65)

    serie = carregar_serie(codigo)

    treino, teste = separar_treino_teste(serie)

    if treino.empty or teste.empty:
        raise ValueError(
            f"Treino ou teste sem registros em {nome}."
        )

    # Estima exclusivamente com 2015-2022.
    modelo = estimar_matriz_treino(treino)

    P_treino = modelo["P_treino"]
    pi_treino = modelo["pi_treino"]

    # Calcula P_treino^h para os três horizontes.
    potencias = calcular_potencias_treino(
        P_treino
    )

    # Todas as previsões são avaliadas em 2023-2025.
    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi_treino
    )

    verificar_previsoes(previsoes)

    # Tabela de desempenho completo.
    comparacao = resumir_pontuacoes(
        previsoes
    )

    comparacao_metodos = comparar_metodos(
        comparacao
    )

    # Avaliação específica das semanas-alvo de 2024.
    previsoes_2024 = previsoes[
        previsoes["ano_alvo"] == ANO_GRAFICO
    ].copy()

    comparacao_2024 = resumir_pontuacoes(
        previsoes_2024
    )

    comparacao_metodos_2024 = comparar_metodos(
        comparacao_2024
    )

    # Meia-vida da matriz treinada.
    lambda2, meia_vida = calcular_meia_vida_treino(
        P_treino
    )

    # Salva a matriz de contagens e a matriz treinada.
    salvar_matriz(
        nome,
        "contagens_treino",
        modelo["C"]
    )

    salvar_matriz(
        nome,
        "P_treino",
        P_treino
    )

    salvar_distribuicao_treino(
        nome,
        pi_treino
    )

    # Salva cada previsão com data de emissão e data-alvo.
    previsoes.to_csv(
        PASTA_TABELAS / f"e7_{nome}_previsoes.csv",
        index=False,
        float_format="%.15g",
        date_format="%Y-%m-%d"
    )

    comparacao.to_csv(
        PASTA_TABELAS / f"e7_{nome}_comparacao.csv",
        index=False,
        float_format="%.15g"
    )

    comparacao_metodos.to_csv(
        PASTA_TABELAS / f"e7_{nome}_comparacao_metodos.csv",
        index=False,
        float_format="%.15g"
    )

    comparacao_2024.to_csv(
        PASTA_TABELAS / f"e7_{nome}_comparacao_2024.csv",
        index=False,
        float_format="%.15g"
    )

    comparacao_metodos_2024.to_csv(
        PASTA_TABELAS / f"e7_{nome}_comparacao_metodos_2024.csv",
        index=False,
        float_format="%.15g"
    )

    # Registra as datas efetivas do conjunto de treino.
    auditoria = {
        "localidade": nome,
        "codigo_ibge": codigo,
        "treino_ano_inicial": TREINO_INICIAL,
        "treino_ano_final": TREINO_FINAL,
        "teste_ano_inicial": TESTE_INICIAL,
        "teste_ano_final": TESTE_FINAL,
        "registros_validos_treino": len(treino),
        "registros_validos_teste": len(teste),
        "transicoes_treino": modelo["transicoes_treino"],
        "segmentos_treino": modelo["segmentos_treino"],
        "primeira_data_treino": treino["data_iniSE"].min(),
        "ultima_data_treino": treino["data_iniSE"].max(),
        "primeira_data_teste": teste["data_iniSE"].min(),
        "ultima_data_teste": teste["data_iniSE"].max(),
        "alpha_laplace": ALFA,
        "piso_log": PISO_LOG,
        "lambda2_treino": lambda2,
        "meia_vida_treino": meia_vida,
        "previsoes_validas_total": len(previsoes),
        "verificacao_probabilidades": True,
        "verificacao_sem_vazamento": True,
    }

    # Salva rastreabilidade do treinamento.
    pd.DataFrame([
        auditoria
    ]).to_csv(
        PASTA_TABELAS / f"e7_{nome}_auditoria_treino.csv",
        index=False,
        float_format="%.15g",
        date_format="%Y-%m-%d"
    )

    # Gera o gráfico referente a 2024.
    grafico_gerado = grafico_2024(
        nome,
        previsoes
    )

    print()
    print("Período de treinamento: 2015-2022")
    print("Período de avaliação: 2023-2025")

    print(
        f"Registros válidos de treino: {len(treino)}"
    )

    print(
        f"Transições utilizadas no treino: "
        f"{modelo['transicoes_treino']}"
    )

    print()
    print("Matriz P_treino:")
    print(
        np.round(P_treino, 6)
    )

    print()
    print("Distribuição estacionária de treino:")
    print(
        np.round(pi_treino, 6)
    )

    print()
    print("Resultados de avaliação:")
    print(
        comparacao.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print()
    print("Comparação com as referências:")
    print(
        comparacao_metodos.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print()
    print("Resultados específicos de 2024:")
    print(
        comparacao_2024.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print()
    print(f"|lambda2| de treino: {lambda2:.6f}")
    print(f"Meia-vida de treino: {meia_vida:.6f} semanas")
    print("Horizonte máximo avaliado: 8 semanas")

    print()
    print(
        f"Gráfico de 2024 gerado: {grafico_gerado}"
    )

    return {
        "localidade": nome,
        "codigo_ibge": codigo,
        "transicoes_treino": modelo["transicoes_treino"],
        "lambda2_treino": lambda2,
        "meia_vida_treino": meia_vida,
        "horizonte_maximo": max(HORIZONTES),
        "previsoes_validas_total": len(previsoes),
        "grafico_2024_gerado": grafico_gerado,
    }


def executar():
    # Executa a Etapa 7 para Serra e Vila Velha.

    PASTA_TABELAS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_FIGURAS.mkdir(
        parents=True,
        exist_ok=True
    )

    resumos = []

    for nome, codigo in LOCALIDADES.items():

        resumo = analisar_localidade(
            nome,
            codigo
        )

        resumos.append(resumo)

    pd.DataFrame(resumos).to_csv(
        PASTA_TABELAS / "e7_resumo.csv",
        index=False,
        float_format="%.15g"
    )

    # Reúne as comparações dos dois municípios.
    comparacoes = []

    comparacoes_2024 = []

    for nome in LOCALIDADES:

        tabela = pd.read_csv(
            PASTA_TABELAS / f"e7_{nome}_comparacao.csv"
        )

        tabela.insert(
            0,
            "localidade",
            nome
        )

        comparacoes.append(tabela)

        tabela_2024 = pd.read_csv(
            PASTA_TABELAS / f"e7_{nome}_comparacao_2024.csv"
        )

        tabela_2024.insert(
            0,
            "localidade",
            nome
        )

        comparacoes_2024.append(
            tabela_2024
        )

    pd.concat(
        comparacoes,
        ignore_index=True
    ).to_csv(
        PASTA_TABELAS / "e7_comparacao_geral.csv",
        index=False,
        float_format="%.15g"
    )

    pd.concat(
        comparacoes_2024,
        ignore_index=True
    ).to_csv(
        PASTA_TABELAS / "e7_comparacao_2024_geral.csv",
        index=False,
        float_format="%.15g"
    )

    print()
    print("=" * 65)
    print("ETAPA 7 CONCLUÍDA")
    print("=" * 65)

    print()
    print("Treinamento: 2015-2022")
    print("Avaliação: 2023-2025")
    print("Horizontes: 1, 4 e 8 semanas")

    print()
    print("Resultados salvos em:")
    print("results/tabelas/")
    print("results/figuras/")


if __name__ == "__main__":
    executar()


# [/IA]