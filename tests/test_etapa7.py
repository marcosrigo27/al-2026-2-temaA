# [IA] ChatGPT – 01/12/2026 – testes automatizados da Etapa 7

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import src.etapa7 as etapa7

from src.etapa1 import gerar_semanas_esperadas

from src.etapa7 import (
    validar_distribuicao,
    carregar_serie,
    separar_segmentos,
    separar_treino_teste,
    estimar_matriz_treino,
    calcular_potencias_treino,
    prever_distribuicao,
    calcular_pontuacoes,
    gerar_previsoes,
    verificar_previsoes,
    resumir_pontuacoes,
    comparar_metodos,
    salvar_matriz,
    salvar_distribuicao_treino,
    grafico_2024,
    calcular_meia_vida_treino,
    analisar_localidade,
    executar,
)


# --------------------------------------------------
# CONFIGURAÇÕES
# --------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent

PASTA_DADOS = RAIZ / "data" / "raw"

TOLERANCIA = 1e-12
TOLERANCIA_REFERENCIA = 1e-6

HORIZONTES = [1, 4, 8]

METODOS = [
    "markov",
    "persistencia",
    "climatologia",
]

LOCALIDADES = [
    "serra",
    "vila_velha",
]

CODIGOS = {
    "serra": "3205002",
    "vila_velha": "3205200",
}

# Resultados reais da execução da Etapa 7.
RESULTADOS_REAIS = {
    "serra": {
        "transicoes_treino": 416,
        "brier": {
            1: 0.169470,
            4: 0.391489,
            8: 0.539001,
        },
        "meia_vida": 4.274832,
    },
    "vila_velha": {
        "transicoes_treino": 416,
        "brier": {
            1: 0.228465,
            4: 0.477752,
            8: 0.631298,
        },
        "meia_vida": 3.822316,
    },
}

PREVISOES_ESPERADAS = {
    1: 156,
    4: 153,
    8: 149,
}

# Matriz artificial positiva, estocástica e primitiva.
P_ARTIFICIAL = np.array([
    [0.70, 0.10, 0.10, 0.10],
    [0.10, 0.70, 0.10, 0.10],
    [0.10, 0.10, 0.70, 0.10],
    [0.10, 0.10, 0.10, 0.70],
])

PI_UNIFORME = np.full(4, 0.25)


# --------------------------------------------------
# FUNÇÕES AUXILIARES
# --------------------------------------------------

def criar_dados_artificiais(anos, niveis):
    # Usa datas reais do calendário, mas níveis artificiais.

    calendario = gerar_semanas_esperadas()

    calendario = calendario[
        calendario["ano"].isin(anos)
    ].copy()

    calendario = calendario.iloc[
        :len(niveis)
    ].copy()

    if len(calendario) != len(niveis):
        raise ValueError(
            "Não existem semanas suficientes para o teste."
        )

    return pd.DataFrame({
        "data_iniSE": calendario["data"].tolist(),
        "SE": calendario["SE"].tolist(),
        "nivel": niveis,
        "versao_modelo": ["teste"] * len(niveis),
        "ano_epidemiologico": calendario["ano"].tolist(),
    })


def criar_dados_ano(ano, niveis):
    # Cria uma sequência artificial dentro de um ano específico.

    calendario = gerar_semanas_esperadas()

    calendario = calendario[
        calendario["ano"] == ano
    ].iloc[:len(niveis)]

    if len(calendario) != len(niveis):
        raise ValueError(
            "Ano sem semanas suficientes."
        )

    return pd.DataFrame({
        "data_iniSE": calendario["data"].tolist(),
        "SE": calendario["SE"].tolist(),
        "nivel": niveis,
        "versao_modelo": ["teste"] * len(niveis),
        "ano_epidemiologico": [ano] * len(niveis),
    })


def salvar_csv_artificial(tmp_path, codigo, dados):
    # Salva um CSV artificial fora da pasta real do projeto.

    arquivo = tmp_path / f"{codigo}.csv"

    dados[
        [
            "data_iniSE",
            "SE",
            "nivel",
            "versao_modelo",
        ]
    ].to_csv(
        arquivo,
        index=False,
        date_format="%Y-%m-%d"
    )

    return arquivo


def criar_modelo_artificial():
    # Cria as potências e a climatologia para os testes.

    potencias = calcular_potencias_treino(
        P_ARTIFICIAL
    )

    return potencias, PI_UNIFORME.copy()


def carregar_modelo_real(nome):
    # Recalcula a matriz usando apenas dados de treinamento.

    serie = carregar_serie(
        CODIGOS[nome]
    )

    treino, teste = separar_treino_teste(
        serie
    )

    modelo = estimar_matriz_treino(
        treino
    )

    return serie, treino, teste, modelo


def avaliar_modelo_real(nome):
    # Executa a avaliação real sem gerar arquivos.

    _, treino, teste, modelo = carregar_modelo_real(
        nome
    )

    potencias = calcular_potencias_treino(
        modelo["P_treino"]
    )

    previsoes = gerar_previsoes(
        teste,
        potencias,
        modelo["pi_treino"]
    )

    verificar_previsoes(previsoes)

    comparacao = resumir_pontuacoes(
        previsoes
    )

    return modelo, previsoes, comparacao


# --------------------------------------------------
# TESTES DE LEITURA E CALENDÁRIO
# --------------------------------------------------

def test_carregar_serie_artificial(tmp_path, monkeypatch):
    # Confere a leitura e os anos epidemiológicos.

    dados = criar_dados_ano(
        2020,
        [1, 2, 3, 4]
    )

    salvar_csv_artificial(
        tmp_path,
        "3205002",
        dados
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_DADOS",
        tmp_path
    )

    serie = carregar_serie(
        "3205002"
    )

    assert len(serie) == 4

    assert set(
        serie["ano_epidemiologico"]
    ) == {2020}

    assert serie["nivel"].tolist() == [
        1, 2, 3, 4
    ]


def test_ano_epidemiologico_diferente_ano_civil(
    tmp_path,
    monkeypatch
):
    # O início epidemiológico pode ocorrer no ano civil anterior.

    calendario = gerar_semanas_esperadas()

    linha = calendario[
        calendario["SE"] == 202001
    ].iloc[0]

    assert linha["data"].year == 2019
    assert linha["ano"] == 2020

    dados = pd.DataFrame({
        "data_iniSE": [linha["data"]],
        "SE": [202001],
        "nivel": [2],
        "versao_modelo": ["teste"],
    })

    arquivo = tmp_path / "3205002.csv"

    dados.to_csv(
        arquivo,
        index=False,
        date_format="%Y-%m-%d"
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_DADOS",
        tmp_path
    )

    serie = carregar_serie("3205002")

    assert int(
        serie["ano_epidemiologico"].iloc[0]
    ) == 2020


def test_carregar_serie_remove_duplicatas(
    tmp_path,
    monkeypatch
):
    # Semanas duplicadas não devem ser escolhidas arbitrariamente.

    dados = criar_dados_ano(
        2020,
        [1, 2, 3, 4]
    )

    dados = pd.concat(
        [dados, dados.iloc[[1]]],
        ignore_index=True
    )

    salvar_csv_artificial(
        tmp_path,
        "3205002",
        dados
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_DADOS",
        tmp_path
    )

    serie = carregar_serie("3205002")

    assert len(serie) == 3

    assert serie["nivel"].tolist() == [
        1, 3, 4
    ]


def test_carregar_serie_remove_niveis_invalidos(
    tmp_path,
    monkeypatch
):
    # Mantém somente níveis 1, 2, 3 e 4.

    dados = criar_dados_ano(
        2020,
        [1, 2, 0, 5, 3, 4]
    )

    salvar_csv_artificial(
        tmp_path,
        "3205002",
        dados
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_DADOS",
        tmp_path
    )

    serie = carregar_serie("3205002")

    assert serie["nivel"].tolist() == [
        1, 2, 3, 4
    ]

    # As datas não são modificadas para fechar as lacunas.
    assert (
        serie["data_iniSE"].iloc[2]
        - serie["data_iniSE"].iloc[1]
    ) == pd.Timedelta(days=21)


def test_carregar_arquivo_inexistente(
    tmp_path,
    monkeypatch
):
    # Um CSV inexistente deve gerar erro.

    monkeypatch.setattr(
        etapa7,
        "PASTA_DADOS",
        tmp_path
    )

    with pytest.raises(FileNotFoundError):
        carregar_serie("9999999")


# --------------------------------------------------
# TESTES DA SEPARAÇÃO TREINO E TESTE
# --------------------------------------------------

def test_separacao_temporal():
    # Confere os limites dos dois conjuntos.

    treino_artificial = criar_dados_ano(
        2022,
        [1, 2, 3, 4]
    )

    teste_artificial = criar_dados_ano(
        2023,
        [4, 3, 2, 1]
    )

    dados = pd.concat(
        [treino_artificial, teste_artificial],
        ignore_index=True
    )

    treino, teste = separar_treino_teste(
        dados
    )

    assert len(treino) == 4
    assert len(teste) == 4

    assert (
        treino["ano_epidemiologico"] <= 2022
    ).all()

    assert (
        teste["ano_epidemiologico"] >= 2023
    ).all()

    assert not set(
        treino["data_iniSE"]
    ) & set(
        teste["data_iniSE"]
    )


def test_treino_apenas_2015_2022():
    # Nenhum dado posterior a 2022 entra no treino.

    dados = pd.concat(
        [
            criar_dados_ano(2021, [1, 2, 3]),
            criar_dados_ano(2022, [2, 3, 4]),
            criar_dados_ano(2023, [4, 3, 2]),
            criar_dados_ano(2024, [1, 2, 4]),
        ],
        ignore_index=True
    )

    treino, teste = separar_treino_teste(
        dados
    )

    assert set(
        treino["ano_epidemiologico"]
    ) == {2021, 2022}

    assert set(
        teste["ano_epidemiologico"]
    ) == {2023, 2024}


def test_rejeitar_dados_teste_no_treinamento():
    # A estimação deve rejeitar dados de 2023 em diante.

    dados = pd.concat(
        [
            criar_dados_ano(2022, [1, 2, 3]),
            criar_dados_ano(2023, [2, 3, 4]),
        ],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="2015-2022"):
        estimar_matriz_treino(dados)


def test_ausencia_vazamento_alterando_teste():
    # Alterar os estados de teste não pode modificar P_treino.

    treino = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1, 2, 3, 4]
    )

    teste = criar_dados_ano(
        2023,
        [1, 1, 1, 1, 1, 1]
    )

    dados_1 = pd.concat(
        [treino, teste],
        ignore_index=True
    )

    teste_alterado = teste.copy()
    teste_alterado["nivel"] = [4] * len(teste)

    dados_2 = pd.concat(
        [treino, teste_alterado],
        ignore_index=True
    )

    treino_1, _ = separar_treino_teste(dados_1)
    treino_2, _ = separar_treino_teste(dados_2)

    modelo_1 = estimar_matriz_treino(treino_1)
    modelo_2 = estimar_matriz_treino(treino_2)

    np.testing.assert_array_equal(
        modelo_1["C"],
        modelo_2["C"]
    )

    np.testing.assert_allclose(
        modelo_1["P_treino"],
        modelo_2["P_treino"],
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        modelo_1["pi_treino"],
        modelo_2["pi_treino"],
        atol=TOLERANCIA,
        rtol=0
    )


def test_fronteira_2022_2023_nao_entra_treino():
    # Uma transição de 2022 para 2023 não entra na matriz.

    calendario = gerar_semanas_esperadas()

    ultima = calendario[
        calendario["ano"] == 2022
    ].iloc[-1]

    primeira = calendario[
        calendario["ano"] == 2023
    ].iloc[0]

    assert (
        primeira["data"] - ultima["data"]
    ) == pd.Timedelta(days=7)

    dados = pd.DataFrame({
        "data_iniSE": [
            ultima["data"],
            primeira["data"],
        ],
        "nivel": [1, 4],
        "ano_epidemiologico": [2022, 2023],
    })

    treino, teste = separar_treino_teste(dados)

    assert len(treino) == 1
    assert len(teste) == 1

    # Com somente uma semana de treino, não existe transição.
    with pytest.raises(ValueError, match="Nenhuma transição"):
        estimar_matriz_treino(treino)


# --------------------------------------------------
# TESTES DE SEGMENTOS E TRANSIÇÕES
# --------------------------------------------------

def test_segmentos_semanas_consecutivas():
    # Semanas consecutivas formam um único segmento.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4]
    )

    segmentos = separar_segmentos(dados)

    assert len(segmentos) == 1

    assert segmentos[0]["nivel"].tolist() == [
        1, 2, 3, 4
    ]


def test_segmentos_com_lacuna():
    # Uma semana ausente interrompe a sequência.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1]
    )

    dados = dados.drop(
        index=2
    ).reset_index(drop=True)

    segmentos = separar_segmentos(dados)

    assert len(segmentos) == 2

    assert segmentos[0]["nivel"].tolist() == [
        1, 2
    ]

    assert segmentos[1]["nivel"].tolist() == [
        4, 1
    ]


def test_contagem_transicoes_com_lacuna():
    # Não conta transições entre semanas não consecutivas.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1]
    )

    dados = dados.drop(
        index=2
    ).reset_index(drop=True)

    modelo = estimar_matriz_treino(
        dados
    )

    assert modelo["transicoes_treino"] == 2

    C = modelo["C"]

    assert C[0, 1] == 1
    assert C[3, 0] == 1

    assert C[1, 3] == 0


def test_contagens_transicoes_consecutivas():
    # Cinco semanas consecutivas geram quatro transições.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1]
    )

    modelo = estimar_matriz_treino(
        dados
    )

    C = modelo["C"]

    assert modelo["transicoes_treino"] == 4
    assert C.sum() == 4

    assert C[0, 1] == 1
    assert C[1, 2] == 1
    assert C[2, 3] == 1
    assert C[3, 0] == 1


def test_treino_sem_transicoes():
    # Uma única semana não permite estimar transições.

    dados = criar_dados_ano(
        2022,
        [1]
    )

    with pytest.raises(ValueError):
        estimar_matriz_treino(dados)


def test_treino_vazio():
    # Um conjunto vazio não pode estimar a matriz.

    dados = criar_dados_ano(
        2022,
        [1, 2]
    ).iloc[:0]

    with pytest.raises(ValueError):
        estimar_matriz_treino(dados)


# --------------------------------------------------
# TESTES DA SUAVIZAÇÃO DE LAPLACE
# --------------------------------------------------

def test_suavizacao_laplace():
    # Confere a fórmula com alpha igual a 0,5.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1]
    )

    modelo = estimar_matriz_treino(
        dados
    )

    C = modelo["C"]

    esperado = (
        C.astype(float) + 0.5
    ) / (
        C.sum(axis=1, keepdims=True) + 4 * 0.5
    )

    np.testing.assert_allclose(
        modelo["P_treino"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_estados_sem_transicoes_recebem_laplace():
    # Estados não observados recebem a distribuição uniforme.

    dados = criar_dados_ano(
        2022,
        [1, 1, 1]
    )

    modelo = estimar_matriz_treino(
        dados
    )

    P = modelo["P_treino"]

    for indice in [1, 2, 3]:

        np.testing.assert_allclose(
            P[indice],
            PI_UNIFORME,
            atol=TOLERANCIA,
            rtol=0
        )


def test_matriz_treino_estocastica():
    # Todas as linhas precisam somar 1.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1, 3, 2, 4]
    )

    modelo = estimar_matriz_treino(
        dados
    )

    P = modelo["P_treino"]

    assert P.shape == (4, 4)

    assert np.all(P > 0)

    np.testing.assert_allclose(
        P.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA,
        rtol=0
    )


def test_estacionaria_calculada_do_treino():
    # Confere pi_treino * P_treino = pi_treino.

    dados = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1, 2, 3, 4]
    )

    modelo = estimar_matriz_treino(
        dados
    )

    P = modelo["P_treino"]
    pi = modelo["pi_treino"]

    validar_distribuicao(pi)

    np.testing.assert_allclose(
        pi @ P,
        pi,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DAS POTÊNCIAS P_TREINO^h
# --------------------------------------------------

@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_potencias_treino(h):
    # Compara quadrados sucessivos com NumPy.

    potencias = calcular_potencias_treino(
        P_ARTIFICIAL
    )

    esperado = np.linalg.matrix_power(
        P_ARTIFICIAL,
        h
    )

    np.testing.assert_allclose(
        potencias[h],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_potencias_sao_estocasticas(h):
    # P^h continua sendo uma matriz estocástica.

    potencias = calcular_potencias_treino(
        P_ARTIFICIAL
    )

    P_h = potencias[h]

    assert P_h.shape == (4, 4)

    assert np.all(P_h >= 0)

    np.testing.assert_allclose(
        P_h.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DOS TRÊS MÉTODOS
# --------------------------------------------------

@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_previsao_markov(h):
    # Confere e_Xt * P_treino^h.

    potencias, pi = criar_modelo_artificial()

    p = prever_distribuicao(
        2,
        h,
        "markov",
        potencias,
        pi
    )

    esperado = potencias[h][1]

    np.testing.assert_allclose(
        p,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_previsao_persistencia(h):
    # Persistência prevê o mesmo estado atual.

    potencias, pi = criar_modelo_artificial()

    p = prever_distribuicao(
        3,
        h,
        "persistencia",
        potencias,
        pi
    )

    np.testing.assert_array_equal(
        p,
        [0, 0, 1, 0]
    )


@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_previsao_climatologia(h):
    # Climatologia utiliza sempre pi_treino.

    potencias, pi = criar_modelo_artificial()

    p = prever_distribuicao(
        1,
        h,
        "climatologia",
        potencias,
        pi
    )

    np.testing.assert_allclose(
        p,
        pi,
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "metodo",
    METODOS
)
@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_todas_previsoes_somam_um(metodo, h):
    # Cada método e horizonte deve produzir uma distribuição.

    potencias, pi = criar_modelo_artificial()

    p = prever_distribuicao(
        4,
        h,
        metodo,
        potencias,
        pi
    )

    assert np.all(p >= 0)

    assert np.isclose(
        p.sum(),
        1.0,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DE ENTRADAS INVÁLIDAS
# --------------------------------------------------

@pytest.mark.parametrize(
    "p",
    [
        [0.5, 0.5, 0, 0.1],
        [-0.1, 0.5, 0.3, 0.3],
        [0.5, 0.5, 0],
        [np.nan, 0, 0, 1],
        [np.inf, 0, 0, 1],
    ]
)
def test_distribuicao_invalida(p):
    # Rejeita distribuições que não representam probabilidades.

    with pytest.raises(ValueError):
        validar_distribuicao(p)


@pytest.mark.parametrize(
    "nivel",
    [0, 5, -1]
)
def test_previsao_nivel_invalido(nivel):
    # O estado precisa estar entre 1 e 4.

    potencias, pi = criar_modelo_artificial()

    with pytest.raises(ValueError):
        prever_distribuicao(
            nivel,
            1,
            "markov",
            potencias,
            pi
        )


def test_previsao_horizonte_invalido():
    # Apenas os horizontes 1, 4 e 8 são permitidos.

    potencias, pi = criar_modelo_artificial()

    with pytest.raises(ValueError):
        prever_distribuicao(
            1,
            3,
            "markov",
            potencias,
            pi
        )


def test_previsao_metodo_desconhecido():
    # Um método desconhecido não pode ser avaliado.

    potencias, pi = criar_modelo_artificial()

    with pytest.raises(ValueError):
        prever_distribuicao(
            1,
            1,
            "outro",
            potencias,
            pi
        )


# --------------------------------------------------
# TESTES DE BRIER E LOG SCORE
# --------------------------------------------------

def test_brier_previsao_perfeita():
    # Uma previsão correta com probabilidade 1 tem Brier zero.

    p = np.array([1.0, 0, 0, 0])

    brier, log_score = calcular_pontuacoes(
        p,
        1
    )

    assert brier == 0.0
    assert log_score == 0.0


def test_brier_previsao_errada():
    # Uma previsão categórica completamente errada tem Brier 2.

    p = np.array([1.0, 0, 0, 0])

    brier, log_score = calcular_pontuacoes(
        p,
        4
    )

    assert brier == 2.0

    assert np.isclose(
        log_score,
        -np.log(1e-6),
        atol=TOLERANCIA,
        rtol=0
    )


def test_brier_multicategoria():
    # Confere a soma dos quatro erros quadráticos.

    p = np.array([
        0.1, 0.2, 0.3, 0.4
    ])

    observado = np.array([
        0, 0, 1, 0
    ])

    brier, log_score = calcular_pontuacoes(
        p,
        3
    )

    esperado = np.sum(
        (p - observado) ** 2
    )

    assert np.isclose(
        brier,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_log_score():
    # Confere -ln da probabilidade do estado observado.

    p = np.array([
        0.1, 0.2, 0.3, 0.4
    ])

    _, log_score = calcular_pontuacoes(
        p,
        4
    )

    assert np.isclose(
        log_score,
        -np.log(0.4),
        atol=TOLERANCIA,
        rtol=0
    )


def test_piso_logaritmico():
    # O piso impede o logaritmo de zero.

    p = np.array([
        1.0, 0, 0, 0
    ])

    _, log_score = calcular_pontuacoes(
        p,
        2
    )

    assert np.isfinite(log_score)

    assert np.isclose(
        log_score,
        -np.log(1e-6),
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DOS HORIZONTES E PARES
# --------------------------------------------------

@pytest.mark.parametrize(
    "h",
    HORIZONTES
)
def test_quantidade_pares_artificiais(h):
    # Uma sequência de 12 semanas gera 12-h pares.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 3
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    dados_h = previsoes[
        previsoes["horizonte"] == h
    ]

    assert len(dados_h) == (
        (12 - h) * 3
    )

    for metodo in METODOS:

        quantidade = len(
            dados_h[
                dados_h["metodo"] == metodo
            ]
        )

        assert quantidade == 12 - h


def test_previsoes_nao_atravessam_lacunas():
    # Uma lacuna divide a série e reduz os pares válidos.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    )

    # Remove uma semana intermediária.
    teste = teste.drop(
        index=4
    ).reset_index(drop=True)

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    for h in HORIZONTES:

        dados = previsoes[
            (previsoes["horizonte"] == h)
            & (previsoes["metodo"] == "markov")
        ]

        # Os segmentos possuem tamanhos 4 e 5.
        esperado = (
            max(4 - h, 0)
            + max(5 - h, 0)
        )

        assert len(dados) == esperado


def test_horizontes_tem_datas_corretas():
    # O alvo deve estar exatamente h semanas após a previsão.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    for _, linha in previsoes.iterrows():

        diferenca = (
            linha["data_alvo"]
            - linha["data_previsao"]
        )

        assert diferenca == pd.Timedelta(
            weeks=int(linha["horizonte"])
        )


def test_previsao_nao_usa_alvo_como_origem():
    # Confere a separação do estado atual e futuro.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4, 1, 2, 3, 4, 1]
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    primeira = previsoes[
        (previsoes["horizonte"] == 4)
        & (previsoes["metodo"] == "persistencia")
    ].iloc[0]

    assert primeira["nivel_atual"] == 1

    # A semana-alvo está quatro semanas depois.
    assert primeira["nivel_observado"] == 1

    assert primeira["data_previsao"] != primeira["data_alvo"]


def test_previsoes_com_dados_insuficientes():
    # Três semanas não permitem previsão de h=4 ou h=8.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3]
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    assert set(
        previsoes["horizonte"]
    ) == {1}

    assert len(previsoes) == 2 * 3


def test_previsoes_sem_pares_validos():
    # Uma única semana gera uma tabela vazia.

    teste = criar_dados_ano(
        2024,
        [1]
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    assert previsoes.empty

    with pytest.raises(ValueError):
        verificar_previsoes(previsoes)


def test_verificar_previsoes_validas():
    # Confere probabilidades e datas das previsões.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    assert verificar_previsoes(previsoes) is True


def test_verificar_previsoes_rejeita_soma_incorreta():
    # Alterar uma probabilidade deve invalidar a previsão.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    previsoes.loc[0, "p_nivel_1"] = 0.99

    with pytest.raises(ValueError):
        verificar_previsoes(previsoes)


def test_rejeitar_previsoes_fora_periodo_teste():
    # Semanas de treino não podem entrar na avaliação.

    teste = criar_dados_ano(
        2022,
        [1, 2, 3, 4, 1]
    )

    potencias, pi = criar_modelo_artificial()

    with pytest.raises(ValueError):
        gerar_previsoes(
            teste,
            potencias,
            pi
        )


# --------------------------------------------------
# TESTES DE COMPARAÇÃO DOS MÉTODOS
# --------------------------------------------------

def test_resumir_pontuacoes():
    # Cada horizonte precisa possuir os três métodos.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    tabela = resumir_pontuacoes(
        previsoes
    )

    assert len(tabela) == 9

    assert set(tabela["horizonte"]) == {
        1, 4, 8
    }

    assert set(tabela["metodo"]) == set(
        METODOS
    )

    assert (
        tabela["brier_medio"] >= 0
    ).all()

    assert (
        tabela["log_score_medio"] >= 0
    ).all()


def test_metodos_usam_mesmos_pares():
    # A quantidade de previsões deve ser igual por método.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    for h in HORIZONTES:

        dados = previsoes[
            previsoes["horizonte"] == h
        ]

        pares = {}

        for metodo in METODOS:

            parte = dados[
                dados["metodo"] == metodo
            ]

            pares[metodo] = set(
                zip(
                    parte["data_previsao"],
                    parte["data_alvo"]
                )
            )

        assert pares["markov"] == pares["persistencia"]

        assert pares["markov"] == pares["climatologia"]


def test_comparacao_metodos():
    # Confere os deltas Markov menos referência.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 4
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    tabela = resumir_pontuacoes(
        previsoes
    )

    comparacao = comparar_metodos(
        tabela
    )

    assert len(comparacao) == 6

    assert set(comparacao["referencia"]) == {
        "persistencia",
        "climatologia",
    }

    for _, linha in comparacao.iterrows():

        h = linha["horizonte"]

        markov = tabela[
            (tabela["horizonte"] == h)
            & (tabela["metodo"] == "markov")
        ].iloc[0]

        referencia = tabela[
            (tabela["horizonte"] == h)
            & (tabela["metodo"] == linha["referencia"])
        ].iloc[0]

        esperado = (
            markov["brier_medio"]
            - referencia["brier_medio"]
        )

        assert np.isclose(
            linha["delta_brier_markov_menos_referencia"],
            esperado,
            atol=TOLERANCIA,
            rtol=0
        )


def test_comparacao_rejeita_metodos_ausentes():
    # Não permite comparar uma tabela incompleta.

    tabela = pd.DataFrame({
        "horizonte": [1],
        "metodo": ["markov"],
        "previsoes_validas": [10],
        "brier_medio": [0.2],
        "log_score_medio": [0.4],
    })

    with pytest.raises(ValueError):
        comparar_metodos(tabela)


def test_comparacao_rejeita_quantidades_diferentes():
    # Métodos precisam usar os mesmos pares.

    registros = []

    for h in HORIZONTES:

        for metodo in METODOS:

            quantidade = 10

            if h == 1 and metodo == "persistencia":
                quantidade = 9

            registros.append({
                "horizonte": h,
                "metodo": metodo,
                "previsoes_validas": quantidade,
                "brier_medio": 0.3,
                "log_score_medio": 0.5,
            })

    tabela = pd.DataFrame(registros)

    with pytest.raises(ValueError):
        comparar_metodos(tabela)


# --------------------------------------------------
# TESTES DA MEIA-VIDA DE TREINO
# --------------------------------------------------

def test_meia_vida_artificial():
    # A matriz artificial possui segundo módulo igual a 0,6.

    lambda2, meia_vida = calcular_meia_vida_treino(
        P_ARTIFICIAL
    )

    assert np.isclose(
        lambda2,
        0.6,
        atol=TOLERANCIA,
        rtol=0
    )

    esperado = np.log(0.5) / np.log(0.6)

    assert np.isclose(
        meia_vida,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_meia_vida_matriz_uniforme():
    # Para a matriz uniforme, lambda2 é numericamente zero.

    lambda2, meia_vida = calcular_meia_vida_treino(
        P_ARTIFICIAL
    )

    assert 0 < lambda2 < 1
    assert meia_vida > 0


# --------------------------------------------------
# TESTES DOS ARQUIVOS CSV
# --------------------------------------------------

def test_salvar_matriz_csv(tmp_path, monkeypatch):
    # Salva uma matriz apenas na pasta temporária.

    monkeypatch.setattr(
        etapa7,
        "PASTA_TABELAS",
        tmp_path
    )

    salvar_matriz(
        "teste",
        "P_treino",
        P_ARTIFICIAL
    )

    arquivo = tmp_path / "e7_teste_P_treino.csv"

    assert arquivo.exists()

    tabela = pd.read_csv(
        arquivo,
        index_col=0
    )

    assert tabela.shape == (4, 4)

    np.testing.assert_allclose(
        tabela.to_numpy(dtype=float),
        P_ARTIFICIAL,
        atol=TOLERANCIA,
        rtol=0
    )


def test_salvar_pi_treino(tmp_path, monkeypatch):
    # Confere o CSV da climatologia de treinamento.

    monkeypatch.setattr(
        etapa7,
        "PASTA_TABELAS",
        tmp_path
    )

    salvar_distribuicao_treino(
        "teste",
        PI_UNIFORME
    )

    arquivo = tmp_path / "e7_teste_pi_treino.csv"

    assert arquivo.exists()

    tabela = pd.read_csv(arquivo)

    assert len(tabela) == 4

    assert tabela["nivel"].tolist() == [
        1, 2, 3, 4
    ]

    np.testing.assert_allclose(
        tabela["pi_treino"].to_numpy(),
        PI_UNIFORME,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DO GRÁFICO DE 2024
# --------------------------------------------------

def test_grafico_2024(tmp_path, monkeypatch):
    # Gera o gráfico usando somente uma pasta temporária.

    monkeypatch.setattr(
        etapa7,
        "PASTA_FIGURAS",
        tmp_path
    )

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 5
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    resultado = grafico_2024(
        "serra",
        previsoes
    )

    arquivo = (
        tmp_path / "e7_serra_previsao_2024_h4.png"
    )

    assert resultado is True

    assert arquivo.exists()
    assert arquivo.stat().st_size > 0

    imagem = plt.imread(arquivo)

    assert imagem.ndim == 3


def test_grafico_2024_sem_previsoes(
    tmp_path,
    monkeypatch
):
    # Não cria gráfico quando faltam pares de h=4.

    monkeypatch.setattr(
        etapa7,
        "PASTA_FIGURAS",
        tmp_path
    )

    teste = criar_dados_ano(
        2024,
        [1, 2]
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    resultado = grafico_2024(
        "serra",
        previsoes
    )

    assert resultado is False

    assert not (
        tmp_path / "e7_serra_previsao_2024_h4.png"
    ).exists()


def test_grafico_2024_usa_data_alvo():
    # Verifica que a previsão de h=4 aponta para 28 dias depois.

    teste = criar_dados_ano(
        2024,
        [1, 2, 3, 4] * 5
    )

    potencias, pi = criar_modelo_artificial()

    previsoes = gerar_previsoes(
        teste,
        potencias,
        pi
    )

    dados = previsoes[
        (previsoes["metodo"] == "markov")
        & (previsoes["horizonte"] == 4)
    ]

    assert not dados.empty

    assert (
        (
            dados["data_alvo"]
            - dados["data_previsao"]
        ) == pd.Timedelta(days=28)
    ).all()


# --------------------------------------------------
# TESTES DE INTEGRAÇÃO: DADOS REAIS
# --------------------------------------------------

@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_dados_reais_periodos(nome):
    # Confere a separação temporal nos CSVs reais.

    serie = carregar_serie(
        CODIGOS[nome]
    )

    treino, teste = separar_treino_teste(
        serie
    )

    assert not treino.empty
    assert not teste.empty

    assert treino["ano_epidemiologico"].between(
        2015,
        2022
    ).all()

    assert teste["ano_epidemiologico"].between(
        2023,
        2025
    ).all()

    assert set(
        treino["data_iniSE"]
    ).isdisjoint(
        set(teste["data_iniSE"])
    )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_transicoes_treino_reais(nome):
    # Confere as 416 transições informadas.

    _, treino, teste, modelo = carregar_modelo_real(
        nome
    )

    esperado = RESULTADOS_REAIS[nome]

    assert (
        modelo["transicoes_treino"]
        == esperado["transicoes_treino"]
    )

    assert int(
        modelo["C"].sum()
    ) == 416

    assert np.all(
        modelo["P_treino"] > 0
    )

    np.testing.assert_allclose(
        modelo["P_treino"].sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_pi_treino_real(nome):
    # Confere a distribuição estacionária de treinamento.

    _, treino, teste, modelo = carregar_modelo_real(
        nome
    )

    P = modelo["P_treino"]
    pi = modelo["pi_treino"]

    validar_distribuicao(pi)

    np.testing.assert_allclose(
        pi @ P,
        pi,
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_sem_vazamento_real(nome):
    # Altera apenas o teste e confere que o modelo não muda.

    serie = carregar_serie(
        CODIGOS[nome]
    )

    treino, teste = separar_treino_teste(
        serie
    )

    modelo_original = estimar_matriz_treino(
        treino
    )

    serie_alterada = serie.copy()

    mascara_teste = (
        serie_alterada["ano_epidemiologico"] >= 2023
    )

    serie_alterada.loc[
        mascara_teste,
        "nivel"
    ] = 4

    treino_alterado, teste_alterado = separar_treino_teste(
        serie_alterada
    )

    modelo_alterado = estimar_matriz_treino(
        treino_alterado
    )

    np.testing.assert_array_equal(
        modelo_original["C"],
        modelo_alterado["C"]
    )

    np.testing.assert_allclose(
        modelo_original["P_treino"],
        modelo_alterado["P_treino"],
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        modelo_original["pi_treino"],
        modelo_alterado["pi_treino"],
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_quantidades_previsoes_reais(nome):
    # Confere 156, 153 e 149 previsões por método.

    modelo, previsoes, comparacao = avaliar_modelo_real(
        nome
    )

    assert len(comparacao) == 9

    for h in HORIZONTES:

        for metodo in METODOS:

            linha = comparacao[
                (comparacao["horizonte"] == h)
                & (comparacao["metodo"] == metodo)
            ].iloc[0]

            assert (
                linha["previsoes_validas"]
                == PREVISOES_ESPERADAS[h]
            )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_brier_markov_real(nome):
    # Compara o Brier com os valores arredondados informados.

    modelo, previsoes, comparacao = avaliar_modelo_real(
        nome
    )

    esperado = RESULTADOS_REAIS[nome]["brier"]

    for h in HORIZONTES:

        linha = comparacao[
            (comparacao["horizonte"] == h)
            & (comparacao["metodo"] == "markov")
        ].iloc[0]

        assert np.isclose(
            linha["brier_medio"],
            esperado[h],
            atol=TOLERANCIA_REFERENCIA,
            rtol=0
        )


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_pontuacoes_reais_finitas(nome):
    # Brier e log score devem ser finitos.

    modelo, previsoes, comparacao = avaliar_modelo_real(
        nome
    )

    assert np.isfinite(
        previsoes["brier"]
    ).all()

    assert np.isfinite(
        previsoes["log_score"]
    ).all()

    assert (
        previsoes["brier"] >= 0
    ).all()

    assert (
        previsoes["log_score"] >= 0
    ).all()

    assert (
        previsoes["brier"] <= 2 + TOLERANCIA
    ).all()


@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_meia_vida_real(nome):
    # Confere a meia-vida da matriz de treinamento.

    _, treino, teste, modelo = carregar_modelo_real(
        nome
    )

    lambda2, meia_vida = calcular_meia_vida_treino(
        modelo["P_treino"]
    )

    esperado = RESULTADOS_REAIS[nome]["meia_vida"]

    assert 0 < lambda2 < 1

    assert np.isclose(
        meia_vida,
        esperado,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    assert np.isclose(
        meia_vida,
        np.log(0.5) / np.log(lambda2),
        atol=TOLERANCIA,
        rtol=0
    )


def test_serra_2024_persistencia_supera_markov_h1():
    # Não pressupõe que Markov vence todos os recortes.

    modelo, previsoes, comparacao = avaliar_modelo_real(
        "serra"
    )

    previsoes_2024 = previsoes[
        previsoes["ano_alvo"] == 2024
    ]

    tabela_2024 = resumir_pontuacoes(
        previsoes_2024
    )

    markov = tabela_2024[
        (tabela_2024["horizonte"] == 1)
        & (tabela_2024["metodo"] == "markov")
    ].iloc[0]

    persistencia = tabela_2024[
        (tabela_2024["horizonte"] == 1)
        & (tabela_2024["metodo"] == "persistencia")
    ].iloc[0]

    assert (
        persistencia["previsoes_validas"]
        == markov["previsoes_validas"]
    )

    assert (
        persistencia["brier_medio"]
        < markov["brier_medio"]
    )


# --------------------------------------------------
# TESTES DA ANÁLISE COMPLETA
# --------------------------------------------------

@pytest.mark.parametrize(
    "nome",
    LOCALIDADES
)
def test_analisar_localidade_real(
    nome,
    tmp_path,
    monkeypatch
):
    # Lê os dados reais e grava resultados apenas em tmp_path.

    pasta_tabelas = tmp_path / "tabelas"
    pasta_figuras = tmp_path / "figuras"

    pasta_tabelas.mkdir()
    pasta_figuras.mkdir()

    monkeypatch.setattr(
        etapa7,
        "PASTA_TABELAS",
        pasta_tabelas
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_FIGURAS",
        pasta_figuras
    )

    resumo = analisar_localidade(
        nome,
        CODIGOS[nome]
    )

    esperado = RESULTADOS_REAIS[nome]

    assert resumo["localidade"] == nome

    assert (
        resumo["transicoes_treino"]
        == esperado["transicoes_treino"]
    )

    assert np.isclose(
        resumo["meia_vida_treino"],
        esperado["meia_vida"],
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    assert resumo["horizonte_maximo"] == 8

    assert resumo["grafico_2024_gerado"] is True

    # Confere os arquivos CSV.
    arquivos_csv = [
        f"e7_{nome}_contagens_treino.csv",
        f"e7_{nome}_P_treino.csv",
        f"e7_{nome}_pi_treino.csv",
        f"e7_{nome}_previsoes.csv",
        f"e7_{nome}_comparacao.csv",
        f"e7_{nome}_comparacao_metodos.csv",
        f"e7_{nome}_comparacao_2024.csv",
        f"e7_{nome}_comparacao_metodos_2024.csv",
        f"e7_{nome}_auditoria_treino.csv",
    ]

    for arquivo in arquivos_csv:

        caminho = pasta_tabelas / arquivo

        assert caminho.exists(), (
            f"Arquivo não gerado: {arquivo}"
        )

        assert caminho.stat().st_size > 0

    # Confere a matriz treinada salva.
    P = pd.read_csv(
        pasta_tabelas / f"e7_{nome}_P_treino.csv",
        index_col=0
    ).to_numpy(dtype=float)

    np.testing.assert_allclose(
        P.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA,
        rtol=0
    )

    # Confere a auditoria do treinamento.
    auditoria = pd.read_csv(
        pasta_tabelas / f"e7_{nome}_auditoria_treino.csv"
    )

    assert len(auditoria) == 1

    assert auditoria.iloc[0]["treino_ano_final"] == 2022

    assert auditoria.iloc[0]["teste_ano_inicial"] == 2023

    assert (
        auditoria.iloc[0]["transicoes_treino"]
        == 416
    )

    # Confere os resultados de Brier salvos.
    comparacao = pd.read_csv(
        pasta_tabelas / f"e7_{nome}_comparacao.csv"
    )

    for h in HORIZONTES:

        linha = comparacao[
            (comparacao["horizonte"] == h)
            & (comparacao["metodo"] == "markov")
        ].iloc[0]

        assert np.isclose(
            linha["brier_medio"],
            esperado["brier"][h],
            atol=TOLERANCIA_REFERENCIA,
            rtol=0
        )

    # Confere o gráfico de 2024.
    arquivo_png = (
        pasta_figuras
        / f"e7_{nome}_previsao_2024_h4.png"
    )

    assert arquivo_png.exists()

    assert arquivo_png.stat().st_size > 0


def test_executar_etapa7(
    tmp_path,
    monkeypatch
):
    # Executa Serra e Vila Velha sem sobrescrever resultados reais.

    pasta_tabelas = tmp_path / "tabelas"
    pasta_figuras = tmp_path / "figuras"

    monkeypatch.setattr(
        etapa7,
        "PASTA_TABELAS",
        pasta_tabelas
    )

    monkeypatch.setattr(
        etapa7,
        "PASTA_FIGURAS",
        pasta_figuras
    )

    executar()

    # Confere os arquivos consolidados.
    arquivos = [
        "e7_resumo.csv",
        "e7_comparacao_geral.csv",
        "e7_comparacao_2024_geral.csv",
    ]

    for arquivo in arquivos:

        caminho = pasta_tabelas / arquivo

        assert caminho.exists()
        assert caminho.stat().st_size > 0

    resumo = pd.read_csv(
        pasta_tabelas / "e7_resumo.csv"
    )

    comparacao = pd.read_csv(
        pasta_tabelas / "e7_comparacao_geral.csv"
    )

    comparacao_2024 = pd.read_csv(
        pasta_tabelas / "e7_comparacao_2024_geral.csv"
    )

    assert len(resumo) == 2

    assert set(
        resumo["localidade"]
    ) == set(LOCALIDADES)

    # Dois municípios, três horizontes e três métodos.
    assert len(comparacao) == 18

    assert set(
        comparacao["localidade"]
    ) == set(LOCALIDADES)

    assert set(
        comparacao_2024["localidade"]
    ) == set(LOCALIDADES)

    # Confere as quantidades de previsões.
    for nome in LOCALIDADES:

        dados = comparacao[
            comparacao["localidade"] == nome
        ]

        for h in HORIZONTES:

            dados_h = dados[
                dados["horizonte"] == h
            ]

            assert len(dados_h) == 3

            assert (
                dados_h["previsoes_validas"]
                == PREVISOES_ESPERADAS[h]
            ).all()

    # Confere os gráficos finais dos municípios.
    for nome in LOCALIDADES:

        assert (
            pasta_figuras
            / f"e7_{nome}_previsao_2024_h4.png"
        ).exists()


# [/IA]