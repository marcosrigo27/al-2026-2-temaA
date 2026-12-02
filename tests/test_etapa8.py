# [IA] ChatGPT – 02/12/2026 – testes automatizados da Etapa 8

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scipy import linalg
from scipy.stats import chi2, chi2_contingency

import src.etapa8 as etapa8

from src.etapa1 import gerar_semanas_esperadas

from src.etapa8 import (
    carregar_segmentos_detalhados,
    carregar_todos_municipios,
    contar_transicoes,
    estimar_probabilidades,
    probabilidades_mle,
    estacionaria,
    salvar_matriz,
    grafico_sazonalidade,
    analisar_sazonalidade,
    indice_par,
    contar_trincas,
    estimar_segunda_ordem,
    verificar_segunda_ordem,
    log_verossimilhanca,
    comparar_bic,
    grafico_bic,
    analisar_segunda_ordem,
    normalizar_nome_coluna,
    converter_inteiro_brasileiro,
    ler_populacao_censo2022,
    calcular_indicadores_municipio,
    grafico_populacao,
    analisar_municipios,
    executar,
)

# --------------------------------------------------
# CONFIGURAÇÕES
# --------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent

TOLERANCIA = 1e-10
TOLERANCIA_ESTRUTURAL = 1e-12

TOLERANCIA_RESULTADOS = 1e-6
TOLERANCIA_G2 = 1e-6

SERRA = "3205002"
VILA_VELHA = "3205200"

RESULTADOS_REAIS = {
    "transicoes_A": 22308,
    "transicoes_B": 22386,
    "G2": 180.10803178,
    "graus_liberdade": 11,
    "valor_critico": 19.67513757,
    "trincas_serra": 572,
    "bic_primeira": 502.391994,
    "bic_segunda": 692.442569,
    "municipios_elegiveis": 78,
}

# Matriz artificial para testes de propriedades.
P_ARTIFICIAL = np.array([
    [0.70, 0.10, 0.10, 0.10],
    [0.10, 0.70, 0.10, 0.10],
    [0.10, 0.10, 0.70, 0.10],
    [0.10, 0.10, 0.10, 0.70],
])

# Contagens artificiais com destinos observados distintos.
C_A_ARTIFICIAL = np.array([
    [8, 2, 0, 0],
    [1, 7, 2, 0],
    [0, 2, 6, 2],
    [0, 0, 3, 7],
], dtype=int)

C_B_ARTIFICIAL = np.array([
    [3, 7, 0, 0],
    [4, 4, 2, 0],
    [0, 5, 3, 2],
    [0, 0, 6, 4],
], dtype=int)


# --------------------------------------------------
# FIXTURES E FUNÇÕES AUXILIARES
# --------------------------------------------------

@pytest.fixture(scope="module")
def dados_reais():
    # Carrega uma única vez os 78 municípios reais.
    # Todos os arquivos são utilizados somente para leitura.

    return carregar_todos_municipios()


@pytest.fixture(scope="module")
def populacao_real():
    # Consulta os dados oficiais existentes no projeto.

    resultado = ler_populacao_censo2022()

    assert resultado is not None, (
        "A tabela oficial do Censo 2022 não foi localizada."
    )

    return resultado


def criar_segmento(ano, semanas, niveis, codigo=SERRA):
    # Cria um segmento artificial com datas epidemiológicas reais.

    if len(semanas) != len(niveis):
        raise ValueError(
            "Semanas e níveis precisam ter o mesmo tamanho."
        )

    calendario = gerar_semanas_esperadas()

    selecionado = calendario[
        (calendario["ano"] == ano)
        & (calendario["semana"].isin(semanas))
    ].copy()

    selecionado = selecionado.set_index(
        "semana"
    ).loc[semanas].reset_index()

    return pd.DataFrame({
        "data_iniSE": selecionado["data"].tolist(),
        "SE": selecionado["SE"].tolist(),
        "nivel": niveis,
        "codigo_ibge": [codigo] * len(niveis),
    })


def salvar_csv_municipal(tmp_path, codigo, segmento):
    # Cria um CSV de teste sem alterar data/raw.

    arquivo = tmp_path / f"{codigo}.csv"

    dados = segmento.copy()

    dados["versao_modelo"] = "teste"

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


def configurar_saida_temporaria(tmp_path, monkeypatch):
    # Redireciona todos os resultados para pastas temporárias.

    pasta_tabelas = tmp_path / "tabelas"
    pasta_figuras = tmp_path / "figuras"

    pasta_tabelas.mkdir()
    pasta_figuras.mkdir()

    monkeypatch.setattr(
        etapa8,
        "PASTA_TABELAS",
        pasta_tabelas
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_FIGURAS",
        pasta_figuras
    )

    return pasta_tabelas, pasta_figuras


def conferir_png(caminho):
    # Confere se o PNG existe e pode ser lido.

    assert caminho.exists()
    assert caminho.stat().st_size > 0

    imagem = plt.imread(caminho)

    assert imagem.ndim == 3


def calcular_g2_independente(C_A, C_B):
    # Calcula G2 manualmente usando contagens e expectativas.
    # Não utiliza a implementação da Etapa 8.

    C_A = np.asarray(C_A, dtype=float)
    C_B = np.asarray(C_B, dtype=float)

    estatistica = 0.0
    graus_liberdade = 0

    for i in range(4):

        tabela = np.vstack([
            C_A[i],
            C_B[i],
        ])

        totais_linhas = tabela.sum(axis=1)
        totais_colunas = tabela.sum(axis=0)

        positivas = totais_colunas > 0

        c_i = int(positivas.sum())

        if (
            np.any(totais_linhas == 0)
            or c_i < 2
        ):
            continue

        total = tabela.sum()

        esperadas = np.outer(
            totais_linhas,
            totais_colunas
        ) / total

        mascara = tabela > 0

        estatistica += 2 * np.sum(
            tabela[mascara]
            * np.log(
                tabela[mascara] / esperadas[mascara]
            )
        )

        graus_liberdade += c_i - 1

    return float(estatistica), graus_liberdade


# --------------------------------------------------
# PARTE A — LEITURA E SEPARAÇÃO MUNICIPAL
# --------------------------------------------------

def test_carregar_segmentos_consecutivos(
    tmp_path,
    monkeypatch
):
    # Semanas consecutivas formam um único segmento.

    segmento = criar_segmento(
        2022,
        [10, 11, 12, 13],
        [1, 2, 3, 4]
    )

    salvar_csv_municipal(
        tmp_path,
        SERRA,
        segmento
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_RAW",
        tmp_path
    )

    calendario = gerar_semanas_esperadas()

    segmentos = carregar_segmentos_detalhados(
        SERRA,
        calendario
    )

    assert len(segmentos) == 1

    assert segmentos[0]["nivel"].tolist() == [
        1, 2, 3, 4
    ]


def test_lacunas_dividem_segmentos(
    tmp_path,
    monkeypatch
):
    # A ausência da semana 12 divide a sequência.

    segmento = criar_segmento(
        2022,
        [10, 11, 13, 14],
        [1, 2, 3, 4]
    )

    salvar_csv_municipal(
        tmp_path,
        SERRA,
        segmento
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_RAW",
        tmp_path
    )

    segmentos = carregar_segmentos_detalhados(
        SERRA,
        gerar_semanas_esperadas()
    )

    assert len(segmentos) == 2

    assert segmentos[0]["nivel"].tolist() == [1, 2]
    assert segmentos[1]["nivel"].tolist() == [3, 4]


def test_niveis_invalidos_dividem_segmentos(
    tmp_path,
    monkeypatch
):
    # Um nível inválido não pode unir semanas vizinhas.

    segmento = criar_segmento(
        2022,
        [10, 11, 12, 13, 14],
        [1, 2, 0, 3, 4]
    )

    salvar_csv_municipal(
        tmp_path,
        SERRA,
        segmento
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_RAW",
        tmp_path
    )

    segmentos = carregar_segmentos_detalhados(
        SERRA,
        gerar_semanas_esperadas()
    )

    assert len(segmentos) == 2

    assert segmentos[0]["nivel"].tolist() == [1, 2]
    assert segmentos[1]["nivel"].tolist() == [3, 4]


def test_semanas_duplicadas_nao_sao_utilizadas(
    tmp_path,
    monkeypatch
):
    # Remove todas as ocorrências da semana duplicada.

    segmento = criar_segmento(
        2022,
        [10, 11, 12, 13],
        [1, 2, 3, 4]
    )

    dados = pd.concat([
        segmento,
        segmento.iloc[[1]],
    ], ignore_index=True)

    salvar_csv_municipal(
        tmp_path,
        SERRA,
        dados
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_RAW",
        tmp_path
    )

    segmentos = carregar_segmentos_detalhados(
        SERRA,
        gerar_semanas_esperadas()
    )

    assert len(segmentos) == 2

    assert segmentos[0]["nivel"].tolist() == [1]
    assert segmentos[1]["nivel"].tolist() == [3, 4]


def test_municipios_nao_sao_conectados():
    # Uma série não pode gerar transições com outra.

    serra = criar_segmento(
        2022,
        [10, 11],
        [1, 2],
        SERRA
    )

    vila_velha = criar_segmento(
        2022,
        [12, 13],
        [3, 4],
        VILA_VELHA
    )

    C_serra = contar_transicoes([serra])
    C_vila = contar_transicoes([vila_velha])

    C_total = C_serra + C_vila

    assert int(C_total.sum()) == 2

    assert C_total[0, 1] == 1
    assert C_total[2, 3] == 1

    # A transição artificial 2 -> 3 não existe.
    assert C_total[1, 2] == 0


def test_carregar_78_municipios(dados_reais):
    # Confere o conjunto completo do Espírito Santo.

    assert len(dados_reais) == 78

    assert SERRA in dados_reais
    assert VILA_VELHA in dados_reais

    assert len(set(dados_reais.keys())) == 78

    for codigo, segmentos in dados_reais.items():

        assert len(codigo) == 7

        for segmento in segmentos:

            assert (
                segmento["codigo_ibge"] == codigo
            ).all()

            assert segmento["nivel"].isin(
                [1, 2, 3, 4]
            ).all()

            diferencas = segmento[
                "data_iniSE"
            ].diff().dropna()

            assert (
                diferencas == pd.Timedelta(days=7)
            ).all()


# --------------------------------------------------
# PARTE A — CONTAGENS POR SAZONALIDADE
# --------------------------------------------------

def test_contagens_sazonais_por_semana_origem():
    # A classificação considera a semana de origem.

    segmento = criar_segmento(
        2022,
        [25, 26, 27, 28],
        [1, 2, 3, 4]
    )

    C_A = contar_transicoes([segmento], "A")
    C_B = contar_transicoes([segmento], "B")

    # SE 25 -> 26 e SE 26 -> 27 pertencem ao grupo A.
    assert C_A[0, 1] == 1
    assert C_A[1, 2] == 1

    # SE 27 -> 28 pertence ao grupo B.
    assert C_B[2, 3] == 1

    assert int(C_A.sum()) == 2
    assert int(C_B.sum()) == 1


def test_soma_sazonal_igual_total():
    # Cada transição válida pertence a uma única estação.

    segmento = criar_segmento(
        2022,
        [24, 25, 26, 27, 28, 29],
        [1, 2, 3, 4, 1, 2]
    )

    C_A = contar_transicoes([segmento], "A")
    C_B = contar_transicoes([segmento], "B")
    C_total = contar_transicoes([segmento])

    np.testing.assert_array_equal(
        C_A + C_B,
        C_total
    )


def test_sazonalidade_nao_atravessa_lacunas():
    # Uma lacuna impede a transição 2 -> 4.

    segmento_1 = criar_segmento(
        2022,
        [25, 26],
        [1, 2]
    )

    segmento_2 = criar_segmento(
        2022,
        [28, 29],
        [4, 3]
    )

    C_A = contar_transicoes(
        [segmento_1, segmento_2],
        "A"
    )

    C_B = contar_transicoes(
        [segmento_1, segmento_2],
        "B"
    )

    assert C_A[0, 1] == 1
    assert C_B[3, 2] == 1

    assert C_A[1, 3] == 0
    assert C_B[1, 3] == 0


def test_rejeitar_sazonalidade_invalida():
    # Somente A, B ou None são permitidos.

    segmento = criar_segmento(
        2022,
        [10, 11],
        [1, 2]
    )

    with pytest.raises(ValueError):
        contar_transicoes(
            [segmento],
            "C"
        )


# --------------------------------------------------
# PARTE A — MATRIZES E SUAVIZAÇÃO
# --------------------------------------------------

def test_suavizacao_laplace():
    # Confere alpha = 0,5.

    C = C_A_ARTIFICIAL

    P = estimar_probabilidades(
        C,
        alpha=0.5
    )

    esperado = (
        C + 0.5
    ) / (
        C.sum(axis=1, keepdims=True) + 2
    )

    np.testing.assert_allclose(
        P,
        esperado,
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )


def test_laplace_linha_sem_contagens():
    # Uma linha vazia recebe probabilidades uniformes.

    C = np.zeros((4, 4), dtype=int)

    C[0, 0] = 5

    P = estimar_probabilidades(C)

    for i in [1, 2, 3]:

        np.testing.assert_allclose(
            P[i],
            [0.25, 0.25, 0.25, 0.25],
            atol=TOLERANCIA_ESTRUTURAL,
            rtol=0
        )


def test_matriz_suavizada_estocastica():
    # Todas as linhas devem somar exatamente 1 numericamente.

    P = estimar_probabilidades(
        C_A_ARTIFICIAL
    )

    assert P.shape == (4, 4)
    assert np.all(P > 0)

    np.testing.assert_allclose(
        P.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )


def test_mle_nao_utiliza_suavizacao():
    # O teste G2 usa frequências observadas.

    P = probabilidades_mle(
        C_A_ARTIFICIAL
    )

    esperado = (
        C_A_ARTIFICIAL
        / C_A_ARTIFICIAL.sum(axis=1, keepdims=True)
    )

    np.testing.assert_allclose(
        P,
        esperado,
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )

    # Uma entrada não observada permanece zero.
    assert P[0, 2] == 0
    assert P[0, 3] == 0


def test_mle_linha_sem_contagens():
    # Uma linha sem observações não possui MLE estimável.

    C = np.zeros((4, 4), dtype=int)
    C[0, 0] = 3

    P = probabilidades_mle(C)

    np.testing.assert_array_equal(
        P[1:],
        np.zeros((3, 4))
    )


@pytest.mark.parametrize(
    "matriz,alpha",
    [
        (np.ones((3, 3)), 0.5),
        (-np.ones((4, 4)), 0.5),
        (np.ones((4, 4)), 0),
        (np.ones((4, 4)), -0.5),
    ]
)
def test_estimacao_rejeita_entradas_invalidas(
    matriz,
    alpha
):
    # Rejeita dimensões, contagens e alpha inválidos.

    with pytest.raises(ValueError):
        estimar_probabilidades(
            matriz,
            alpha=alpha
        )


# --------------------------------------------------
# PARTE A — TESTE G2
# --------------------------------------------------

def test_g2_com_contagens_artificiais():
    # Compara o cálculo da Etapa 8 com um cálculo independente.

    resultado = etapa8.teste_homogeneidade_g2(
        C_A_ARTIFICIAL,
        C_B_ARTIFICIAL
    )

    G2_independente, gl_independente = (
        calcular_g2_independente(
            C_A_ARTIFICIAL,
            C_B_ARTIFICIAL
        )
    )

    assert np.isclose(
        resultado["G2"],
        G2_independente,
        atol=TOLERANCIA,
        rtol=TOLERANCIA
    )

    assert (
        resultado["graus_liberdade"]
        == gl_independente
    )


def test_g2_concordancia_scipy():
    # Confere as duas implementações independentes.

    resultado = etapa8.teste_homogeneidade_g2(
        C_A_ARTIFICIAL,
        C_B_ARTIFICIAL
    )

    assert np.isclose(
        resultado["G2"],
        resultado["G2_scipy"],
        atol=TOLERANCIA,
        rtol=TOLERANCIA
    )

    assert resultado["discrepancia"] < TOLERANCIA


def test_g2_contagens_nulas():
    # Zero observado não deve causar logaritmo de zero.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    C_A[0] = [8, 2, 0, 0]
    C_B[0] = [3, 7, 0, 0]

    resultado = etapa8.teste_homogeneidade_g2(
        C_A,
        C_B
    )

    assert np.isfinite(resultado["G2"])

    assert resultado["graus_liberdade"] == 1

    assert np.isclose(
        resultado["G2"],
        resultado["G2_scipy"],
        atol=TOLERANCIA,
        rtol=0
    )


def test_g2_graus_liberdade():
    # Cada linha comparável contribui com c_i - 1 graus.

    resultado = etapa8.teste_homogeneidade_g2(
        C_A_ARTIFICIAL,
        C_B_ARTIFICIAL
    )

    linhas = resultado["linhas"]

    for _, linha in linhas.iterrows():

        if linha["linha_comparavel"]:

            assert (
                linha["graus_liberdade"]
                == linha["c_i_entradas_positivas"] - 1
            )

        else:

            assert linha["graus_liberdade"] == 0

    assert (
        int(linhas["graus_liberdade"].sum())
        == resultado["graus_liberdade"]
    )


def test_g2_linha_sem_observacoes_em_uma_estacao():
    # Sem contagens em A, a linha não é comparável.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    C_B[0] = [4, 6, 0, 0]

    resultado = etapa8.teste_homogeneidade_g2(
        C_A,
        C_B
    )

    assert resultado["graus_liberdade"] == 0

    assert resultado["G2"] == 0

    assert pd.isna(resultado["p_valor"])

    assert resultado["rejeitar_H0"] is None


def test_g2_todas_contagens_nulas():
    # Sem dados, não existe um teste estatístico aplicável.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    resultado = etapa8.teste_homogeneidade_g2(
        C_A,
        C_B
    )

    assert resultado["G2"] == 0
    assert resultado["graus_liberdade"] == 0
    assert np.isnan(resultado["valor_critico_95"])


def test_g2_tabelas_identicas():
    # Contagens proporcionais devem produzir G2 igual a zero.

    C = np.array([
        [8, 2, 0, 0],
        [1, 7, 2, 0],
        [0, 2, 6, 2],
        [0, 0, 3, 7],
    ])

    resultado = etapa8.teste_homogeneidade_g2(
        C,
        2 * C
    )

    assert np.isclose(
        resultado["G2"],
        0,
        atol=TOLERANCIA,
        rtol=0
    )

    assert resultado["rejeitar_H0"] is False


def test_g2_quantidade_critica():
    # Confere o quantil da distribuição qui-quadrado.

    resultado = etapa8.teste_homogeneidade_g2(
        C_A_ARTIFICIAL,
        C_B_ARTIFICIAL
    )

    esperado = chi2.ppf(
        0.95,
        resultado["graus_liberdade"]
    )

    assert np.isclose(
        resultado["valor_critico_95"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_g2_rejeita_contagens_invalidas():
    # Contagens negativas não são permitidas.

    C_A = C_A_ARTIFICIAL.copy()
    C_A[0, 0] = -1

    with pytest.raises(ValueError):
        etapa8.teste_homogeneidade_g2(
            C_A,
            C_B_ARTIFICIAL
        )


# --------------------------------------------------
# PARTE A — MATRIZ ANUAL E ESTACIONÁRIA
# --------------------------------------------------

def test_matriz_anual_artificial():
    # Confere A = P_A^26 @ P_B^26.

    P_A = estimar_probabilidades(
        C_A_ARTIFICIAL
    )

    P_B = estimar_probabilidades(
        C_B_ARTIFICIAL
    )

    A = (
        np.linalg.matrix_power(P_A, 26)
        @ np.linalg.matrix_power(P_B, 26)
    )

    assert A.shape == (4, 4)

    np.testing.assert_allclose(
        A.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )


def test_estacionaria_matriz_anual():
    # Confere a equação pi @ A = pi.

    P_A = estimar_probabilidades(
        C_A_ARTIFICIAL
    )

    P_B = estimar_probabilidades(
        C_B_ARTIFICIAL
    )

    A = (
        np.linalg.matrix_power(P_A, 26)
        @ np.linalg.matrix_power(P_B, 26)
    )

    pi = estacionaria(A)

    assert pi.shape == (4,)

    np.testing.assert_allclose(
        pi.sum(),
        1,
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        pi @ A,
        pi,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# PARTE B — ÍNDICES DOS 16 ESTADOS
# --------------------------------------------------

def test_indice_par():
    # Confere a numeração dos pares (i,j).

    assert indice_par(1, 1) == 0
    assert indice_par(1, 4) == 3
    assert indice_par(2, 1) == 4
    assert indice_par(4, 4) == 15


def test_indices_pares_unicos():
    # Os 16 pares devem corresponder a 16 índices distintos.

    indices = [
        indice_par(i, j)
        for i in range(1, 5)
        for j in range(1, 5)
    ]

    assert sorted(indices) == list(range(16))


@pytest.mark.parametrize(
    "i,j",
    [
        (0, 1),
        (1, 5),
        (-1, 2),
        (4, 0),
    ]
)
def test_indice_par_rejeita_niveis_invalidos(i, j):
    # Somente níveis de 1 a 4 são permitidos.

    with pytest.raises(ValueError):
        indice_par(i, j)


# --------------------------------------------------
# PARTE B — TRINCAS VÁLIDAS
# --------------------------------------------------

def test_contagem_trincas():
    # Quatro semanas consecutivas produzem duas trincas.

    segmento = criar_segmento(
        2022,
        [10, 11, 12, 13],
        [1, 2, 3, 4]
    )

    C16, trincas = contar_trincas(
        [segmento]
    )

    assert int(C16.sum()) == 2
    assert int(trincas.sum()) == 2

    assert trincas[0, 1, 2] == 1
    assert trincas[1, 2, 3] == 1

    assert C16[
        indice_par(1, 2),
        indice_par(2, 3)
    ] == 1

    assert C16[
        indice_par(2, 3),
        indice_par(3, 4)
    ] == 1


def test_trincas_nao_atravessam_lacunas():
    # Dois segmentos de duas semanas não possuem trincas.

    segmento_1 = criar_segmento(
        2022,
        [10, 11],
        [1, 2]
    )

    segmento_2 = criar_segmento(
        2022,
        [13, 14],
        [3, 4]
    )

    C16, trincas = contar_trincas([
        segmento_1,
        segmento_2,
    ])

    assert int(C16.sum()) == 0
    assert int(trincas.sum()) == 0


def test_trincas_municipios_separados():
    # Não conecta o fim de um município ao início de outro.

    segmento_1 = criar_segmento(
        2022,
        [10, 11],
        [1, 2],
        SERRA
    )

    segmento_2 = criar_segmento(
        2022,
        [12, 13],
        [3, 4],
        VILA_VELHA
    )

    C16, trincas = contar_trincas([
        segmento_1,
        segmento_2
    ])

    assert C16.sum() == 0
    assert trincas.sum() == 0


def test_trincas_estrutura_permitida():
    # Toda trinca gera (i,j) -> (j,k).

    segmento = criar_segmento(
        2022,
        [10, 11, 12, 13, 14],
        [4, 1, 2, 3, 4]
    )

    C16, trincas = contar_trincas(
        [segmento]
    )

    for i in range(1, 5):
        for j in range(1, 5):

            origem = indice_par(i, j)

            permitidos = {
                indice_par(j, k)
                for k in range(1, 5)
            }

            for destino in range(16):

                if destino not in permitidos:
                    assert C16[origem, destino] == 0


# --------------------------------------------------
# PARTE B — MATRIZ 16x16
# --------------------------------------------------

def test_matriz_segunda_ordem_dimensoes():
    # A matriz deve possuir exatamente 16 estados.

    C = np.zeros((16, 16), dtype=int)

    P = estimar_segunda_ordem(C)

    assert P.shape == (16, 16)


def test_matriz_segunda_ordem_estocastica():
    # Todas as 16 linhas devem somar 1.

    C = np.zeros((16, 16), dtype=int)

    C[
        indice_par(1, 2),
        indice_par(2, 4)
    ] = 5

    P = estimar_segunda_ordem(C)

    np.testing.assert_allclose(
        P.sum(axis=1),
        np.ones(16),
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )


def test_192_transicoes_proibidas():
    # Cada linha tem 12 destinos proibidos: 16 * 12 = 192.

    C = np.zeros((16, 16), dtype=int)

    P = estimar_segunda_ordem(C)

    quantidade = verificar_segunda_ordem(P)

    assert quantidade == 192

    proibidas = []

    for i in range(1, 5):
        for j in range(1, 5):

            origem = indice_par(i, j)

            permitidos = {
                indice_par(j, k)
                for k in range(1, 5)
            }

            for destino in range(16):

                if destino not in permitidos:

                    proibidas.append(
                        P[origem, destino]
                    )

    assert len(proibidas) == 192

    np.testing.assert_array_equal(
        proibidas,
        np.zeros(192)
    )


def test_laplace_somente_transicoes_permitidas():
    # A suavização não pode gerar transições proibidas.

    C = np.zeros((16, 16), dtype=int)

    origem = indice_par(1, 2)
    destino = indice_par(2, 4)

    C[origem, destino] = 6

    P = estimar_segunda_ordem(
        C,
        alpha=0.5
    )

    permitidos = [
        indice_par(2, k)
        for k in range(1, 5)
    ]

    esperado = np.array([
        0.5,
        0.5,
        0.5,
        6.5,
    ]) / 8.0

    np.testing.assert_allclose(
        P[origem, permitidos],
        esperado,
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )

    for coluna in range(16):

        if coluna not in permitidos:
            assert P[origem, coluna] == 0


def test_laplace_contexto_sem_observacoes():
    # Um contexto vazio recebe 0,25 somente nos destinos legais.

    C = np.zeros((16, 16), dtype=int)

    P = estimar_segunda_ordem(C)

    origem = indice_par(3, 2)

    permitidos = [
        indice_par(2, k)
        for k in range(1, 5)
    ]

    np.testing.assert_allclose(
        P[origem, permitidos],
        np.full(4, 0.25),
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )

    assert np.count_nonzero(P[origem]) == 4


def test_verificador_rejeita_transicao_proibida():
    # Inserir probabilidade proibida deve gerar erro.

    C = np.zeros((16, 16), dtype=int)

    P = estimar_segunda_ordem(C)

    origem = indice_par(1, 2)

    destino_proibido = indice_par(4, 4)

    P[origem, destino_proibido] = 0.1

    with pytest.raises(ValueError):
        verificar_segunda_ordem(P)


def test_verificador_rejeita_soma_incorreta():
    # A soma de uma linha diferente de 1 deve ser rejeitada.

    C = np.zeros((16, 16), dtype=int)

    P = estimar_segunda_ordem(C)

    P[0, :] *= 0.5

    with pytest.raises(ValueError):
        verificar_segunda_ordem(P)


def test_segunda_ordem_rejeita_dimensao_incorreta():
    # Contagens precisam ter formato 16x16.

    with pytest.raises(ValueError):
        estimar_segunda_ordem(
            np.zeros((4, 4))
        )


def test_segunda_ordem_rejeita_alpha_invalido():
    # Alpha precisa ser positivo.

    with pytest.raises(ValueError):
        estimar_segunda_ordem(
            np.zeros((16, 16)),
            alpha=0
        )


# --------------------------------------------------
# PARTE B — LOG-VEROSSIMILHANÇA
# --------------------------------------------------

def test_log_verossimilhanca():
    # Confere a fórmula sem suavização.

    C = np.array([
        [3, 1],
        [2, 2],
    ])

    esperado = (
        3 * np.log(3 / 4)
        + 1 * np.log(1 / 4)
        + 2 * np.log(2 / 4)
        + 2 * np.log(2 / 4)
    )

    obtido = log_verossimilhanca(C)

    assert np.isclose(
        obtido,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_log_verossimilhanca_contagens_nulas():
    # Entradas nulas não podem causar logaritmo de zero.

    C = np.array([
        [5, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 3, 0, 0],
        [0, 0, 2, 0],
    ])

    resultado = log_verossimilhanca(C)

    assert np.isfinite(resultado)

    assert np.isclose(
        resultado,
        0,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# PARTE B — BIC E OBSERVAÇÕES COMPARÁVEIS
# --------------------------------------------------

def test_bic_mesmas_trincas():
    # Os dois modelos devem usar o mesmo n.

    trincas = np.zeros((4, 4, 4), dtype=int)

    trincas[0, 1, 2] = 10
    trincas[1, 2, 3] = 20
    trincas[2, 3, 0] = 15
    trincas[3, 0, 1] = 5

    tabela, vencedor = comparar_bic(trincas)

    assert len(tabela) == 2

    assert (
        tabela["observacoes"] == 50
    ).all()


def test_bic_parametros_livres():
    # Primeira ordem: 4 * 3 = 12.
    # Segunda ordem: 16 * 3 = 48.

    trincas = np.ones(
        (4, 4, 4),
        dtype=int
    )

    tabela, vencedor = comparar_bic(
        trincas
    )

    primeira = tabela[
        tabela["modelo"] == "primeira_ordem"
    ].iloc[0]

    segunda = tabela[
        tabela["modelo"] == "segunda_ordem"
    ].iloc[0]

    assert primeira["parametros_livres"] == 12
    assert segunda["parametros_livres"] == 48

    assert primeira["contextos_possiveis"] == 4
    assert segunda["contextos_possiveis"] == 16


def test_bic_formula():
    # Confere BIC = -2*logL + k*ln(n).

    trincas = np.ones(
        (4, 4, 4),
        dtype=int
    )

    tabela, vencedor = comparar_bic(trincas)

    for _, linha in tabela.iterrows():

        esperado = (
            -2 * linha["log_verossimilhanca"]
            + linha["parametros_livres"]
            * np.log(linha["observacoes"])
        )

        assert np.isclose(
            linha["BIC"],
            esperado,
            atol=TOLERANCIA,
            rtol=0
        )


def test_log_verossimilhancas_independentes():
    # Reconstrói as duas tabelas de contagens a partir das trincas.

    trincas = np.zeros((4, 4, 4), dtype=int)

    trincas[0, 1, 2] = 3
    trincas[1, 1, 2] = 4
    trincas[2, 1, 3] = 5
    trincas[0, 2, 1] = 2

    tabela, vencedor = comparar_bic(
        trincas
    )

    C1 = np.zeros((4, 4))
    C2 = np.zeros((16, 4))

    for i in range(4):
        for j in range(4):
            for k in range(4):

                n = trincas[i, j, k]

                C1[j, k] += n
                C2[i * 4 + j, k] += n

    esperado_1 = log_verossimilhanca(C1)
    esperado_2 = log_verossimilhanca(C2)

    linha_1 = tabela[
        tabela["modelo"] == "primeira_ordem"
    ].iloc[0]

    linha_2 = tabela[
        tabela["modelo"] == "segunda_ordem"
    ].iloc[0]

    assert np.isclose(
        linha_1["log_verossimilhanca"],
        esperado_1,
        atol=TOLERANCIA,
        rtol=0
    )

    assert np.isclose(
        linha_2["log_verossimilhanca"],
        esperado_2,
        atol=TOLERANCIA,
        rtol=0
    )


def test_segunda_ordem_logL_nao_menor():
    # O modelo de segunda ordem contém a primeira ordem.
    # Portanto, sua log-verossimilhança máxima não deve ser menor.

    trincas = np.ones(
        (4, 4, 4),
        dtype=int
    )

    trincas[0, 1, 2] += 20
    trincas[3, 1, 4 - 1] += 10

    tabela, vencedor = comparar_bic(trincas)

    logL1 = tabela.loc[
        tabela["modelo"] == "primeira_ordem",
        "log_verossimilhanca"
    ].iloc[0]

    logL2 = tabela.loc[
        tabela["modelo"] == "segunda_ordem",
        "log_verossimilhanca"
    ].iloc[0]

    assert logL2 >= logL1 - TOLERANCIA


def test_bic_rejeita_dados_insuficientes():
    # Não existe BIC sem observações.

    trincas = np.zeros(
        (4, 4, 4),
        dtype=int
    )

    with pytest.raises(ValueError):
        comparar_bic(trincas)


# --------------------------------------------------
# PARTE B — DISTRIBUIÇÃO ESTACIONÁRIA 16 ESTADOS
# --------------------------------------------------

def test_estacionaria_segunda_ordem():
    # Confere a existência da distribuição estacionária.

    C = np.zeros((16, 16), dtype=int)

    P16 = estimar_segunda_ordem(C)

    pi16 = estacionaria(P16)

    assert pi16.shape == (16,)

    assert np.all(pi16 >= 0)

    np.testing.assert_allclose(
        pi16.sum(),
        1,
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        pi16 @ P16,
        pi16,
        atol=TOLERANCIA,
        rtol=0
    )


def test_marginalizacao_segunda_ordem():
    # Soma os estados (i,j) com mesmo estado atual j.

    C = np.zeros((16, 16), dtype=int)

    P16 = estimar_segunda_ordem(C)

    pi16 = estacionaria(P16)

    marginal = np.zeros(4)

    for i in range(1, 5):
        for j in range(1, 5):

            marginal[j - 1] += pi16[
                indice_par(i, j)
            ]

    np.testing.assert_allclose(
        marginal,
        np.full(4, 0.25),
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# PARTE C — TRATAMENTO DA POPULAÇÃO
# --------------------------------------------------

def test_normalizar_coluna():
    # Confere nomes de colunas com acentos.

    assert (
        normalizar_nome_coluna("População 2022")
        == "populacao_2022"
    )

    assert (
        normalizar_nome_coluna("Código IBGE")
        == "codigo_ibge"
    )


@pytest.mark.parametrize(
    "texto,esperado",
    [
        ("123456", 123456),
        ("123.456", 123456),
        ("123456,0", 123456),
        ("123456.0", 123456),
        ("1.234.567", 1234567),
        ("0", 0),
    ]
)
def test_converter_populacao(texto, esperado):
    # Confere números inteiros em formatos brasileiros.

    assert (
        converter_inteiro_brasileiro(texto)
        == esperado
    )


@pytest.mark.parametrize(
    "texto",
    [
        "abc",
        "12,5",
        "-100",
        "",
        "1.234,56",
    ]
)
def test_rejeitar_populacao_invalida(texto):
    # Valores não inteiros ou negativos não são aceitos.

    assert converter_inteiro_brasileiro(texto) is None


def test_ler_populacao_temporaria(
    tmp_path,
    monkeypatch
):
    # Testa a leitura usando dados artificiais identificados.
    # Não utiliza esse arquivo como referência real.

    pasta_dados = tmp_path / "data"
    pasta_dados.mkdir()

    tabela = pd.DataFrame({
        "codigo_ibge": [
            SERRA,
            VILA_VELHA,
        ],
        "populacao_2022": [
            "100.000",
            "200.000",
        ],
    })

    tabela.to_csv(
        pasta_dados / "censo_populacao_2022.csv",
        index=False
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_DADOS",
        pasta_dados
    )

    resultado = ler_populacao_censo2022()

    assert resultado is not None
    assert len(resultado) == 2

    populacoes = resultado.set_index(
        "codigo_ibge"
    )["populacao_2022"]

    assert populacoes[SERRA] == 100000
    assert populacoes[VILA_VELHA] == 200000


def test_rejeitar_codigo_ibge_duplicado(
    tmp_path,
    monkeypatch
):
    # A tabela com códigos duplicados não pode ser utilizada.

    pasta_dados = tmp_path / "data"
    pasta_dados.mkdir()

    pd.DataFrame({
        "codigo_ibge": [SERRA, SERRA],
        "populacao_2022": [100000, 200000],
    }).to_csv(
        pasta_dados / "censo_populacao_2022.csv",
        index=False
    )

    monkeypatch.setattr(
        etapa8,
        "PASTA_DADOS",
        pasta_dados
    )

    resultado = ler_populacao_censo2022()

    assert resultado is None


def test_ausencia_arquivo_populacional(
    tmp_path,
    monkeypatch
):
    # Não inventa populações quando falta a fonte.

    pasta_dados = tmp_path / "data"
    pasta_dados.mkdir()

    monkeypatch.setattr(
        etapa8,
        "PASTA_DADOS",
        pasta_dados
    )

    resultado = ler_populacao_censo2022()

    assert resultado is None


def test_populacao_real_identificada(populacao_real):
    # Confere códigos e valores positivos da tabela oficial.

    assert not populacao_real.empty

    assert populacao_real[
        "codigo_ibge"
    ].is_unique

    assert (
        populacao_real["populacao_2022"] > 0
    ).all()

    assert SERRA in set(
        populacao_real["codigo_ibge"]
    )

    assert VILA_VELHA in set(
        populacao_real["codigo_ibge"]
    )


def test_correspondencia_codigo_populacao(
    populacao_real
):
    # O relacionamento municipal precisa ser feito pelo código.

    mapa = populacao_real.set_index(
        "codigo_ibge"
    )["populacao_2022"]

    assert mapa[SERRA] > 0
    assert mapa[VILA_VELHA] > 0

    assert len(mapa.index.unique()) == len(mapa)


# --------------------------------------------------
# PARTE C — INDICADORES MUNICIPAIS
# --------------------------------------------------

def test_indicadores_municipio_artificial():
    # Confere pi4, lambda2 e m14.

    segmento = criar_segmento(
        2022,
        list(range(1, 13)),
        [1, 2, 3, 4] * 3
    )

    resultado = calcular_indicadores_municipio(
        SERRA,
        [segmento]
    )

    assert resultado is not None

    assert resultado["codigo_ibge"] == SERRA
    assert resultado["transicoes_validas"] == 11

    assert 0 <= resultado["pi4"] <= 1
    assert 0 <= resultado["lambda2_modulo"] <= 1

    assert np.isfinite(resultado["m14"])
    assert resultado["m14"] > 0


def test_indicadores_sem_transicoes():
    # Município sem transições não é elegível.

    segmento = criar_segmento(
        2022,
        [10],
        [1]
    )

    resultado = calcular_indicadores_municipio(
        SERRA,
        [segmento]
    )

    assert resultado is None


def test_indicadores_conferencia_independente():
    # Recalcula os indicadores diretamente da matriz municipal.

    segmento = criar_segmento(
        2022,
        list(range(1, 13)),
        [1, 2, 3, 4] * 3
    )

    resultado = calcular_indicadores_municipio(
        SERRA,
        [segmento]
    )

    C = contar_transicoes([segmento])
    P = estimar_probabilidades(C)

    pi = estacionaria(P)

    autovalores = np.linalg.eigvals(P)

    lambda2 = np.sort(
        np.abs(autovalores)
    )[-2]

    # Sistema linear dos tempos até o estado 4.
    Q = P[:3, :3]

    tempos = linalg.solve(
        np.eye(3) - Q,
        np.ones(3)
    )

    assert np.isclose(
        resultado["pi4"],
        pi[3],
        atol=TOLERANCIA,
        rtol=0
    )

    assert np.isclose(
        resultado["lambda2_modulo"],
        lambda2,
        atol=TOLERANCIA,
        rtol=0
    )

    assert np.isclose(
        resultado["m14"],
        tempos[0],
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# PARTE C — TOP 10 E GRÁFICO
# --------------------------------------------------

def test_grafico_populacao(
    tmp_path,
    monkeypatch
):
    # Gera um gráfico temporário destacando os municípios.

    _, pasta_figuras = configurar_saida_temporaria(
        tmp_path,
        monkeypatch
    )

    tabela = pd.DataFrame({
        "codigo_ibge": [
            SERRA,
            VILA_VELHA,
            "3200102",
        ],
        "populacao_2022": [
            100000,
            200000,
            50000,
        ],
        "pi4": [
            0.30,
            0.20,
            0.10,
        ],
    })

    resultado = grafico_populacao(
        tabela
    )

    assert resultado is True

    conferir_png(
        pasta_figuras / "e8_municipios_pi4_populacao.png"
    )


def test_grafico_sem_populacao(
    tmp_path,
    monkeypatch
):
    # Sem população não deve gerar gráfico fictício.

    _, pasta_figuras = configurar_saida_temporaria(
        tmp_path,
        monkeypatch
    )

    tabela = pd.DataFrame({
        "codigo_ibge": [SERRA],
        "pi4": [0.2],
        "populacao_2022": [np.nan],
    })

    resultado = grafico_populacao(
        tabela
    )

    assert resultado is False

    assert not (
        pasta_figuras / "e8_municipios_pi4_populacao.png"
    ).exists()


# --------------------------------------------------
# TESTES DE INTEGRAÇÃO — PARTE A
# --------------------------------------------------

def test_contagens_sazonais_reais(dados_reais):
    # Confere os números informados para as duas estações.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    for segmentos in dados_reais.values():

        C_A += contar_transicoes(segmentos, "A")
        C_B += contar_transicoes(segmentos, "B")

    assert int(C_A.sum()) == 22308
    assert int(C_B.sum()) == 22386

    assert int((C_A + C_B).sum()) == 44694


def test_g2_real(dados_reais):
    # Reproduz G2 e os graus de liberdade.

    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)

    for segmentos in dados_reais.values():

        C_A += contar_transicoes(segmentos, "A")
        C_B += contar_transicoes(segmentos, "B")

    resultado = etapa8.teste_homogeneidade_g2(
        C_A,
        C_B
    )

    assert np.isclose(
        resultado["G2"],
        RESULTADOS_REAIS["G2"],
        atol=TOLERANCIA_G2,
        rtol=0
    )

    assert resultado["graus_liberdade"] == 11

    assert np.isclose(
        resultado["valor_critico_95"],
        RESULTADOS_REAIS["valor_critico"],
        atol=TOLERANCIA_G2,
        rtol=0
    )

    assert np.isclose(
        resultado["G2"],
        resultado["G2_scipy"],
        atol=TOLERANCIA_G2,
        rtol=TOLERANCIA
    )

    assert resultado["rejeitar_H0"] is True


def test_sazonalidade_integracao(
    dados_reais,
    tmp_path,
    monkeypatch
):
    # Executa a Parte A sem alterar arquivos existentes.

    pasta_tabelas, pasta_figuras = (
        configurar_saida_temporaria(
            tmp_path,
            monkeypatch
        )
    )

    resumo = analisar_sazonalidade(
        dados_reais
    )

    assert np.isclose(
        resumo["G2"],
        RESULTADOS_REAIS["G2"],
        atol=TOLERANCIA_G2,
        rtol=0
    )

    assert resumo["graus_liberdade"] == 11

    arquivos = [
        "e8_sazonal_C_A.csv",
        "e8_sazonal_C_B.csv",
        "e8_sazonal_C_total.csv",
        "e8_sazonal_P_A.csv",
        "e8_sazonal_P_B.csv",
        "e8_sazonal_A_anual.csv",
        "e8_sazonalidade_teste_g2.csv",
        "e8_sazonalidade_graus_liberdade.csv",
        "e8_sazonalidade_estacionarias.csv",
    ]

    for nome in arquivos:

        caminho = pasta_tabelas / nome

        assert caminho.exists()
        assert caminho.stat().st_size > 0

    conferir_png(
        pasta_figuras / "e8_sazonalidade_matrizes.png"
    )

    P_A = pd.read_csv(
        pasta_tabelas / "e8_sazonal_P_A.csv",
        index_col=0
    ).to_numpy(dtype=float)

    P_B = pd.read_csv(
        pasta_tabelas / "e8_sazonal_P_B.csv",
        index_col=0
    ).to_numpy(dtype=float)

    A = pd.read_csv(
        pasta_tabelas / "e8_sazonal_A_anual.csv",
        index_col=0
    ).to_numpy(dtype=float)

    esperado_A = (
        np.linalg.matrix_power(P_A, 26)
        @ np.linalg.matrix_power(P_B, 26)
    )

    np.testing.assert_allclose(
        A,
        esperado_A,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DE INTEGRAÇÃO — PARTE B
# --------------------------------------------------

def test_trincas_reais_serra(dados_reais):
    # Confere as 572 trincas válidas.

    C16, trincas = contar_trincas(
        dados_reais[SERRA]
    )

    assert int(C16.sum()) == 572
    assert int(trincas.sum()) == 572


def test_matriz_16_real_serra(dados_reais):
    # Verifica estocasticidade e transições proibidas.

    C16, trincas = contar_trincas(
        dados_reais[SERRA]
    )

    P16 = estimar_segunda_ordem(C16)

    assert P16.shape == (16, 16)

    assert verificar_segunda_ordem(P16) == 192

    np.testing.assert_allclose(
        P16.sum(axis=1),
        np.ones(16),
        atol=TOLERANCIA_ESTRUTURAL,
        rtol=0
    )


def test_bic_real_serra(dados_reais):
    # Confere os BIC informados após a execução.

    C16, trincas = contar_trincas(
        dados_reais[SERRA]
    )

    tabela, vencedor = comparar_bic(
        trincas
    )

    primeira = tabela[
        tabela["modelo"] == "primeira_ordem"
    ].iloc[0]

    segunda = tabela[
        tabela["modelo"] == "segunda_ordem"
    ].iloc[0]

    assert primeira["observacoes"] == 572
    assert segunda["observacoes"] == 572

    assert primeira["parametros_livres"] == 12
    assert segunda["parametros_livres"] == 48

    assert np.isclose(
        primeira["BIC"],
        RESULTADOS_REAIS["bic_primeira"],
        atol=TOLERANCIA_RESULTADOS,
        rtol=0
    )

    assert np.isclose(
        segunda["BIC"],
        RESULTADOS_REAIS["bic_segunda"],
        atol=TOLERANCIA_RESULTADOS,
        rtol=0
    )

    assert vencedor == "primeira_ordem"


def test_segunda_ordem_integracao(
    dados_reais,
    tmp_path,
    monkeypatch
):
    # Executa a Parte B em diretórios temporários.

    pasta_tabelas, pasta_figuras = (
        configurar_saida_temporaria(
            tmp_path,
            monkeypatch
        )
    )

    resumo = analisar_segunda_ordem(
        dados_reais[SERRA]
    )

    assert resumo["trincas_validas"] == 572

    assert (
        resumo["transicoes_proibidas_verificadas"]
        == 192
    )

    assert resumo["modelo_menor_BIC"] == "primeira_ordem"

    arquivos = [
        "e8_serra_segunda_ordem_C16.csv",
        "e8_serra_segunda_ordem_P16.csv",
        "e8_serra_primeira_ordem_P.csv",
        "e8_serra_comparacao_bic.csv",
        "e8_serra_estacionaria_16.csv",
        "e8_serra_comparacao_estacionarias.csv",
    ]

    for nome in arquivos:

        caminho = pasta_tabelas / nome

        assert caminho.exists()
        assert caminho.stat().st_size > 0

    conferir_png(
        pasta_figuras / "e8_serra_comparacao_bic.png"
    )

    P16 = pd.read_csv(
        pasta_tabelas / "e8_serra_segunda_ordem_P16.csv",
        index_col=0
    ).to_numpy(dtype=float)

    assert P16.shape == (16, 16)

    assert verificar_segunda_ordem(P16) == 192

    tabela_pi = pd.read_csv(
        pasta_tabelas / "e8_serra_estacionaria_16.csv"
    )

    assert len(tabela_pi) == 16

    assert np.isclose(
        tabela_pi["probabilidade_estacionaria"].sum(),
        1,
        atol=TOLERANCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DE INTEGRAÇÃO — PARTE C
# --------------------------------------------------

def test_indicadores_78_municipios(dados_reais):
    # Confere que todos os municípios são elegíveis.

    resultados = []

    for codigo, segmentos in dados_reais.items():

        resultado = calcular_indicadores_municipio(
            codigo,
            segmentos
        )

        if resultado is not None:
            resultados.append(resultado)

    assert len(resultados) == 78

    tabela = pd.DataFrame(resultados)

    assert tabela["codigo_ibge"].is_unique

    assert (
        tabela["transicoes_validas"] > 0
    ).all()

    assert tabela["pi4"].between(
        0, 1
    ).all()

    assert tabela["lambda2_modulo"].between(
        0, 1 + TOLERANCIA
    ).all()

    assert np.isfinite(
        tabela["m14"]
    ).all()

    assert (
        tabela["m14"] > 0
    ).all()


def test_populacao_cobre_municipios(
    dados_reais,
    populacao_real
):
    # Verifica a correspondência dos 78 códigos com a população.

    codigos_dados = set(
        dados_reais.keys()
    )

    codigos_populacao = set(
        populacao_real["codigo_ibge"]
    )

    assert codigos_dados.issubset(
        codigos_populacao
    )


def test_top10_ordenacao_real(
    dados_reais
):
    # Confere ordenação e contagens dos dez maiores pi4.

    registros = []

    for codigo, segmentos in dados_reais.items():

        resultado = calcular_indicadores_municipio(
            codigo,
            segmentos
        )

        if resultado is not None:
            registros.append(resultado)

    tabela = pd.DataFrame(registros)

    top10 = tabela.sort_values(
        ["pi4", "codigo_ibge"],
        ascending=[False, True]
    ).head(10)

    assert len(top10) == 10

    assert top10["pi4"].is_monotonic_decreasing

    assert (
        top10["transicoes_validas"] > 0
    ).all()

    for _, linha in top10.iterrows():

        codigo = linha["codigo_ibge"]

        C = contar_transicoes(
            dados_reais[codigo]
        )

        assert (
            linha["transicoes_validas"]
            == int(C.sum())
        )


def test_municipios_integracao(
    dados_reais,
    tmp_path,
    monkeypatch
):
    # Executa a Parte C sem sobrescrever resultados reais.

    pasta_tabelas, pasta_figuras = (
        configurar_saida_temporaria(
            tmp_path,
            monkeypatch
        )
    )

    resumo = analisar_municipios(
        dados_reais
    )

    assert resumo["municipios_elegiveis"] == 78

    assert resumo["municipios_inelegiveis"] == 0

    assert resumo["grafico_populacao_gerado"] is True

    assert resumo["municipios_com_populacao"] == 78

    arquivo_indicadores = (
        pasta_tabelas / "e8_municipios_indicadores.csv"
    )

    arquivo_top10 = (
        pasta_tabelas / "e8_municipios_top10_pi4.csv"
    )

    assert arquivo_indicadores.exists()
    assert arquivo_top10.exists()

    indicadores = pd.read_csv(
        arquivo_indicadores,
        dtype={"codigo_ibge": str}
    )

    top10 = pd.read_csv(
        arquivo_top10,
        dtype={"codigo_ibge": str}
    )

    assert len(indicadores) == 78
    assert len(top10) == 10

    assert indicadores["codigo_ibge"].is_unique

    assert (
        indicadores["populacao_2022"] > 0
    ).all()

    assert top10["pi4"].is_monotonic_decreasing

    conferir_png(
        pasta_figuras / "e8_municipios_pi4_populacao.png"
    )


# --------------------------------------------------
# TESTE DA EXECUÇÃO COMPLETA
# --------------------------------------------------

def test_executar_etapa8(
    tmp_path,
    monkeypatch
):
    # Executa as três partes e grava somente em tmp_path.
    # Os dados de entrada reais permanecem inalterados.

    pasta_tabelas, pasta_figuras = (
        configurar_saida_temporaria(
            tmp_path,
            monkeypatch
        )
    )

    executar()

    arquivo_resumo = (
        pasta_tabelas / "e8_resumo.csv"
    )

    assert arquivo_resumo.exists()

    resumo = pd.read_csv(
        arquivo_resumo
    )

    assert len(resumo) == 1

    linha = resumo.iloc[0]

    assert np.isclose(
        linha["parte_A_G2"],
        RESULTADOS_REAIS["G2"],
        atol=TOLERANCIA_G2,
        rtol=0
    )

    assert linha["parte_A_graus_liberdade"] == 11

    assert linha["parte_B_trincas_validas"] == 572

    assert (
        linha["parte_B_modelo_menor_BIC"]
        == "primeira_ordem"
    )

    assert linha["parte_C_municipios_elegiveis"] == 78

    # Confere arquivos principais das três partes.
    arquivos_csv = [
        "e8_sazonal_C_A.csv",
        "e8_sazonal_C_B.csv",
        "e8_sazonal_P_A.csv",
        "e8_sazonal_P_B.csv",
        "e8_sazonal_A_anual.csv",
        "e8_sazonalidade_teste_g2.csv",
        "e8_sazonalidade_graus_liberdade.csv",
        "e8_serra_segunda_ordem_P16.csv",
        "e8_serra_comparacao_bic.csv",
        "e8_serra_estacionaria_16.csv",
        "e8_municipios_indicadores.csv",
        "e8_municipios_top10_pi4.csv",
        "e8_resumo.csv",
    ]

    for nome in arquivos_csv:

        caminho = pasta_tabelas / nome

        assert caminho.exists(), (
            f"CSV não gerado: {nome}"
        )

        assert caminho.stat().st_size > 0

    arquivos_png = [
        "e8_sazonalidade_matrizes.png",
        "e8_serra_comparacao_bic.png",
        "e8_municipios_pi4_populacao.png",
    ]

    for nome in arquivos_png:

        conferir_png(
            pasta_figuras / nome
        )


# [/IA]