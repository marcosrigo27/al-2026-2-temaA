# [IA] ChatGPT – 01/12/2026 – testes automatizados da Etapa 6

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import src.etapa6 as etapa6

from src.etapa5 import preparar_segmentos
from src.etapa1 import gerar_semanas_esperadas

from src.etapa6 import (
    validar_probabilidades,
    carregar_probabilidades,
    tornar_absorventes,
    separar_blocos,
    matriz_fundamental,
    calcular_tempos_absorcao,
    analisar_tempo_ate_vermelho,
    analisar_vermelho_antes_verde,
    identificar_episodios,
    intervalo_wilson,
    calcular_episodios_empiricos,
    serie_neumann,
    verificar_serie_neumann,
    salvar_matriz,
    salvar_blocos,
    grafico_neumann,
    grafico_episodios,
    conferir_referencia,
    analisar_localidade,
    executar,
)


# --------------------------------------------------
# CONFIGURAÇÕES
# --------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent

TOLERANCIA = 1e-10
TOLERANCIA_REFERENCIA = 1e-6

LOCALIDADES = [
    "serra",
    "vila_velha",
    "es_agregado",
]

CODIGOS = {
    "serra": ["3205002"],
    "vila_velha": ["3205200"],
    "es_agregado": None,
}

# Matriz de referência da Tabela 1 do professor.
P_REFERENCIA = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])

T_REFERENCIA = np.array([
    46.873065,
    39.473684,
    26.470588,
])

VAR_REFERENCIA = np.array([
    1788.363542,
    1732.320352,
    1427.271899,
])

B_REFERENCIA = np.array([
    [0.742718, 0.257282],
    [0.461165, 0.538835],
])

# Matriz artificial com probabilidades iguais.
P_UNIFORME = np.full((4, 4), 0.25)

# Resultados reais informados após a execução da Etapa 6.
RESULTADOS_REAIS = {
    "serra": {
        "B24": 0.360656,
        "empirica": 0.333333,
        "completos": 12,
    },
    "vila_velha": {
        "B24": 0.385965,
        "empirica": 0.466667,
        "completos": 15,
    },
    "es_agregado": {
        "B24": 0.292718,
        "empirica": 0.265645,
        "completos": 783,
    },
}


# --------------------------------------------------
# FUNÇÃO AUXILIAR DOS TESTES
# --------------------------------------------------

def criar_csv_temporario(tmp_path, indices, niveis):
    # Cria um CSV artificial com semanas epidemiológicas válidas.

    calendario = gerar_semanas_esperadas()

    linhas = calendario.iloc[indices]

    dados = pd.DataFrame({
        "data_iniSE": linhas["data"].dt.strftime(
            "%Y-%m-%d"
        ).tolist(),
        "SE": linhas["SE"].tolist(),
        "nivel": niveis,
        "versao_modelo": ["teste"] * len(indices),
    })

    arquivo = tmp_path / "municipio_teste.csv"

    dados.to_csv(arquivo, index=False)

    return arquivo


# --------------------------------------------------
# TESTES DE VALIDAÇÃO DAS PROBABILIDADES
# --------------------------------------------------

def test_validar_matriz_estocastica():
    # Verifica uma matriz válida.

    resultado = validar_probabilidades(P_REFERENCIA)

    np.testing.assert_allclose(
        resultado,
        P_REFERENCIA,
        atol=TOLERANCIA,
        rtol=0
    )


def test_rejeitar_matriz_dimensao_incorreta():
    # A matriz deve possuir dimensão 4x4.

    P = np.eye(3)

    with pytest.raises(ValueError):
        validar_probabilidades(P)


def test_rejeitar_probabilidades_negativas():
    # Probabilidades negativas devem ser rejeitadas.

    P = P_UNIFORME.copy()

    P[0, 0] = -0.2

    with pytest.raises(ValueError):
        validar_probabilidades(P)


def test_rejeitar_linhas_soma_incorreta():
    # Cada linha precisa somar 1.

    P = P_UNIFORME.copy()

    P[0, 0] = 0.5

    with pytest.raises(ValueError):
        validar_probabilidades(P)


@pytest.mark.parametrize(
    "valor",
    [np.nan, np.inf, -np.inf]
)
def test_rejeitar_probabilidades_nao_finitas(valor):
    # Rejeita NaN e infinito.

    P = P_UNIFORME.copy()

    P[0, 0] = valor

    with pytest.raises(ValueError):
        validar_probabilidades(P)


# --------------------------------------------------
# TESTES DOS ESTADOS ABSORVENTES
# --------------------------------------------------

def test_tornar_nivel4_absorvente():
    # O nível 4 deve permanecer no próprio estado.

    P = tornar_absorventes(
        P_REFERENCIA,
        [4]
    )

    np.testing.assert_allclose(
        P[3],
        [0, 0, 0, 1],
        atol=TOLERANCIA,
        rtol=0
    )

    # As outras linhas não devem mudar.
    np.testing.assert_allclose(
        P[:3],
        P_REFERENCIA[:3],
        atol=TOLERANCIA,
        rtol=0
    )


def test_tornar_niveis1_e4_absorventes():
    # Os níveis 1 e 4 devem ser absorventes.

    P = tornar_absorventes(
        P_REFERENCIA,
        [1, 4]
    )

    np.testing.assert_allclose(
        P[0],
        [1, 0, 0, 0],
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        P[3],
        [0, 0, 0, 1],
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        P[1:3],
        P_REFERENCIA[1:3],
        atol=TOLERANCIA,
        rtol=0
    )


def test_rejeitar_estado_absorvente_invalido():
    # Não existem estados fora dos níveis 1 a 4.

    with pytest.raises(ValueError):
        tornar_absorventes(
            P_REFERENCIA,
            [5]
        )


# --------------------------------------------------
# TESTES DOS BLOCOS Q E R
# --------------------------------------------------

def test_blocos_nivel4_absorvente():
    # Q deve ser 3x3 e R deve ser 3x1.

    P = tornar_absorventes(
        P_REFERENCIA,
        [4]
    )

    Q, R = separar_blocos(
        P,
        [1, 2, 3],
        [4]
    )

    assert Q.shape == (3, 3)
    assert R.shape == (3, 1)

    np.testing.assert_allclose(
        Q,
        P_REFERENCIA[:3, :3],
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        R,
        P_REFERENCIA[:3, 3:4],
        atol=TOLERANCIA,
        rtol=0
    )


def test_blocos_verde_vermelho():
    # Q representa os estados 2 e 3.
    # R representa as chegadas aos estados 1 e 4.

    P = tornar_absorventes(
        P_REFERENCIA,
        [1, 4]
    )

    Q, R = separar_blocos(
        P,
        [2, 3],
        [1, 4]
    )

    esperado_Q = np.array([
        [0.65, 0.13],
        [0.15, 0.65],
    ])

    esperado_R = np.array([
        [0.20, 0.02],
        [0.05, 0.15],
    ])

    np.testing.assert_allclose(
        Q,
        esperado_Q,
        atol=TOLERANCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        R,
        esperado_R,
        atol=TOLERANCIA,
        rtol=0
    )


def test_rejeitar_blocos_incorretos():
    # Os conjuntos de estados não podem se sobrepor.

    with pytest.raises(ValueError):
        separar_blocos(
            P_REFERENCIA,
            [1, 2, 3],
            [3, 4]
        )


# --------------------------------------------------
# TESTES DA MATRIZ FUNDAMENTAL
# --------------------------------------------------

def test_matriz_fundamental_artificial():
    # Confere N = (I - Q)^-1.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    np.testing.assert_allclose(
        (np.eye(2) - Q) @ N,
        np.eye(2),
        atol=TOLERANCIA,
        rtol=0
    )


def test_matriz_fundamental_referencia():
    # Confere a matriz fundamental para o nível 4 absorvente.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    Q = resultado["Q"]
    N = resultado["N"]

    np.testing.assert_allclose(
        (np.eye(3) - Q) @ N,
        np.eye(3),
        atol=TOLERANCIA,
        rtol=0
    )


def test_matriz_fundamental_metodo_independente():
    # Compara com a solução de um sistema linear.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    esperado = np.linalg.solve(
        np.eye(2) - Q,
        np.eye(2)
    )

    np.testing.assert_allclose(
        N,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_rejeitar_cadeia_sem_absorcao():
    # Q igual à identidade não possui absorção.

    Q = np.eye(2)

    with pytest.raises(ValueError):
        matriz_fundamental(Q)


# --------------------------------------------------
# TESTES DOS TEMPOS E VARIÂNCIAS
# --------------------------------------------------

def test_tempos_absorcao():
    # Confere t = N * 1.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    N = resultado["N"]

    esperado = N @ np.ones(3)

    np.testing.assert_allclose(
        resultado["t"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_variancia_absorcao():
    # Confere Var = (2N - I)t - t*t.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    N = resultado["N"]
    t = resultado["t"]

    esperado = (
        (2 * N - np.eye(3)) @ t
        - t * t
    )

    np.testing.assert_allclose(
        resultado["variancia"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_desvio_padrao_absorcao():
    # O desvio-padrão é a raiz da variância.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    esperado = np.sqrt(
        resultado["variancia"]
    )

    np.testing.assert_allclose(
        resultado["desvio_padrao"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_nivel4_tempo_absorcao_zero():
    # Quem já está no nível 4 não precisa esperar pela chegada.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    tabela = resultado["tabela"]

    linha = tabela[
        tabela["nivel_inicial"] == 4
    ].iloc[0]

    assert linha["tempo_medio"] == 0
    assert linha["variancia"] == 0
    assert linha["desvio_padrao"] == 0


# --------------------------------------------------
# TESTES DAS PROBABILIDADES DE ABSORÇÃO
# --------------------------------------------------

def test_matriz_B():
    # Confere B = N * R.

    resultado = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    esperado = (
        resultado["N"] @ resultado["R"]
    )

    np.testing.assert_allclose(
        resultado["B"],
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_matriz_B_estocastica():
    # Verificação obrigatória B * 1 = 1.

    resultado = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    B = resultado["B"]

    assert B.shape == (2, 2)

    assert np.all(B >= 0)

    np.testing.assert_allclose(
        B @ np.ones(2),
        np.ones(2),
        atol=TOLERANCIA,
        rtol=0
    )


def test_probabilidade_vermelho_antes_verde():
    # Verifica os valores de B da Tabela 1.

    resultado = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    np.testing.assert_allclose(
        resultado["B"],
        B_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )


# --------------------------------------------------
# TESTES DOS EPISÓDIOS EMPÍRICOS
# --------------------------------------------------

def test_identificar_episodios():
    # Identifica episódios que começam em 1 -> 2.

    segmentos = [
        [1, 2, 3, 4, 1, 2, 3, 1],
        [1, 2, 3],
        [1, 2, 4],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    assert len(episodios) == 4

    assert int(episodios["completo"].sum()) == 3

    assert int(episodios["censurado"].sum()) == 1

    assert int(
        (episodios["destino"] == 4).sum()
    ) == 2

    assert int(
        (episodios["destino"] == 1).sum()
    ) == 1


def test_episodio_termina_primeira_chegada():
    # O episódio deve terminar na primeira visita a 1 ou 4.

    segmentos = [
        [1, 2, 3, 1, 4],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    assert len(episodios) == 1

    assert episodios.iloc[0]["destino"] == 1

    assert episodios.iloc[0]["duracao_semanas"] == 2


def test_episodio_censurado():
    # Um episódio sem chegada a 1 ou 4 é censurado.

    segmentos = [
        [1, 2, 2, 3],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    assert len(episodios) == 1

    assert bool(
        episodios.iloc[0]["censurado"]
    )

    assert pd.isna(
        episodios.iloc[0]["destino"]
    )


def test_episodios_nao_atravessam_lacunas(
    tmp_path
):
    # Cria uma lacuna de uma semana no CSV artificial.

    arquivo = criar_csv_temporario(
        tmp_path,
        [0, 1, 3, 4],
        [1, 2, 3, 4]
    )

    calendario = gerar_semanas_esperadas()

    segmentos = preparar_segmentos(
        arquivo,
        calendario
    )

    assert segmentos == [
        [1, 2],
        [3, 4],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    # A chegada ao nível 4 após a lacuna não conta.
    assert len(episodios) == 1

    assert int(
        episodios["censurado"].sum()
    ) == 1

    assert int(
        (episodios["destino"] == 4).sum()
    ) == 0


def test_episodios_municipios_separados():
    # Não conecta séries de municípios diferentes.

    segmentos = [
        [1, 2, 3],
        [4, 1, 3],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    assert len(episodios) == 1

    assert bool(
        episodios.iloc[0]["censurado"]
    )


# --------------------------------------------------
# TESTES DO INTERVALO DE WILSON
# --------------------------------------------------

def test_intervalo_wilson():
    # Testa o intervalo para 4 sucessos em 12 episódios.

    inferior, superior = intervalo_wilson(
        4,
        12
    )

    proporcao = 4 / 12

    assert 0 <= inferior <= proporcao
    assert proporcao <= superior <= 1

    # Conferência independente da fórmula.
    z = 1.959963984540054

    denominador = 1 + z**2 / 12

    centro = (
        proporcao + z**2 / 24
    ) / denominador

    margem = (
        z / denominador
        * np.sqrt(
            proporcao * (1 - proporcao) / 12
            + z**2 / (4 * 12**2)
        )
    )

    assert np.isclose(
        inferior,
        centro - margem,
        atol=TOLERANCIA,
        rtol=0
    )

    assert np.isclose(
        superior,
        centro + margem,
        atol=TOLERANCIA,
        rtol=0
    )


def test_intervalo_wilson_sem_episodios():
    # Não inventa intervalo quando não há observações.

    inferior, superior = intervalo_wilson(
        0,
        0
    )

    assert np.isnan(inferior)
    assert np.isnan(superior)


@pytest.mark.parametrize(
    "sucessos,total",
    [
        (-1, 10),
        (11, 10),
        (1, -1),
    ]
)
def test_intervalo_wilson_rejeita_valores_invalidos(
    sucessos,
    total
):
    # Rejeita contagens inconsistentes.

    with pytest.raises(ValueError):
        intervalo_wilson(
            sucessos,
            total
        )


def test_proporcao_empirica():
    # Compara a proporção observada com B.

    segmentos = [
        [1, 2, 4],
        [1, 2, 3, 4],
        [1, 2, 1],
        [1, 2, 3],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    B = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )["B"]

    resultado = calcular_episodios_empiricos(
        episodios,
        B
    )

    assert resultado["episodios_identificados"] == 4

    assert resultado["episodios_completos"] == 3

    assert resultado["episodios_censurados"] == 1

    assert resultado["terminaram_vermelho"] == 2

    assert resultado["terminaram_verde"] == 1

    assert np.isclose(
        resultado["proporcao_empirica_vermelho"],
        2 / 3,
        atol=TOLERANCIA,
        rtol=0
    )

    assert (
        resultado["ic95_inferior"]
        <= 2 / 3
        <= resultado["ic95_superior"]
    )


def test_empirico_sem_episodios():
    # Ausência de episódios não deve gerar proporção fictícia.

    episodios = identificar_episodios(
        [[1, 1, 3, 4]]
    )

    B = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )["B"]

    resultado = calcular_episodios_empiricos(
        episodios,
        B
    )

    assert resultado["episodios_completos"] == 0

    assert np.isnan(
        resultado["proporcao_empirica_vermelho"]
    )


# --------------------------------------------------
# TESTES DA SÉRIE DE NEUMANN
# --------------------------------------------------

def test_serie_neumann():
    # Compara a soma parcial com a matriz fundamental.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    tabela, soma = serie_neumann(
        Q,
        N,
        max_termos=1024
    )

    assert len(tabela) > 1

    assert tabela["K"].iloc[0] == 0

    assert (
        tabela["erro_relativo_norma1"].iloc[-1]
        < TOLERANCIA
    )

    np.testing.assert_allclose(
        soma,
        N,
        atol=TOLERANCIA,
        rtol=TOLERANCIA
    )


def test_neumann_valores_crescentes_K():
    # Verifica K = 0, 1, 2, 4, 8, ...

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    tabela, soma = serie_neumann(
        Q,
        N,
        max_termos=1024
    )

    valores = tabela["K"].tolist()

    assert valores[0] == 0

    for anterior, atual in zip(
        valores[1:-1],
        valores[2:]
    ):
        assert atual == anterior * 2


def test_neumann_discrepancia_diminui():
    # Verifica a convergência para N.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    tabela, soma = serie_neumann(
        Q,
        N,
        max_termos=1024
    )

    erros = tabela[
        "erro_relativo_norma1"
    ].to_numpy()

    # Permite pequenos erros de arredondamento.
    assert np.all(
        np.diff(erros) <= TOLERANCIA
    )

    assert erros[-1] < erros[0]


def test_neumann_conferencia_independente():
    # Confere uma soma parcial por cálculo direto.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    tabela, soma = serie_neumann(
        Q,
        N,
        max_termos=1024
    )

    K_final = int(
        tabela["K"].iloc[-1]
    )

    esperado = np.zeros((2, 2))

    for k in range(K_final + 1):

        esperado += np.linalg.matrix_power(
            Q,
            k
        )

    np.testing.assert_allclose(
        soma,
        esperado,
        atol=TOLERANCIA,
        rtol=0
    )


def test_verificar_serie_neumann():
    # Confere a função que registra as discrepâncias.

    Q = np.array([
        [0.2, 0.1],
        [0.1, 0.3],
    ])

    N = matriz_fundamental(Q)

    resultado = verificar_serie_neumann(
        Q,
        N
    )

    assert resultado["K_final"] >= 0

    assert resultado["erro_relativo_final"] < TOLERANCIA

    assert resultado["erro_absoluto_final"] >= 0

    np.testing.assert_allclose(
        resultado["soma_final"],
        N,
        atol=TOLERANCIA,
        rtol=TOLERANCIA
    )


# --------------------------------------------------
# TESTES DA TABELA 1 DO PROFESSOR
# --------------------------------------------------

def test_tempos_tabela1():
    # Reproduz os tempos médios do professor.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    np.testing.assert_allclose(
        resultado["t"],
        T_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )


def test_variancias_tabela1():
    # Reproduz as variâncias do professor.

    resultado = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    np.testing.assert_allclose(
        resultado["variancia"],
        VAR_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )


def test_probabilidades_tabela1():
    # Reproduz a matriz B do professor.

    resultado = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    np.testing.assert_allclose(
        resultado["B"],
        B_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )


def test_conferencia_tabela1_csv(
    tmp_path,
    monkeypatch
):
    # Salva a conferência em uma pasta temporária.

    monkeypatch.setattr(
        etapa6,
        "PASTA_TABELAS",
        tmp_path
    )

    conferir_referencia()

    arquivo = (
        tmp_path / "e6_conferencia_tabela1.csv"
    )

    assert arquivo.exists()

    tabela = pd.read_csv(arquivo)

    assert len(tabela) == 10

    assert (
        tabela["erro_absoluto"]
        <= TOLERANCIA_REFERENCIA
    ).all()


# --------------------------------------------------
# TESTES DA GERAÇÃO DOS CSVs
# --------------------------------------------------

def test_salvar_matriz_csv(
    tmp_path,
    monkeypatch
):
    # Salva uma matriz artificial sem alterar resultados reais.

    monkeypatch.setattr(
        etapa6,
        "PASTA_TABELAS",
        tmp_path
    )

    matriz = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])

    salvar_matriz(
        "teste",
        "B",
        matriz,
        ["nivel_2", "nivel_3"],
        ["nivel_1", "nivel_4"]
    )

    arquivo = tmp_path / "e6_teste_B.csv"

    assert arquivo.exists()

    tabela = pd.read_csv(
        arquivo,
        index_col=0
    )

    assert tabela.shape == (2, 2)

    np.testing.assert_allclose(
        tabela.to_numpy(dtype=float),
        matriz,
        atol=TOLERANCIA,
        rtol=0
    )


def test_salvar_blocos_csv(
    tmp_path,
    monkeypatch
):
    # Confere os arquivos das matrizes Q, R, N e B.

    monkeypatch.setattr(
        etapa6,
        "PASTA_TABELAS",
        tmp_path
    )

    resultado = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    salvar_blocos(
        "teste",
        "verde_vermelho",
        resultado,
        [2, 3],
        [1, 4]
    )

    arquivos = [
        "e6_teste_verde_vermelho_P_absorvente.csv",
        "e6_teste_verde_vermelho_Q.csv",
        "e6_teste_verde_vermelho_R.csv",
        "e6_teste_verde_vermelho_N.csv",
        "e6_teste_verde_vermelho_B.csv",
    ]

    for nome in arquivos:

        arquivo = tmp_path / nome

        assert arquivo.exists()
        assert arquivo.stat().st_size > 0


# --------------------------------------------------
# TESTES DOS GRÁFICOS
# --------------------------------------------------

def test_grafico_neumann(
    tmp_path,
    monkeypatch
):
    # Gera o gráfico da série de Neumann em pasta temporária.

    monkeypatch.setattr(
        etapa6,
        "PASTA_FIGURAS",
        tmp_path
    )

    resultado_t = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    resultado_B = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    neumann_t = verificar_serie_neumann(
        resultado_t["Q"],
        resultado_t["N"]
    )

    neumann_B = verificar_serie_neumann(
        resultado_B["Q"],
        resultado_B["N"]
    )

    grafico_neumann(
        "serra",
        [
            ("4 absorvente", neumann_t["tabela"]),
            ("1 e 4 absorventes", neumann_B["tabela"])
        ],
        "teste"
    )

    arquivo = tmp_path / "e6_serra_neumann.png"

    assert arquivo.exists()
    assert arquivo.stat().st_size > 0

    imagem = plt.imread(arquivo)

    assert imagem.ndim == 3


def test_grafico_episodios(
    tmp_path,
    monkeypatch
):
    # Gera o gráfico teórico x empírico em pasta temporária.

    monkeypatch.setattr(
        etapa6,
        "PASTA_FIGURAS",
        tmp_path
    )

    B = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )["B"]

    segmentos = [
        [1, 2, 4],
        [1, 2, 1],
        [1, 2, 4],
    ]

    episodios = identificar_episodios(
        segmentos
    )

    resultado = calcular_episodios_empiricos(
        episodios,
        B
    )

    grafico_episodios(
        "serra",
        resultado
    )

    arquivo = tmp_path / "e6_serra_episodios.png"

    assert arquivo.exists()
    assert arquivo.stat().st_size > 0

    imagem = plt.imread(arquivo)

    assert imagem.ndim == 3


# --------------------------------------------------
# TESTES DE INTEGRAÇÃO COM MATRIZES REAIS
# --------------------------------------------------

@pytest.mark.parametrize("nome", LOCALIDADES)
def test_matrizes_reais_estocasticas(nome):
    # Lê as matrizes reais somente para conferência.

    P = carregar_probabilidades(nome)

    assert P.shape == (4, 4)

    assert np.all(P >= 0)

    np.testing.assert_allclose(
        P.sum(axis=1),
        np.ones(4),
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize("nome", LOCALIDADES)
def test_absorcao_real_nivel4(nome):
    # Verifica tempos, variâncias e matriz fundamental.

    P = carregar_probabilidades(nome)

    resultado = analisar_tempo_ate_vermelho(
        P
    )

    Q = resultado["Q"]
    N = resultado["N"]

    np.testing.assert_allclose(
        (np.eye(3) - Q) @ N,
        np.eye(3),
        atol=TOLERANCIA,
        rtol=0
    )

    assert np.all(
        resultado["t"] > 0
    )

    assert np.all(
        resultado["variancia"] >= 0
    )

    np.testing.assert_allclose(
        resultado["desvio_padrao"],
        np.sqrt(resultado["variancia"]),
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize("nome", LOCALIDADES)
def test_matriz_B_real(nome):
    # Confere os valores reais da probabilidade 2 -> 4.

    P = carregar_probabilidades(nome)

    resultado = analisar_vermelho_antes_verde(
        P
    )

    B = resultado["B"]

    esperado = RESULTADOS_REAIS[nome]["B24"]

    assert np.isclose(
        B[0, 1],
        esperado,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        B @ np.ones(2),
        np.ones(2),
        atol=TOLERANCIA,
        rtol=0
    )


@pytest.mark.parametrize("nome", LOCALIDADES)
def test_episodios_reais(nome):
    # Calcula os episódios a partir dos segmentos reais.

    segmentos = etapa6.carregar_segmentos(
        CODIGOS[nome]
    )

    episodios = identificar_episodios(
        segmentos
    )

    P = carregar_probabilidades(nome)

    B = analisar_vermelho_antes_verde(
        P
    )["B"]

    resultado = calcular_episodios_empiricos(
        episodios,
        B
    )

    esperado = RESULTADOS_REAIS[nome]

    assert (
        resultado["episodios_completos"]
        == esperado["completos"]
    )

    assert np.isclose(
        resultado["proporcao_empirica_vermelho"],
        esperado["empirica"],
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    assert (
        resultado["episodios_completos"]
        + resultado["episodios_censurados"]
        == resultado["episodios_identificados"]
    )

    assert (
        resultado["terminaram_verde"]
        + resultado["terminaram_vermelho"]
        == resultado["episodios_completos"]
    )

    assert (
        0 <= resultado["ic95_inferior"]
        <= resultado["ic95_superior"] <= 1
    )


@pytest.mark.parametrize("nome", LOCALIDADES)
def test_neumann_matrizes_reais(nome):
    # Confere a convergência das duas matrizes fundamentais.

    P = carregar_probabilidades(nome)

    analise_t = analisar_tempo_ate_vermelho(
        P
    )

    analise_B = analisar_vermelho_antes_verde(
        P
    )

    for analise in [analise_t, analise_B]:

        resultado = verificar_serie_neumann(
            analise["Q"],
            analise["N"]
        )

        assert resultado["erro_relativo_final"] < TOLERANCIA

        assert resultado["K_final"] >= 0

        assert (
            resultado["tabela"]["erro_relativo_norma1"].iloc[-1]
            < TOLERANCIA
        )


# --------------------------------------------------
# TESTES DA EXECUÇÃO COMPLETA
# --------------------------------------------------

@pytest.mark.parametrize("nome", LOCALIDADES)
def test_analisar_localidade_real(
    nome,
    tmp_path,
    monkeypatch
):
    # Lê os dados reais e salva os resultados em pastas temporárias.

    pasta_tabelas = tmp_path / "tabelas"
    pasta_figuras = tmp_path / "figuras"

    pasta_tabelas.mkdir()
    pasta_figuras.mkdir()

    monkeypatch.setattr(
        etapa6,
        "PASTA_TABELAS",
        pasta_tabelas
    )

    monkeypatch.setattr(
        etapa6,
        "PASTA_FIGURAS",
        pasta_figuras
    )

    resumo = analisar_localidade(
        nome,
        CODIGOS[nome]
    )

    esperado = RESULTADOS_REAIS[nome]

    assert resumo["localidade"] == nome

    assert np.isclose(
        resumo["B_2_para_4"],
        esperado["B24"],
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    assert (
        resumo["episodios_completos"]
        == esperado["completos"]
    )

    assert np.isclose(
        resumo["proporcao_empirica_vermelho"],
        esperado["empirica"],
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    assert resumo["erro_B_soma1"] <= TOLERANCIA

    assert resumo["erro_neumann_vermelho"] < TOLERANCIA

    assert (
        resumo["erro_neumann_verde_vermelho"]
        < TOLERANCIA
    )

    # Confere os CSVs gerados.
    arquivos_csv = [
        f"e6_{nome}_tempos.csv",
        f"e6_{nome}_probabilidades.csv",
        f"e6_{nome}_episodios.csv",
        f"e6_{nome}_empirico.csv",
        f"e6_{nome}_neumann_vermelho.csv",
        f"e6_{nome}_neumann_verde_vermelho.csv",
        f"e6_{nome}_vermelho_N.csv",
        f"e6_{nome}_verde_vermelho_B.csv",
    ]

    for arquivo in arquivos_csv:

        caminho = pasta_tabelas / arquivo

        assert caminho.exists(), (
            f"Arquivo não gerado: {arquivo}"
        )

        assert caminho.stat().st_size > 0

    # Confere os gráficos.
    arquivos_png = [
        f"e6_{nome}_neumann.png",
        f"e6_{nome}_episodios.png",
    ]

    for arquivo in arquivos_png:

        caminho = pasta_figuras / arquivo

        assert caminho.exists()
        assert caminho.stat().st_size > 0


def test_executar_etapa6(
    tmp_path,
    monkeypatch
):
    # Executa a Etapa 6 completa sem sobrescrever resultados reais.

    pasta_tabelas = tmp_path / "tabelas"
    pasta_figuras = tmp_path / "figuras"

    monkeypatch.setattr(
        etapa6,
        "PASTA_TABELAS",
        pasta_tabelas
    )

    monkeypatch.setattr(
        etapa6,
        "PASTA_FIGURAS",
        pasta_figuras
    )

    executar()

    arquivo_resumo = (
        pasta_tabelas / "e6_resumo.csv"
    )

    assert arquivo_resumo.exists()

    resumo = pd.read_csv(
        arquivo_resumo
    )

    assert len(resumo) == 3

    assert set(resumo["localidade"]) == set(
        LOCALIDADES
    )

    for nome in LOCALIDADES:

        linha = resumo[
            resumo["localidade"] == nome
        ].iloc[0]

        esperado = RESULTADOS_REAIS[nome]

        assert np.isclose(
            linha["B_2_para_4"],
            esperado["B24"],
            atol=TOLERANCIA_REFERENCIA,
            rtol=0
        )

        assert (
            linha["episodios_completos"]
            == esperado["completos"]
        )

        assert np.isclose(
            linha["proporcao_empirica_vermelho"],
            esperado["empirica"],
            atol=TOLERANCIA_REFERENCIA,
            rtol=0
        )

        assert linha["erro_B_soma1"] <= TOLERANCIA

    # Confere a Tabela 1 do professor.
    assert (
        pasta_tabelas / "e6_conferencia_tabela1.csv"
    ).exists()

    # Confere os gráficos das três localidades.
    for nome in LOCALIDADES:

        assert (
            pasta_figuras / f"e6_{nome}_neumann.png"
        ).exists()

        assert (
            pasta_figuras / f"e6_{nome}_episodios.png"
        ).exists()


# [/IA]