# [IA] ChatGPT – 01/12/2026 – Etapa 6: cadeias absorventes

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import linalg
from scipy.stats import norm

from src.etapa3 import carregar_matriz
from src.etapa5 import carregar_segmentos


# Caminhos do projeto
RAIZ = Path(__file__).resolve().parent.parent

PASTA_TABELAS = RAIZ / "results" / "tabelas"
PASTA_FIGURAS = RAIZ / "results" / "figuras"

# Municípios
SERRA = "3205002"
VILA_VELHA = "3205200"

LOCALIDADES = {
    "serra": [SERRA],
    "vila_velha": [VILA_VELHA],
    "es_agregado": None,
}

NOMES = {
    "serra": "Serra",
    "vila_velha": "Vila Velha",
    "es_agregado": "Espírito Santo agregado",
}

# Configurações numéricas
TOLERANCIA = 1e-10
TOLERANCIA_REFERENCIA = 1e-6

# Limite para conferir a série de Neumann
MAX_TERMOS_NEUMANN = 65536

# Matriz de referência do professor
P_REFERENCIA = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])

# Valores da Tabela 1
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


def validar_probabilidades(P):
    # Verifica as propriedades da matriz estocástica.

    P = np.asarray(P, dtype=float)

    if P.shape != (4, 4):
        raise ValueError(
            "A matriz de transição deve possuir dimensão 4x4."
        )

    if not np.all(np.isfinite(P)):
        raise ValueError(
            "A matriz contém valores não finitos."
        )

    if np.any(P < -TOLERANCIA):
        raise ValueError(
            "A matriz contém probabilidades negativas."
        )

    if not np.allclose(
        P.sum(axis=1),
        1,
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "As linhas da matriz não somam 1."
        )

    return P


def carregar_probabilidades(nome):
    # Reaproveita a leitura das matrizes da Etapa 3.
    # Corrige apenas pequenos arredondamentos numéricos.

    P = carregar_matriz(nome)

    P = np.asarray(P, dtype=float)

    if np.any(P < 0):
        if np.any(P < -TOLERANCIA):
            raise ValueError(
                f"Probabilidades negativas em {nome}."
            )

        P = np.maximum(P, 0)

    somas = P.sum(axis=1, keepdims=True)

    if np.any(somas <= 0):
        raise ValueError(
            f"Existem linhas sem probabilidades em {nome}."
        )

    P = P / somas

    return validar_probabilidades(P)


def tornar_absorventes(P, estados):
    # Torna os estados informados absorventes.
    # Os números dos estados seguem os níveis 1 a 4.

    P = validar_probabilidades(P)

    P_abs = P.copy()

    for estado in estados:

        if estado not in (1, 2, 3, 4):
            raise ValueError(
                "Os estados devem estar entre 1 e 4."
            )

        indice = estado - 1

        P_abs[indice, :] = 0
        P_abs[indice, indice] = 1

    return validar_probabilidades(P_abs)


def separar_blocos(P, transientes, absorventes):
    # Separa os blocos Q e R da cadeia absorvente.

    if set(transientes) & set(absorventes):
        raise ValueError(
            "Estados transientes e absorventes se sobrepõem."
        )

    if sorted(transientes + absorventes) != [1, 2, 3, 4]:
        raise ValueError(
            "Os estados devem formar o conjunto {1, 2, 3, 4}."
        )

    indices_t = [i - 1 for i in transientes]
    indices_a = [i - 1 for i in absorventes]

    Q = P[np.ix_(indices_t, indices_t)]

    R = P[np.ix_(indices_t, indices_a)]

    return Q, R


def matriz_fundamental(Q):
    # Calcula N = (I - Q)^-1.
    # Verifica se a absorção ocorre com probabilidade 1.

    Q = np.asarray(Q, dtype=float)

    n = Q.shape[0]

    if Q.shape != (n, n):
        raise ValueError(
            "A matriz Q deve ser quadrada."
        )

    raio_espectral = max(
        abs(linalg.eigvals(Q))
    )

    if raio_espectral >= 1 - 1e-12:
        raise ValueError(
            "A cadeia não possui absorção garantida "
            "com tempo médio finito."
        )

    I = np.eye(n)

    A = I - Q

    # Inversão direta para a matriz fundamental.
    N = linalg.inv(A)

    erro = np.linalg.norm(
        A @ N - I,
        ord=np.inf
    )

    if erro > TOLERANCIA:
        raise ValueError(
            "A matriz fundamental não satisfez "
            "(I - Q)N = I."
        )

    return N


def calcular_tempos_absorcao(N):
    # Calcula média, variância e desvio-padrão.

    n = N.shape[0]

    I = np.eye(n)

    uns = np.ones(n)

    # Tempo médio até a primeira absorção
    t = N @ uns

    # Variância do tempo até a absorção
    variancia = (
        (2 * N - I) @ t
        - t * t
    )

    # Corrige somente arredondamentos negativos pequenos.
    if np.any(variancia < -TOLERANCIA):
        raise ValueError(
            "Foram encontradas variâncias negativas."
        )

    variancia = np.maximum(variancia, 0)

    desvio_padrao = np.sqrt(variancia)

    return t, variancia, desvio_padrao


def analisar_tempo_ate_vermelho(P):
    # Torna o nível 4 absorvente.
    # Os níveis 1, 2 e 3 permanecem transientes.

    P_abs = tornar_absorventes(P, [4])

    Q, R = separar_blocos(
        P_abs,
        transientes=[1, 2, 3],
        absorventes=[4]
    )

    N = matriz_fundamental(Q)

    t, variancia, desvio = calcular_tempos_absorcao(N)

    # Confere que os estados transientes chegam ao nível 4.
    B = N @ R

    if not np.allclose(
        B,
        np.ones((3, 1)),
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "A absorção no nível 4 não é garantida."
        )

    tabela = pd.DataFrame({
        "nivel_inicial": [1, 2, 3, 4],
        "tempo_medio": [*t, 0.0],
        "variancia": [*variancia, 0.0],
        "desvio_padrao": [*desvio, 0.0],
    })

    # Para o nível 4, o tempo até o primeiro nível 4 é zero.

    return {
        "P_absorvente": P_abs,
        "Q": Q,
        "R": R,
        "N": N,
        "B": B,
        "t": t,
        "variancia": variancia,
        "desvio_padrao": desvio,
        "tabela": tabela,
    }


def analisar_vermelho_antes_verde(P):
    # Estados 1 e 4 são absorventes.
    # Estados 2 e 3 são transientes.

    P_abs = tornar_absorventes(
        P,
        [1, 4]
    )

    Q, R = separar_blocos(
        P_abs,
        transientes=[2, 3],
        absorventes=[1, 4]
    )

    N = matriz_fundamental(Q)

    # Probabilidades de absorção
    B = N @ R

    if np.any(B < -TOLERANCIA):
        raise ValueError(
            "Foram encontradas probabilidades negativas em B."
        )

    # Verificação obrigatória B * 1 = 1
    somas = B @ np.ones(2)

    if not np.allclose(
        somas,
        np.ones(2),
        atol=TOLERANCIA,
        rtol=0
    ):
        raise ValueError(
            "A matriz B não satisfaz B * 1 = 1."
        )

    tabela = pd.DataFrame({
        "nivel_inicial": [2, 3],
        "prob_verde_antes_vermelho": B[:, 0],
        "prob_vermelho_antes_verde": B[:, 1],
        "soma_probabilidades": somas,
    })

    return {
        "P_absorvente": P_abs,
        "Q": Q,
        "R": R,
        "N": N,
        "B": B,
        "tabela": tabela,
    }


def identificar_episodios(segmentos):
    # Identifica entradas no nível 2 vindas do nível 1.
    # O episódio termina na primeira visita a 1 ou 4.

    episodios = []

    for numero_segmento, segmento in enumerate(
        segmentos,
        start=1
    ):

        for inicio in range(1, len(segmento)):

            # Um episódio começa somente na transição 1 -> 2.
            if not (
                segmento[inicio - 1] == 1
                and segmento[inicio] == 2
            ):
                continue

            destino = None
            duracao = None

            # Procura a primeira chegada ao verde ou vermelho.
            for fim in range(inicio + 1, len(segmento)):

                nivel = segmento[fim]

                if nivel in (1, 4):
                    destino = nivel
                    duracao = fim - inicio
                    break

            completo = destino is not None

            episodios.append({
                "segmento": numero_segmento,
                "indice_entrada": inicio,
                "estado_entrada": 2,
                "destino": destino,
                "duracao_semanas": duracao,
                "completo": completo,
                "censurado": not completo,
            })

    return pd.DataFrame(
        episodios,
        columns=[
            "segmento",
            "indice_entrada",
            "estado_entrada",
            "destino",
            "duracao_semanas",
            "completo",
            "censurado",
        ]
    )


def intervalo_wilson(sucessos, total, confianca=0.95):
    # Calcula o intervalo binomial de Wilson.
    # É adequado inclusive para amostras pequenas.

    if total < 0 or sucessos < 0 or sucessos > total:
        raise ValueError(
            "Quantidade de episódios inválida."
        )

    if total == 0:
        return np.nan, np.nan

    proporcao = sucessos / total

    z = norm.ppf(
        1 - (1 - confianca) / 2
    )

    denominador = 1 + z**2 / total

    centro = (
        proporcao + z**2 / (2 * total)
    ) / denominador

    margem = (
        z / denominador
        * np.sqrt(
            proporcao * (1 - proporcao) / total
            + z**2 / (4 * total**2)
        )
    )

    inferior = max(0, centro - margem)
    superior = min(1, centro + margem)

    return float(inferior), float(superior)


def calcular_episodios_empiricos(episodios, B):
    # Compara a proporção empírica com B[2,4].
    # No Python, o valor corresponde a B[0,1].

    completos = episodios[
        episodios["completo"] == True
    ]

    total_completos = len(completos)

    total_censurados = int(
        episodios["censurado"].sum()
    )

    chegaram_verde = int(
        (completos["destino"] == 1).sum()
    )

    chegaram_vermelho = int(
        (completos["destino"] == 4).sum()
    )

    if total_completos > 0:
        proporcao = chegaram_vermelho / total_completos
    else:
        proporcao = np.nan

    limite_inferior, limite_superior = intervalo_wilson(
        chegaram_vermelho,
        total_completos
    )

    prob_teorica = float(B[0, 1])

    diferenca = (
        proporcao - prob_teorica
        if total_completos > 0
        else np.nan
    )

    return {
        "episodios_identificados": len(episodios),
        "episodios_completos": total_completos,
        "episodios_censurados": total_censurados,
        "terminaram_verde": chegaram_verde,
        "terminaram_vermelho": chegaram_vermelho,
        "proporcao_empirica_vermelho": proporcao,
        "ic95_inferior": limite_inferior,
        "ic95_superior": limite_superior,
        "probabilidade_teorica_vermelho": prob_teorica,
        "diferenca_empirica_teorica": diferenca,
        "teorica_dentro_ic95": (
            bool(limite_inferior <= prob_teorica <= limite_superior)
            if total_completos > 0
            else None
        ),
    }


def serie_neumann(Q, N, max_termos=MAX_TERMOS_NEUMANN):
    # Calcula S_K = I + Q + Q^2 + ... + Q^K.
    # Registra discrepâncias para valores crescentes de K.

    n = Q.shape[0]

    I = np.eye(n)

    soma = I.copy()
    termo = I.copy()

    registros = []

    # Pontos de conferência: 0, 1, 2, 4, 8, 16, ...
    pontos = {0}

    k = 1

    while k <= max_termos:
        pontos.add(k)
        k *= 2

    convergiu = False
    ultimo_k = 0

    for k in range(max_termos + 1):

        if k > 0:
            termo = termo @ Q
            soma = soma + termo

        ultimo_k = k

        if k in pontos:

            diferenca = float(
                np.linalg.norm(
                    N - soma,
                    ord=1
                )
            )

            erro_relativo = (
                diferenca
                / max(np.linalg.norm(N, ord=1), 1.0)
            )

            registros.append({
                "K": k,
                "erro_absoluto_norma1": diferenca,
                "erro_relativo_norma1": erro_relativo,
            })

            if erro_relativo < TOLERANCIA:
                convergiu = True
                break

    tabela = pd.DataFrame(registros)

    if not convergiu:
        raise RuntimeError(
            "A série de Neumann não atingiu a tolerância "
            f"até K = {ultimo_k}."
        )

    return tabela, soma


def verificar_serie_neumann(Q, N):
    # Compara a inversão direta com a soma de Neumann.

    tabela, soma = serie_neumann(Q, N)

    erro_final = float(
        np.linalg.norm(
            N - soma,
            ord=1
        )
    )

    return {
        "tabela": tabela,
        "soma_final": soma,
        "K_final": int(tabela["K"].iloc[-1]),
        "erro_absoluto_final": erro_final,
        "erro_relativo_final": float(
            tabela["erro_relativo_norma1"].iloc[-1]
        ),
    }


def salvar_matriz(nome, descricao, matriz, linhas, colunas):
    # Salva as matrizes em arquivos CSV identificados.

    tabela = pd.DataFrame(
        matriz,
        index=linhas,
        columns=colunas
    )

    tabela.to_csv(
        PASTA_TABELAS / f"e6_{nome}_{descricao}.csv",
        float_format="%.15g"
    )


def salvar_blocos(nome, prefixo, analise, transientes, absorventes):
    # Salva Q, R, N, B e a matriz absorvente.

    rotulos_t = [
        f"nivel_{i}"
        for i in transientes
    ]

    rotulos_a = [
        f"nivel_{i}"
        for i in absorventes
    ]

    salvar_matriz(
        nome,
        f"{prefixo}_P_absorvente",
        analise["P_absorvente"],
        [f"nivel_{i}" for i in range(1, 5)],
        [f"nivel_{i}" for i in range(1, 5)]
    )

    salvar_matriz(
        nome,
        f"{prefixo}_Q",
        analise["Q"],
        rotulos_t,
        rotulos_t
    )

    salvar_matriz(
        nome,
        f"{prefixo}_R",
        analise["R"],
        rotulos_t,
        rotulos_a
    )

    salvar_matriz(
        nome,
        f"{prefixo}_N",
        analise["N"],
        rotulos_t,
        rotulos_t
    )

    salvar_matriz(
        nome,
        f"{prefixo}_B",
        analise["B"],
        rotulos_t,
        rotulos_a
    )


def grafico_neumann(nome, resultados, descricao):
    # Mostra a redução da discrepância da série de Neumann.

    fig, ax = plt.subplots(figsize=(9, 5))

    for rotulo, tabela in resultados:

        valores = tabela["erro_relativo_norma1"].to_numpy()

        valores = np.where(
            valores > 0,
            valores,
            np.nan
        )

        ax.semilogy(
            tabela["K"],
            valores,
            linestyle="--" if rotulo == "4 absorvente" else "-",
            marker="o" if rotulo == "4 absorvente" else "s",
            color="black",
            linewidth=1.3,
            markersize=4,
            label=rotulo
        )

    ax.axhline(
        TOLERANCIA,
        color="gray",
        linestyle=":",
        label="Tolerância"
    )

    ax.set_xlabel("Número de termos K")
    ax.set_ylabel("Erro relativo na norma matricial 1")
    ax.set_title(
        f"Convergência da série de Neumann - {NOMES[nome]}"
    )

    ax.grid(
        True,
        which="both",
        linestyle=":",
        alpha=0.4
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        PASTA_FIGURAS / f"e6_{nome}_neumann.png",
        dpi=300
    )

    plt.close(fig)


def grafico_episodios(nome, resultado):
    # Compara a probabilidade teórica e a proporção empírica.

    teorica = resultado["probabilidade_teorica_vermelho"]
    empirica = resultado["proporcao_empirica_vermelho"]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        [0],
        [teorica],
        marker="s",
        color="black",
        markersize=9,
        linestyle="None",
        label="Teórica (B)"
    )

    if np.isfinite(empirica):

        inferior = resultado["ic95_inferior"]
        superior = resultado["ic95_superior"]

        ax.errorbar(
            [1],
            [empirica],
            yerr=[
                [empirica - inferior],
                [superior - empirica]
            ],
            fmt="o",
            color="black",
            capsize=6,
            markersize=7,
            label="Empírica (IC 95%)"
        )

    ax.set_xticks(
        [0, 1],
        ["Teórica", "Empírica"]
    )

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Probabilidade de chegar ao nível 4"
    )

    ax.set_title(
        f"Vermelho antes do verde - {NOMES[nome]}"
    )

    ax.grid(
        axis="y",
        linestyle=":",
        alpha=0.4
    )

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        PASTA_FIGURAS / f"e6_{nome}_episodios.png",
        dpi=300
    )

    plt.close(fig)


def conferir_referencia():
    # Reproduz os resultados da Tabela 1 do professor.

    resultado_t = analisar_tempo_ate_vermelho(
        P_REFERENCIA
    )

    resultado_B = analisar_vermelho_antes_verde(
        P_REFERENCIA
    )

    t = resultado_t["t"]
    variancias = resultado_t["variancia"]
    B = resultado_B["B"]

    # Confere os valores arredondados da Tabela 1.
    np.testing.assert_allclose(
        t,
        T_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        variancias,
        VAR_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    np.testing.assert_allclose(
        B,
        B_REFERENCIA,
        atol=TOLERANCIA_REFERENCIA,
        rtol=0
    )

    registros = []

    for i, nivel in enumerate([1, 2, 3]):

        registros.append({
            "grandeza": f"t_nivel_{nivel}",
            "calculado": t[i],
            "referencia": T_REFERENCIA[i],
            "erro_absoluto": abs(t[i] - T_REFERENCIA[i]),
        })

        registros.append({
            "grandeza": f"variancia_nivel_{nivel}",
            "calculado": variancias[i],
            "referencia": VAR_REFERENCIA[i],
            "erro_absoluto": abs(
                variancias[i] - VAR_REFERENCIA[i]
            ),
        })

    for i, origem in enumerate([2, 3]):

        for j, destino in enumerate([1, 4]):

            registros.append({
                "grandeza": f"B_{origem}_{destino}",
                "calculado": B[i, j],
                "referencia": B_REFERENCIA[i, j],
                "erro_absoluto": abs(
                    B[i, j] - B_REFERENCIA[i, j]
                ),
            })

    tabela = pd.DataFrame(registros)

    tabela.to_csv(
        PASTA_TABELAS / "e6_conferencia_tabela1.csv",
        index=False,
        float_format="%.15g"
    )

    print()
    print("=" * 65)
    print("CONFERÊNCIA DA TABELA 1")
    print("=" * 65)

    print("Tempos médios:", np.round(t, 6))
    print("Variâncias:", np.round(variancias, 6))
    print("Matriz B:")
    print(np.round(B, 6))
    print("Conferência: OK")


def analisar_localidade(nome, codigos):
    # Executa a Etapa 6 para uma localidade.

    P = carregar_probabilidades(nome)

    # Primeiro problema: tempo até o nível 4.
    resultado_t = analisar_tempo_ate_vermelho(P)

    # Segundo problema: nível 1 ou 4 absorvente.
    resultado_B = analisar_vermelho_antes_verde(P)

    # Lê os segmentos reais sem conectar lacunas.
    segmentos = carregar_segmentos(codigos)

    # Identifica os episódios observados.
    episodios = identificar_episodios(segmentos)

    resultado_empirico = calcular_episodios_empiricos(
        episodios,
        resultado_B["B"]
    )

    # Compara as matrizes fundamentais com séries de Neumann.
    neumann_t = verificar_serie_neumann(
        resultado_t["Q"],
        resultado_t["N"]
    )

    neumann_B = verificar_serie_neumann(
        resultado_B["Q"],
        resultado_B["N"]
    )

    # Salva os blocos das duas cadeias absorventes.
    salvar_blocos(
        nome,
        "vermelho",
        resultado_t,
        transientes=[1, 2, 3],
        absorventes=[4]
    )

    salvar_blocos(
        nome,
        "verde_vermelho",
        resultado_B,
        transientes=[2, 3],
        absorventes=[1, 4]
    )

    # Salva tempos médios, variâncias e desvios-padrão.
    resultado_t["tabela"].to_csv(
        PASTA_TABELAS / f"e6_{nome}_tempos.csv",
        index=False,
        float_format="%.15g"
    )

    # Salva as probabilidades de absorção.
    resultado_B["tabela"].to_csv(
        PASTA_TABELAS / f"e6_{nome}_probabilidades.csv",
        index=False,
        float_format="%.15g"
    )

    # Salva episódios individuais.
    episodios.to_csv(
        PASTA_TABELAS / f"e6_{nome}_episodios.csv",
        index=False
    )

    # Salva o resumo empírico.
    pd.DataFrame([
        {
            "localidade": nome,
            **resultado_empirico
        }
    ]).to_csv(
        PASTA_TABELAS / f"e6_{nome}_empirico.csv",
        index=False,
        float_format="%.15g"
    )

    # Salva as discrepâncias da série de Neumann.
    neumann_t["tabela"].to_csv(
        PASTA_TABELAS / f"e6_{nome}_neumann_vermelho.csv",
        index=False,
        float_format="%.15g"
    )

    neumann_B["tabela"].to_csv(
        PASTA_TABELAS / f"e6_{nome}_neumann_verde_vermelho.csv",
        index=False,
        float_format="%.15g"
    )

    # Salva as somas finais para permitir conferência.
    salvar_matriz(
        nome,
        "neumann_vermelho_soma_final",
        neumann_t["soma_final"],
        ["nivel_1", "nivel_2", "nivel_3"],
        ["nivel_1", "nivel_2", "nivel_3"]
    )

    salvar_matriz(
        nome,
        "neumann_verde_vermelho_soma_final",
        neumann_B["soma_final"],
        ["nivel_2", "nivel_3"],
        ["nivel_2", "nivel_3"]
    )

    # Gera os gráficos.
    grafico_neumann(
        nome,
        [
            ("4 absorvente", neumann_t["tabela"]),
            ("1 e 4 absorventes", neumann_B["tabela"])
        ],
        nome
    )

    grafico_episodios(
        nome,
        resultado_empirico
    )

    # Confere B * 1 = 1.
    B = resultado_B["B"]

    erro_B = float(
        np.max(
            np.abs(B @ np.ones(2) - np.ones(2))
        )
    )

    if erro_B > TOLERANCIA:
        raise ValueError(
            f"A matriz B de {nome} não soma 1."
        )

    resumo = {
        "localidade": nome,
        "t_nivel_1": resultado_t["t"][0],
        "t_nivel_2": resultado_t["t"][1],
        "t_nivel_3": resultado_t["t"][2],
        "variancia_nivel_1": resultado_t["variancia"][0],
        "variancia_nivel_2": resultado_t["variancia"][1],
        "variancia_nivel_3": resultado_t["variancia"][2],
        "desvio_nivel_1": resultado_t["desvio_padrao"][0],
        "desvio_nivel_2": resultado_t["desvio_padrao"][1],
        "desvio_nivel_3": resultado_t["desvio_padrao"][2],
        "B_2_para_4": B[0, 1],
        "B_3_para_4": B[1, 1],
        "erro_B_soma1": erro_B,
        "K_neumann_vermelho": neumann_t["K_final"],
        "erro_neumann_vermelho": neumann_t[
            "erro_relativo_final"
        ],
        "K_neumann_verde_vermelho": neumann_B["K_final"],
        "erro_neumann_verde_vermelho": neumann_B[
            "erro_relativo_final"
        ],
        **resultado_empirico,
    }

    print()
    print("=" * 65)
    print(f"ETAPA 6 - {NOMES[nome].upper()}")
    print("=" * 65)

    print()
    print("Tempo médio até o primeiro vermelho:")
    print(resultado_t["tabela"].to_string(index=False))

    print()
    print("Probabilidades de absorção:")
    print(resultado_B["tabela"].to_string(index=False))

    print()
    print("Episódios observados:")
    print(
        f"Completos: "
        f"{resultado_empirico['episodios_completos']}"
    )
    print(
        f"Censurados: "
        f"{resultado_empirico['episodios_censurados']}"
    )
    print(
        f"Terminaram em vermelho: "
        f"{resultado_empirico['terminaram_vermelho']}"
    )

    print()
    print(
        "Probabilidade teórica 2 -> 4 antes de 1: "
        f"{B[0, 1]:.6f}"
    )

    proporcao = resultado_empirico[
        "proporcao_empirica_vermelho"
    ]

    inferior = resultado_empirico["ic95_inferior"]
    superior = resultado_empirico["ic95_superior"]

    if np.isfinite(proporcao):
        print(f"Proporção empírica: {proporcao:.6f}")
        print(
            f"IC binomial de 95%: "
            f"[{inferior:.6f}, {superior:.6f}]"
        )
    else:
        print(
            "Sem episódios completos para estimar "
            "a proporção empírica."
        )

    print()
    print("Série de Neumann:")
    print(
        f"  N até vermelho: K = {neumann_t['K_final']}, "
        f"erro relativo = {neumann_t['erro_relativo_final']:.3e}"
    )
    print(
        f"  N até verde/vermelho: K = {neumann_B['K_final']}, "
        f"erro relativo = {neumann_B['erro_relativo_final']:.3e}"
    )

    print()
    print(f"Verificação B * 1 = 1: erro {erro_B:.3e}")

    return resumo


def executar():
    # Executa a análise completa.

    PASTA_TABELAS.mkdir(
        parents=True,
        exist_ok=True
    )

    PASTA_FIGURAS.mkdir(
        parents=True,
        exist_ok=True
    )

    # Primeiro confere a matriz de referência.
    conferir_referencia()

    resumos = []

    for nome, codigos in LOCALIDADES.items():

        resumo = analisar_localidade(
            nome,
            codigos
        )

        resumos.append(resumo)

    # Salva a comparação final das três localidades.
    pd.DataFrame(resumos).to_csv(
        PASTA_TABELAS / "e6_resumo.csv",
        index=False,
        float_format="%.15g"
    )

    print()
    print("=" * 65)
    print("ETAPA 6 CONCLUÍDA")
    print("=" * 65)

    print()
    print("Resultados salvos em:")
    print("results/tabelas/")
    print("results/figuras/")


if __name__ == "__main__":
    executar()


# [/IA]