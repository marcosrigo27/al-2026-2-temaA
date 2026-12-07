
# Trabalho de Álgebra Linear — Tema A

## Vigilância em Estados: Cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo

**Instituição:** IFES — Campus Serra  
**Curso:** Bacharelado em Sistemas de Informação  
**Disciplina:** Álgebra Linear  
**Professor:** Fidelis Zanetti de Castro  
**Período:** 2026/2

### Integrantes

- Gabriel Lacerda de Souza Gomes — 20222BSI0512
- Marcos Paulo Ferreira Rigo — 20222BSI0121

## 1. Objetivo

O projeto utiliza cadeias de Markov e conceitos de Álgebra Linear para analisar as mudanças semanais dos níveis de alerta de dengue nos 78 municípios do Espírito Santo, entre 2015 e 2025.

Serra foi o município principal definido no trabalho. Vila Velha foi escolhida como segundo município porque um dos integrantes reside na cidade, despertando o interesse em comparar os resultados dos dois municípios.

Os dados utilizados são provenientes do InfoDengue, com informações populacionais do Censo Demográfico 2022 do IBGE para a comparação municipal.

## 2. Tecnologias utilizadas

- Python 3.12.5
- NumPy
- Pandas
- SciPy
- Matplotlib
- Requests
- PyTest

As dependências do projeto estão listadas no arquivo `requirements.txt`.

## 3. Instalação

Para baixar o projeto:

```bash
git clone https://github.com/marcosrigo27/al-2026-2-temaA.git
cd al-2026-2-temaA
```

Criar o ambiente virtual:

```bash
python -m venv .venv
```

Ativar o ambiente no Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar as bibliotecas necessárias:

```bash
pip install -r requirements.txt
```

## 4. Execução do projeto

Para executar as oito etapas:

```bash
python run_all.py
```

O programa utiliza os dados armazenados em `data/raw/` e executa as etapas de 1 a 8.

Os resultados são gerados nas seguintes pastas:

- `results/`: arquivos de auditoria;
- `results/tabelas/`: tabelas e resultados numéricos;
- `results/figuras/`: gráficos gerados pelas etapas.

**Tempo de execução registrado:** 53,71 segundos.

A execução completa foi realizada com sucesso em 04/12/2026, utilizando Python 3.12.5.

## 5. Testes automatizados

Para executar os testes:

```bash
pytest
```

Também é possível utilizar:

```bash
python -m pytest -q
```

Resultado obtido em 04/12/2026:

```text
498 passed in 115.91s (0:01:55)
```

Os testes verificam propriedades das matrizes, cálculos matemáticos, resultados de referência e verificações das oito etapas.

## 6. Etapas desenvolvidas

| Etapa | Descrição |
|---|---|
| 1 | Auditoria dos dados semanais |
| 2 | Matrizes de transição e suavização de Laplace |
| 3 | Distribuições estacionárias |
| 4 | Autovalores, convergência e potência da matriz |
| 5 | Permanência e tempos de primeira passagem |
| 6 | Cadeias absorventes |
| 7 | Previsões e validação temporal |
| 8 | Sazonalidade, segunda ordem e comparação municipal |

Os códigos estão localizados na pasta `src/`, nos arquivos `etapa1.py` até `etapa8.py`.

## 7. Relação entre os elementos do relatório e os arquivos do projeto

As tabelas e figuras do relatório utilizam os resultados produzidos pelas oito etapas.

### 7.1. Figuras

| Figura do relatório | Arquivo de dados ou imagem | Código responsável |
|---|---|---|
| Figura 1 — Matrizes de transição de Serra e Vila Velha | `results/tabelas/e2_serra_probabilidades.csv` e `e2_vila_velha_probabilidades.csv` | `src/etapa2.py` |
| Figura 2 — Distribuições estacionárias | `results/tabelas/e3_distribuicoes.csv` | `src/etapa3.py` |
| Figura 3 — Meia-vida de convergência | `results/tabelas/e4_resumo.csv` | `src/etapa4.py` |
| Figura 4 — Tempo médio de primeira passagem | `results/tabelas/e5_resumo.csv` | `src/etapa5.py` |
| Figura 5 — Pontuação de Brier por horizonte | `results/tabelas/e7_comparacao_geral.csv` | `src/etapa7.py` |
| Figura 6 — Probabilidade estacionária do nível 4 e população | `results/figuras/e8_municipios_pi4_populacao.png` e `results/tabelas/e8_municipios_indicadores.csv` | `src/etapa8.py` |

**Observação:** as Figuras 1 a 5 do PDF foram montadas a partir dos resultados numéricos dos CSVs. Os scripts das etapas geram os CSVs utilizados, mas não necessariamente essas cinco composições gráficas exatas. Para garantir a reprodução completa do relatório, é necessário disponibilizar os scripts dessas composições ou substituí-las pelos gráficos originais do projeto.

### 7.2. Tabelas

| Tabela do relatório | Arquivo de origem | Código responsável |
|---|---|---|
| Tabela 1 — Auditoria das séries municipais | `results/e1_auditoria.csv` | `src/etapa1.py` |
| Tabela 2 — Tempos médios de primeira passagem | `results/tabelas/e5_resumo.csv` | `src/etapa5.py` |
| Tabela 3 — Probabilidades de absorção | `results/tabelas/e6_resumo.csv` | `src/etapa6.py` |
| Tabela 4 — Pontuações de Brier | `results/tabelas/e7_comparacao_geral.csv` | `src/etapa7.py` |
| Tabela 5 — Evidências da Etapa 8 | `results/tabelas/e8_resumo.csv` e `e8_serra_comparacao_bic.csv` | `src/etapa8.py` |

## 8. Organização do repositório

```text
al-2026-2-temaA/
├── data/
│   ├── raw/
│   ├── MANIFEST.txt
│   └── populacao_censo_2022.csv
├── src/
│   ├── download.py
│   ├── markov.py
│   └── etapa1.py ... etapa8.py
├── tests/
├── results/
│   ├── tabelas/
│   └── figuras/
├── README.md
├── IA_REGISTRO.md
├── requirements.txt
└── run_all.py
```

## 9. Dados e reprodutibilidade

Foram utilizados dados semanais dos níveis de alerta de dengue, referentes ao período de 2015 a 2025.

Os arquivos originais estão preservados em `data/raw/`. O arquivo `data/MANIFEST.txt` registra os hashes SHA-256, utilizados para verificar a integridade dos dados.

As matrizes foram construídas considerando apenas transições entre semanas consecutivas, sem conectar registros separados por lacunas ou pertencentes a municípios diferentes.

O arquivo `run_all.py` permite executar as oito etapas utilizando os dados já armazenados no repositório, sem necessidade de baixar novamente as informações.

## 10. Repositório e versão de entrega

**Repositório:**  
https://github.com/marcosrigo27/al-2026-2-temaA

**Tag prevista para a entrega:** `entrega-final`

A tag deve ser criada após a conferência final dos arquivos.
