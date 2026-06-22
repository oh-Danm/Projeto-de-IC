# 🧬 Geração e Triagem Virtual de Peptídeos Antimicrobianos (ProGen2 + ESM-2 + AMP-BERT)

> Projeto desenvolvido para a disciplina de Inteligência Computacional.

## 📌 Sobre o Projeto
O objetivo deste projeto é desenvolver um pipeline de Inteligência Artificial para a descoberta e design de **Peptídeos Antimicrobianos (AMPs)** — pequenas cadeias de aminoácidos capazes de eliminar bactérias, representando uma alternativa promissora aos antibióticos tradicionais.

O projeto utiliza uma abordagem de triagem virtual em três etapas: geração massiva com um modelo especializado em proteínas, filtragem estatística através de um modelo de linguagem biológica e validação binária por meio de um preditor específico para AMPs.

## 🧠 Arquitetura do Pipeline

O fluxo de dados do projeto é estritamente linear e composto por três módulos independentes:
[ ProGen2 + AMPLify ] ──(Sequências Brutas)──> [ ESM-2 ] ──(Top 100 % AMP)──> [ AMP-BERT ] ──> [ Resultado Final (Sim/Não) ]

1. **Geração (ProGen2 + AMPLify):** O modelo autoregressivo **ProGen2** (baseado em *Transformers*) passa por um processo de ajuste fino (*fine-tuning*) utilizando a base de dados **AMPLify**. Ele é responsável por gerar centenas de novas sequências potenciais de aminoácidos do zero.
2. **Triagem e Filtragem (ESM-2):** As sequências geradas são submetidas ao **ESM-2** (Meta AI). O modelo calcula a probabilidade ou score biológico de cada sequência. A partir desse resultado, o pipeline seleciona as **100 sequências com maior porcentagem/afinidade** de serem antimicrobianas.
3. **Predição e Validação Final (AMP-BERT):** O Top 100 filtrado é enviado para o **AMP-BERT** (um classificador binário já treinado e especializado). Este modelo atua como o veredito final, separando quais das principais sequências geradas recebem a classificação positiva ("Sim") ou negativa ("Não") para atividade antimicrobiana.

## 🛠️ Tecnologias e Ambiente
* **Linguagem Principal:** Python 3.x
* **Modelos e Frameworks:** PyTorch / Transformers (Hugging Face) / BioTransformers
* **Datasets e Pesos:** Base AMPLify para ajuste do ProGen2 e preditores pré-treinados (ESM-2, AMP-BERT)
* **Ambiente de Execução:** Kaggle (utilizado para armazenamento do dataset e processamento pesado em GPU)
* **Ambiente de Desenvolvimento:** Docker (para isolamento e execução de scripts locais de análise)

## 🚀 Como Executar o Projeto

Dado o custo computacional do ProGen2 e do ESM-2, os experimentos principais são executados diretamente no ambiente do **Kaggle**.

### 1. Execução no Kaggle
Os notebooks estruturados para cada etapa do pipeline estão organizados da seguinte forma:
* [`[Link para o Notebook 01 - Fine-Tuning do ProGen2]`](#)
* [`[Link para o Notebook 02 - Geração e Filtragem com ESM-2]`](#)
* [`[Link para o Notebook 03 - Predição Final com AMP-BERT]`](#)

### 2. Análise Local dos Resultados
Para replicar os scripts de análise gráfica ou processar arquivos gerados pelos notebooks:

```bash
# Clone o repositório
git clone [https://github.com/](https://github.com/)[SEU-USUARIO]/[NOME-DO-REPO].git
cd [NOME-DO-REPO]

# Instale as dependências locais
pip install -r requirements.txt

# Script de exemplo para ler o relatório final do AMP-BERT
python src/analyze_results.py --input data/amp_bert_output.csv


👥 Integrantes da Equipe

    Thiago Vinícius da Silva Rezende - [Link para o GitHub/LinkedIn]

    [Nome do Integrante 2] - [Link para o GitHub/LinkedIn]

    [Nome do Integrante 3] - [Link para o GitHub/LinkedIn]
