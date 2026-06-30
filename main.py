
import ProGen2.sample as gen_model
import ESM2.sample as evaluator_model
import AMPBERT.sample as evaluator_model_v2

from datetime import datetime
import logging
import sys
import os

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
inicio_execucao = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

import argparse

parser = argparse.ArgumentParser(description="Parâmetros para o modelo de geração de proteínas")

parser.add_argument("--seed", type=int, default=43242, help="seed")
parser.add_argument("--top_k", type=int, default=None, help="Filtragem top-k")
parser.add_argument("--k", type=int, default=15, help="Valor de k")
parser.add_argument("--t", type=float, default=1.0, help="Temperatura")
parser.add_argument("--max_length", type=int, default=100, help="Tamanho máximo da sequência")
parser.add_argument("--batch_size", type=int, default=1, help="Tamanho do batch")
parser.add_argument("--debug", type=bool, default=False, help="Informações de debug")

args = parser.parse_args()

logger.info("Generating Samples with ProGen2...")
generated_proteins = gen_model.sample(
    seed=args.seed,
    top_k=args.top_k,
    k=args.k,
    t=args.t,
    max_length=args.max_length,
    batch_size=args.batch_size
)

logger.info("Evaluating Samples with ESM2...")
best_proteins = evaluator_model.sample(generated_proteins)
len(best_proteins)

logger.info("Evaluating Samples with AMPBERT...")
choosen_proteins = evaluator_model_v2.sample(best_proteins)
len(choosen_proteins)

pasta_destino = "results"
os.makedirs(pasta_destino, exist_ok=True)
nome_arquivo = f"proteinas_{inicio_execucao}.txt"

caminho_completo = os.path.join(pasta_destino, nome_arquivo)

with open(caminho_completo, "w", encoding="utf-8") as arquivo:
    for i in choosen_proteins:
        arquivo.write(f"{i}\n")

print(f"\nProteínas salvas com sucesso em: {caminho_completo}")

sys.exit(1)