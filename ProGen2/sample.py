import os
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

import torch
from tqdm import tqdm
import re
from typing import Optional, Union

from tokenizers import Tokenizer, Encoding
from .modeling_progen import ProGenForCausalLM

@torch.no_grad()
def sample(
    seed: int = 42,
    top_k: Optional[int] = None,
    k : int = 15,
    t: float = 1.0,
    max_length: int = 70,
    batch_size: int = 10,
    prompt: Union[str, torch.Tensor] = "<|protein|>",
    debug : bool = False

) -> list[str]:
    if debug:
        logger.setLevel(logging.DEBUG)
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    device = "cuda"
    if not torch.cuda.is_available():
        logger.warning("CUDA not available. Falling back to CPU.")
        device = torch.device("cpu")
    
    logger.info("Loading tokenizer")
    TOKENIZER_PATH = os.path.join(_THIS_DIR, "tokenizer.json")
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    logger.info("Tokenizer loaded.")

    logger.info("Loading model")
    model = ProGenForCausalLM.from_pretrained(_THIS_DIR).to(device)
    logger.debug("Model loaded.")

    if str(device) == "cpu" and batch_size > 1:
        logger.warning(f"You are using CPU for inference with a relatively high batch size of {batch_size}, therefore inference might be slow. Consider using a GPU or smaller batch.")

    tokenizer.no_padding()
    logger.debug(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")
    logger.debug(f"Tokenizer vocab: {tokenizer.get_vocab()}")

    logger.debug(f"Sampling parameters: top_k={k}, temperature={t}")
    tokens = tokenizer.encode(prompt).tokens
    logger.info(f"Prompt tokens: {tokens}")

    model.eval()

    if isinstance(prompt, str):
        encoding: Encoding = tokenizer.encode(prompt)
        ids = torch.tensor(encoding.ids)                             # (T,)
        ids = ids[:len(torch.nonzero(ids))]

        x = torch.zeros((batch_size, ids.shape[0]))        # (B, T)
        x = x + ids
        x = x.to(device).to(torch.int32)
    # prompt is a tensor of token ids, with shape (B, T), in case of bidi smapling
    elif isinstance(prompt, torch.Tensor):
        x = prompt.to(device).to(torch.int32)                        # (B, T)
    else:
        raise ValueError("Prompt should be either string or torch.Tensor")

    past_key_values = None
    generated = x

    pbar = tqdm(total=max_length - generated.shape[-1])
    while generated.shape[-1] < max_length:
        # using cached attn outputs from previous iterations
        output = model(x, past_key_values=past_key_values)
        past_key_values = output.past_key_values
        logits = output.logits                                       # (B, T, V)
        # get logits only for the last token
        logits = logits[:, -1, :]                                    # (B, V)
        logits = logits / t
        if top_k is not None:
            v, _ = torch.topk(logits, top_k, dim=-1)                 # (B, k)
            logits = torch.where(logits >= v[:, -1:], logits, -1e9)  # (B, V)
        probs = torch.softmax(logits, dim=-1)                        # (B, V)
        x = torch.multinomial(probs, num_samples=1)                  # (B, 1)
        generated = torch.cat([generated, x], dim=-1)                # (B, T+1)
        pbar.update()
    pbar.close()

    decoded = [truncate(tokenizer.decode(row.detach().cpu().numpy().tolist())) for row in generated]
    return decoded

def truncate(seq: str) -> str:
    seq = re.sub(r"<\|.*?\|>", "", seq)

    return seq


#
#    parser.add_argument(
#        "--iters",
#        type=int,
#        default=1,
#        help="How many iterations of gerneration to run. Default: 1",
#    )

