from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

def sample(proteins : list) -> list:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _THIS_DIR = _THIS_DIR + "/model/"
    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
    model = AutoModelForSequenceClassification.from_pretrained(_THIS_DIR)
    model.eval()

    inputs = tokenizer(proteins, padding=True, truncation=True, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    results = []

    for i, seq in enumerate(proteins):
        prob_amp = probs[i][1].item()
        classe = torch.argmax(probs[i]).item()
        
        # print(f"Sequência: {seq}")
        # print(f"Classe: {classe} | Probabilidade (AMP): {prob_amp:.2%}\n")

        if prob_amp >= 0.95:
            results.append(seq)

    return results