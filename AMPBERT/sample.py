from transformers import AutoTokenizer, BertForSequenceClassification
import torch
import re, os

def sample(proteins : list) -> list:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    _THIS_DIR = _THIS_DIR + "/model/"
    tokenizer = AutoTokenizer.from_pretrained('Rostlab/prot_bert_bfd', do_lower_case=False)
    model = BertForSequenceClassification.from_pretrained(_THIS_DIR)
    choosen_proteins = []

    for input_seq in proteins:
        input_seq_spaced = ' '.join([ input_seq[i:i+1] for i in range(0, len(input_seq), 1) ])
        input_seq_spaced = re.sub(r'[UZOB]', 'X', input_seq_spaced)
        input_seq_tok = tokenizer(input_seq_spaced, return_tensors = 'pt')

        output = model(**input_seq_tok)
        logits = output[0]

        # extract AMP class probability and make binary prediction
        y_prob = torch.sigmoid(logits)[:,1].detach().numpy()
        y_pred = y_prob > 0.5

        input_class = 'N/A'
        if y_pred == True:
            choosen_proteins.append(input_seq)
            input_class = 'AMP'
        
        # print('Input peptide sequence: ' + input_seq)
        # print('Class prediction: ' + input_class)

    return choosen_proteins