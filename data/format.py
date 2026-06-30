import pandas as pd

# !lembrar de mudar o path!

def read_fa(file, label):
    seq = []
    with open(file, 'r') as f:
        seq_atual = ""
        for linha in f:
            linha = linha.strip()
            if linha.startswith(">"):
                if seq_atual:
                    seq.append(seq_atual)
                    seq_atual = ""
            else:
                seq_atual += linha
        
        if seq_atual:
            seq.append(seq_atual)
            
    return pd.DataFrame({'sequence': seq, 'label': label})

# (1 = Positivo, 0 = Negativo)
df_positivas_test = read_fa('AMPlify_AMP_test_common.fa', 1)
df_negativas_test = read_fa('AMPlify_non_AMP_test_imbalanced.fa', 0)

df_positivas_train = read_fa('AMPlify_AMP_train_common.fa', 1)
df_negativas_train = read_fa('AMPlify_non_AMP_train_imbalanced.fa', 0)

df_completo_test = pd.concat([df_positivas_test, df_negativas_test], ignore_index=True)
df_completo_train = pd.concat([df_positivas_train, df_negativas_train], ignore_index=True)

df_completo_test = df_completo_test.sample(frac=1).reset_index(drop=True)
df_completo_train = df_completo_train.sample(frac=1).reset_index(drop=True)
df_completo_train.count()
df_completo_test.count()

df_completo_test.to_csv('dataset_amp_test.csv', index=False)
df_completo_train.to_csv('dataset_amp_train.csv', index=False)