from transformers import BertForSequenceClassification, BertConfig, Trainer, TrainingArguments, EvalPrediction
from datasets import Dataset
from data.LA_dataset import LATokensDataset
from data.MLAAD_dataset import MLAADTokensDataset
import logging
import torch

# Configuração para um vocabulário de 4096 tokens
config = BertConfig(
    vocab_size=4096,  # Número de tokens únicos no codec
    hidden_size=256,  # Dimensão dos embeddings
    num_hidden_layers=6,  # Número de camadas Transformer
    num_attention_heads=8,  # Cabeças de atenção
    max_position_embeddings=512, # Comprimento máximo da sequência
    num_labels=2,
)
# Inicialize o modelo com a nova configuração
model = BertForSequenceClassification(config)

# Verifique se a GPU está disponível e configure o dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prepare data
logger.info("Preparando os dados de treinamento e validação...")
split = 'train'
tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{split}"
txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
train_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

split = 'dev'
tokens_dir = f"/workspace/biometria/alexandre/datasets/LA/{split}"
txt_file = f"/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{split}.trl.txt"
val_set = LATokensDataset(txt_file=txt_file, tokens_dir=tokens_dir)

split = 'train'
tokens_dir_real = f"/workspace/biometria/alexandre/datasets/mlaad/real"
tokens_dir_fake = f"/workspace/biometria/alexandre/datasets/mlaad/fake"
mlaad_real_train_set = MLAADTokensDataset(tokens_dir=tokens_dir_real, spoof=False)
mlaad_false_train_set = MLAADTokensDataset(tokens_dir=tokens_dir_fake, spoof=True)

print(f"MLAAD True set: {len(mlaad_real_train_set)}")
print(f"MLAAD False set: {len(mlaad_false_train_set)}")
mlaad_train_set = torch.utils.data.ConcatDataset([mlaad_real_train_set, mlaad_false_train_set])

# Split MLAAD train set into training and validation
mlaad_train_size = int(0.8 * len(mlaad_train_set))
mlaad_val_size = len(mlaad_train_set) - mlaad_train_size
mlaad_train_set, mlaad_val_set = torch.utils.data.random_split(mlaad_train_set, [mlaad_train_size, mlaad_val_size])

# Combine LA and MLAAD datasets for training
train_set = torch.utils.data.ConcatDataset([ mlaad_train_set])
val_set = torch.utils.data.ConcatDataset([mlaad_val_set])

X_train = [train_set[i][0].numpy().flatten().astype('int64') for i in range(len(train_set))]
y_train = [train_set[i][1].numpy().astype('int64') for i in range(len(train_set))]

logger.info("Dados de treinamento preparados.")

# Crie um dataset a partir dos tokens e labels
traindataset = Dataset.from_dict({"input_ids": X_train, "labels": y_train})

X_val, y_val = [], []
X_val = [val_set[i][0].numpy().flatten().astype('int64') for i in range(len(val_set))]
y_val = [val_set[i][1].numpy().astype('int64') for i in range(len(val_set))]

logger.info("Dados de validação preparados.")

valdataset = Dataset.from_dict({"input_ids": X_val, "labels": y_val})

# Função de métrica de avaliação
def compute_metrics(p: EvalPrediction):
    preds = p.predictions.argmax(-1)
    return {"accuracy": (preds == p.label_ids).astype(float).mean().item()}

# Defina os argumentos de treinamento
training_args = TrainingArguments(
    output_dir='./results',          # Diretório de saída
    num_train_epochs=5,             # Número de épocas de treinamento
    per_device_train_batch_size=64,  # Tamanho do lote de treinamento por dispositivo
    per_device_eval_batch_size=64,   # Tamanho do lote de avaliação por dispositivo
    warmup_steps=500,                # Passos de aquecimento
    weight_decay=0.01,               # Decaimento de peso
    logging_dir='./logs_bert',       # Diretório de logs
    logging_steps=10,
    evaluation_strategy="steps",     # Estratégia de avaliação
    eval_steps=500,                   # Avaliar a cada 50 passos
    save_steps=1000,                   # Salvar a cada 50 passos
    save_total_limit=2,              # Manter apenas os 2 últimos checkpoints
)

# Inicialize o Trainer
logger.info("Inicializando o Trainer...")
trainer = Trainer(
    model=model,                     # O modelo a ser treinado
    args=training_args,              # Argumentos de treinamento
    train_dataset=traindataset,      # Dataset de treinamento
    eval_dataset=valdataset,         # Dataset de avaliação
    compute_metrics=compute_metrics  # Função de métrica de avaliação
)

# Treine o modelo
logger.info("Iniciando o treinamento...")
trainer.train()

# Avalie o modelo durante o treinamento
logger.info("Avaliando o modelo durante o treinamento...")
eval_results = trainer.evaluate()
logger.info(f"Resultados da avaliação durante o treinamento: {eval_results}")

# Avalie o modelo no conjunto de validação
logger.info("Avaliando o modelo no conjunto de validação...")
eval_results = trainer.evaluate(eval_dataset=valdataset)
logger.info(f"Resultados da avaliação no conjunto de validação: {eval_results}")

# Avalie o modelo no conjunto de treinamento
logger.info("Avaliando o modelo no conjunto de treinamento...")
train_eval_results = trainer.evaluate(eval_dataset=traindataset)
logger.info(f"Resultados da avaliação no conjunto de treinamento: {train_eval_results}")

logger.info("Treinamento concluído.")
