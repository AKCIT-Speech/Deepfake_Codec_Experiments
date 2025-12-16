from transformers import BertForSequenceClassification, BertConfig, Trainer, TrainingArguments, EvalPrediction
from datasets import Dataset
import torch
import logging
import numpy as np
from data.LA_dataset import LATokensDataset
from sklearn.metrics import accuracy_score, roc_curve

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_metrics(p: EvalPrediction):
    preds = p.predictions.argmax(-1)
    print(preds)
    accuracy = accuracy_score(p.label_ids, preds)
    
    # Calculate EER
    fpr, tpr, thresholds = roc_curve(p.label_ids, preds, pos_label=1)
    eer = fpr[np.nanargmin(np.absolute((1 - tpr) - fpr))]
    
    return {"accuracy": accuracy, "eer": eer}

# Função para carregar o modelo treinado
def load_model(model_path):
    config = BertConfig.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path, config=config)
    return model

# Função para preparar os dados de teste
def prepare_test_data(test_tokens_dir, test_txt_file):
    test_set = LATokensDataset(txt_file=test_txt_file, tokens_dir=test_tokens_dir)
    X_test, y_test = [], []
    for i in range(len(test_set)):
        tokens, labels = test_set[i]
        X_test.append(tokens.numpy().flatten().astype('int64'))  # Converta para int64
        y_test.append(labels.numpy().astype('int64'))            # Converta para int64
    test_dataset = Dataset.from_dict({"input_ids": X_test, "labels": y_test})
    return test_dataset

# Função principal para testar o modelo
def test_model(model_path, test_tokens_dir, test_txt_file):
    logger.info("Carregando o modelo treinado...")
    model = load_model(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    logger.info("Preparando os dados de teste...")
    test_dataset = prepare_test_data(test_tokens_dir, test_txt_file)

    logger.info("Inicializando o Trainer para avaliação...")
    training_args = TrainingArguments(
        output_dir='./results',          # Diretório de saída
        per_device_eval_batch_size=16,    # Tamanho do lote de avaliação por dispositivo
    )
    trainer = Trainer(
        model=model,                     # O modelo a ser avaliado
        args=training_args,              # Argumentos de treinamento
        eval_dataset=test_dataset,       # Dataset de avaliação
        compute_metrics=compute_metrics  # Função de métrica de avaliação
    )

    logger.info("Avaliando o modelo...")
    eval_results = trainer.evaluate()
    logger.info(f"Resultados da avaliação: {eval_results}")

# Caminhos para o modelo treinado e dados de teste
model_path = './results/checkpoint-15500'
test_tokens_dir = '/workspace/biometria/alexandre/datasets/LA/eval'
test_txt_file = '/workspace/biometria/alexandre/datasets/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt'

# Testar o modelo
test_model(model_path, test_tokens_dir, test_txt_file)