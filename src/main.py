# src/train_from_config.py
import torch
import yaml
from pathlib import Path
from lightning.pytorch import Trainer
from torch.utils.data import DataLoader
import importlib
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor

def load_config(config_path):
    """Carrega configuração do YAML com resolução de variáveis"""
    config = OmegaConf.load(config_path)
    OmegaConf.resolve(config)
    return OmegaConf.to_container(config, resolve=True)

def get_dataset_class(dataset_name):
    """Importa a classe do dataset dinamicamente"""
    if dataset_name == "LATokensDataset":
        from data.LA_dataset import LATokensDataset
        return LATokensDataset
    elif dataset_name == "WILDTokensDataset":
        from data.WILD_dataset import WILDTokensDataset
        return WILDTokensDataset
    elif dataset_name == "MLAADTokensDataset":
        from data.MLAAD_dataset import MLAADTokensDataset
        return MLAADTokensDataset
    else:
        raise ValueError(f"Dataset {dataset_name} não encontrado")

def get_model_class(model_name):
    """Importa a classe do modelo dinamicamente"""
    if model_name == "MLP":
        from models.MLP import MLPClassifier
        return MLPClassifier
    elif model_name == "CNN1DLSTM":
        from models.CNN1D_LSTM import CNN1DLSTM
        return CNN1DLSTM
    elif model_name == "CNN1D":
        from models.CNN1D import CNN1D
        return CNN1D
    elif model_name == "Transformer":
        from models.Transformer import TransformerClassifier
        return TransformerClassifier
    else:
        raise ValueError(f"Modelo {model_name} não encontrado")

def create_dataloaders(config):
    """Cria os dataloaders baseado na configuração"""
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']
    
    # Train
    train_dataset_class = get_dataset_class(config['data']['train']['dataset'])
    train_set = train_dataset_class(
        txt_file=config['data']['train']['txt_file'],
        tokens_dir=config['data']['train']['tokens_dir']
    )
    train_loader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    # Validation
    val_dataset_class = get_dataset_class(config['data']['val']['dataset'])
    val_set = val_dataset_class(
        txt_file=config['data']['val']['txt_file'],
        tokens_dir=config['data']['val']['tokens_dir']
    )
    val_loader = DataLoader(
        val_set, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    # Test (pode ter múltiplos)
    test_loaders = []
    for test_config in config['data']['test']:
        test_dataset_class = get_dataset_class(test_config['dataset'])
        test_set = test_dataset_class(
            txt_file=test_config['txt_file'],
            tokens_dir=test_config['tokens_dir']
        )
        test_loader = DataLoader(
            test_set, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers
        )
        test_loaders.append(test_loader)
    
    return train_loader, val_loader, test_loaders

def create_model(config):
    """Cria o modelo baseado na configuração"""
    model_class = get_model_class(config['model']['name'])
    model = model_class(**config['model']['params'])
    return model

def create_callbacks(config):
    """Cria callbacks baseado na configuração"""
    callbacks = [
        ModelCheckpoint(**config["model_checkpoint"]),
        LearningRateMonitor("step"),
    ]

    if 'callbacks' in config.get('trainer', {}):
        from utils.callbacks import ConfusionMatrixCallback
        for callback_config in config['trainer']['callbacks']:
            if 'confusion_matrix' in callback_config:
                callbacks.append(
                    ConfusionMatrixCallback(
                        class_names=callback_config['confusion_matrix']['class_names']
                    )
                )
    
    return callbacks

def create_wandb_logger(config):
    """Cria o logger do Weights & Biases"""
    if not config.get('wandb', {}).get('enabled', False):
        return None
    
    wandb_config = config['wandb']
    tags = ["DeepFake-Codecs-2026"]

    logger = WandbLogger(
        project="DeepFake-Codecs-2026",
        name=wandb_config['title'],
        tags=tags,
        entity=wandb_config.get('entity'),
        config=config,
    )
    
    return logger

def main(config_path):
    # Carregar configuração
    config = load_config(config_path)
    
    # Setar seed
    torch.manual_seed(config['experiment']['seed'])

    # Criar logger do wandb
    wandb_logger = create_wandb_logger(config)
    
    # Criar dataloaders
    train_loader, val_loader, test_loaders = create_dataloaders(config)
    
    # Criar modelo
    model = create_model(config)
    
    # Criar callbacks
    callbacks = create_callbacks(config)
    
    # Criar trainer
    trainer = Trainer(
        max_epochs=config['training']['epochs'],
        accelerator=config['trainer']['accelerator'],
        devices=config['trainer']['devices'],
        callbacks=callbacks,
        default_root_dir=config['experiment']['log_dir'],
        logger=wandb_logger
    )
    
    # Treinar
    trainer.fit(model, train_loader, val_loader)
    
    # Testar
    trainer.test(model, dataloaders=test_loaders)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, 
                       help='Caminho para o arquivo de configuração YAML')
    args = parser.parse_args()
    
    main(args.config)