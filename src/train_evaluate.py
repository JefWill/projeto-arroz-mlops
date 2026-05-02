"""
Fase 4: Treinamento, MLOps e Métricas Finais
Script: src/train_evaluate.py

Responsabilidades:
    - Inicializar W&B com config completo
    - Executar loop de treino/validação com Early Stopping
    - Salvar o melhor modelo e versioná-lo no W&B
    - Avaliar no conjunto de teste com métricas completas
    - Gerar e logar matriz de confusão no W&B
"""

import os
import random
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from model import MLP, prepare_dataloaders

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """
    Fixa sementes do Python, NumPy, PyTorch (CPU e GPU) para
    garantir reprodutibilidade total dos experimentos.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[set_seed] Semente fixada em {seed}.")


def load_config(config_path: str = None) -> dict:
    """Carrega o dicionário de configuração do arquivo YAML."""
    if config_path is None:
        config_path = os.path.join(ROOT_DIR, "config", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Loop de Treinamento
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
) -> float:
    """
    Executa uma época completa de treinamento com Backpropagation.

    Ordem obrigatória por batch:
      1. zero_grad()  → limpar gradientes residuais
      2. forward()    → calcular predições
      3. loss()       → calcular erro
      4. backward()   → computar gradientes
      5. step()       → atualizar pesos

    Args:
        model: Rede MLP em modo treino.
        loader: DataLoader de treino.
        criterion: Função de perda (BCEWithLogitsLoss).
        optimizer: Otimizador Adam.

    Returns:
        Perda média da época.
    """
    model.train()  # ativa Dropout
    total_loss = 0.0

    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
) -> float:
    """
    Calcula a perda de validação/teste sem computar gradientes.

    Args:
        model: Rede MLP em modo avaliação.
        loader: DataLoader de validação ou teste.
        criterion: Função de perda.

    Returns:
        Perda média.
    """
    model.eval()  # desativa Dropout
    total_loss = 0.0

    with torch.no_grad():  # economiza memória — gradientes desnecessários
        for X_batch, y_batch in loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item()

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# Avaliação Final
# ---------------------------------------------------------------------------

def get_predictions(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera predições binárias aplicando Sigmoid + threshold sobre os logits.

    Atenção: Sigmoid é aplicada AQUI, não na arquitetura.
    BCEWithLogitsLoss lida com os logits internamente durante o treino.
    Para inferência, precisamos converter logits → probabilidades → classes.

    Args:
        model: Rede MLP treinada.
        loader: DataLoader (geralmente test_loader).
        threshold: Limiar de decisão (padrão 0.5).

    Returns:
        Tupla (y_true, y_pred) como arrays NumPy.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch)
            probs  = torch.sigmoid(logits)          # logit → probabilidade
            preds  = (probs >= threshold).float()   # probabilidade → classe
            all_preds.append(preds.numpy())
            all_labels.append(y_batch.numpy())

    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_labels).flatten()
    return y_true, y_pred


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "confusion_matrix.png",
) -> str:
    """
    Gera e salva a imagem da matriz de confusão usando seaborn.

    Args:
        y_true: Rótulos reais.
        y_pred: Predições do modelo.
        save_path: Caminho para salvar a imagem.

    Returns:
        Caminho da imagem salva.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Classe 0", "Classe 1"],
        yticklabels=["Classe 0", "Classe 1"],
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusão — Conjunto de Teste")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[plot_confusion_matrix] Salva em '{save_path}'.")
    return save_path


# ---------------------------------------------------------------------------
# Ponto de Entrada
# ---------------------------------------------------------------------------

def main() -> None:
    """Executa a Fase 4: Treinamento, Early Stopping e Avaliação final."""
    set_seed(42)
    config = load_config()
    train_cfg = config["training"]
    model_path = os.path.join(ROOT_DIR, train_cfg["model_path"])

    # --- Inicializar W&B ---
    run = wandb.init(
        project=config["project"]["name"],
        job_type="train",
        name="mlp_training",
        config=config,  # registra TODOS os hiperparâmetros automaticamente
    )

    # --- Carregar artefatos de dados do W&B ---
    print("[main] Baixando artefatos 'train_data' e 'test_data'...")
    train_art = run.use_artifact("train_data:latest", type="dataset")
    test_art  = run.use_artifact("test_data:latest",  type="dataset")

    train_dir = train_art.download()
    test_dir  = test_art.download()

    train_csv = next(f for f in os.listdir(train_dir) if f.endswith(".csv"))
    test_csv  = next(f for f in os.listdir(test_dir)  if f.endswith(".csv"))

    train_df = pd.read_csv(os.path.join(train_dir, train_csv))
    test_df  = pd.read_csv(os.path.join(test_dir,  test_csv))

    target_col = config["data"]["target_col"]

    # --- Preparar DataLoaders ---
    train_loader, test_loader, _ = prepare_dataloaders(
        train_df, test_df, target_col, train_cfg["batch_size"]
    )

    # --- Instanciar Modelo ---
    input_dim = train_df.shape[1] - 1  # desconta a coluna target
    model = MLP(
        input_dim=input_dim,
        hidden_sizes=train_cfg["hidden_sizes"],
        dropout=train_cfg["dropout"],
    )
    print(f"\n[main] Arquitetura MLP:\n{model}\n")

    # --- Configurar otimizador e loss ---
    optimizer = optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    criterion = nn.BCEWithLogitsLoss()

    # --- Rastrear pesos e gradientes no W&B ---
    wandb.watch(model, log="all")

    # --- Loop de Treinamento com Early Stopping ---
    best_val_loss = float("inf")
    patience_counter = 0
    patience = train_cfg["patience"]

    print(f"[main] Iniciando treinamento | Épocas: {train_cfg['epochs']} | "
          f"Paciência: {patience}")

    for epoch in range(1, train_cfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss   = evaluate_loss(model, test_loader, criterion)

        # Log de métricas por época no W&B
        wandb.log({
            "epoch":      epoch,
            "train_loss": train_loss,
            "val_loss":   val_loss,
        })

        print(f"  Época {epoch:>3}/{train_cfg['epochs']} | "
              f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}")

        # Lógica de Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
            print(f"   ✅ Melhor modelo salvo (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[main] ⛔ Early Stopping acionado na época {epoch}. "
                      f"Melhor val_loss: {best_val_loss:.4f}")
                break

    # --- Versionar modelo no W&B ---
    model_artifact = wandb.Artifact(
        name="trained_model",
        type="model",
        description="Melhor MLP salva pelo Early Stopping.",
    )
    model_artifact.add_file(model_path)
    run.log_artifact(model_artifact)
    print("[main] Artefato 'trained_model' logado no W&B.")

    # --- Avaliação Final no Conjunto de Teste ---
    print("\n[main] Avaliando no conjunto de teste...")
    model.load_state_dict(torch.load(model_path))

    y_true, y_pred = get_predictions(model, test_loader)

    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted")

    print(f"\n{'='*40}")
    print(f"  Acurácia : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  F1-Score : {f1:.4f}")
    print(f"{'='*40}")
    print("\nRelatório completo:")
    print(classification_report(y_true, y_pred))

    # Logar métricas finais no W&B
    wandb.summary["test_accuracy"] = acc
    wandb.summary["test_f1_score"] = f1
    wandb.summary["best_val_loss"] = best_val_loss

    # Gerar e logar matriz de confusão
    cm_path = os.path.join(ROOT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, save_path=cm_path)
    wandb.log({"confusion_matrix": wandb.Image(cm_path)})

    print("\n✅ Fase 4 concluída com sucesso!")
    wandb.finish()


if __name__ == "__main__":
    main()
