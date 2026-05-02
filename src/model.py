"""
Fase 3: Pré-processamento PyTorch e Arquitetura MLP
Script: src/model.py

Responsabilidades:
    - Preparar DataLoaders com normalização correta (sem Data Leakage)
    - Definir a arquitetura MLP flexível via nn.Sequential
    - A camada de saída retorna LOGIT BRUTO (sem Sigmoid)
      → compatível com nn.BCEWithLogitsLoss
"""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Arquitetura da Rede Neural
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """
    Rede Neural Multilayer Perceptron (MLP) para classificação binária.

    Arquitetura por camada oculta: Linear → ReLU → Dropout
    Camada de saída: Linear(N, 1) sem ativação → logit bruto

    Justificativa das escolhas:
        - ReLU: Evita o problema de vanishing gradient presente em Sigmoid/Tanh,
          acelerando a convergência em redes profundas (Nair & Hinton, 2010).
        - Dropout: Técnica de regularização que desativa neurônios aleatoriamente
          durante o treino, forçando a rede a aprender representações redundantes
          e reduzindo overfitting (Srivastava et al., 2014).
        - Logit bruto na saída: BCEWithLogitsLoss combina internamente Sigmoid +
          BCE com maior estabilidade numérica (evita underflow/overflow).

    Args:
        input_dim: Número de features de entrada (dimensão de X).
        hidden_sizes: Lista com o número de neurônios por camada oculta.
                      Ex: [128, 64, 32] cria 3 camadas ocultas.
        dropout: Taxa de dropout (0.0 a 1.0). Padrão: 0.3.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list,
        dropout: float = 0.3,
    ) -> None:
        super(MLP, self).__init__()

        layers = []
        prev_size = input_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            prev_size = hidden_size

        # Camada de saída: 1 neurônio, SEM ativação (logit bruto)
        # BCEWithLogitsLoss aplicará Sigmoid internamente de forma estável
        layers.append(nn.Linear(prev_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Passe forward pela rede.

        Args:
            x: Tensor de entrada com shape (batch_size, input_dim).

        Returns:
            Logits brutos com shape (batch_size, 1).
        """
        return self.network(x)


# ---------------------------------------------------------------------------
# Preparação dos DataLoaders
# ---------------------------------------------------------------------------

def prepare_dataloaders(
    train_df,
    test_df,
    target_col: str,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader, StandardScaler]:
    """
    Prepara DataLoaders de treino e teste com normalização sem Data Leakage.

    ⚠️ REGRA DE OURO:
        StandardScaler.fit() → SOMENTE nos dados de treino.
        Dados de teste recebem apenas .transform().
        Motivo: ajustar o scaler no dataset completo ou no teste causaria
        Data Leakage — a rede "veria" estatísticas do conjunto de avaliação
        durante o treinamento, inflando artificialmente as métricas.

    Os tensores são convertidos para float32 porque:
        - PyTorch usa float32 como dtype padrão para operações de rede neural.
        - float64 aumenta o uso de memória sem ganho de precisão relevante.

    O target é remodelado como coluna (.reshape(-1, 1)) para compatibilidade
    com nn.BCEWithLogitsLoss, que espera shape (batch_size, 1).

    Args:
        train_df: DataFrame de treino contendo features + target.
        test_df: DataFrame de teste contendo features + target.
        target_col: Nome da coluna alvo.
        batch_size: Tamanho do mini-batch para os DataLoaders.

    Returns:
        Tupla (train_loader, test_loader, scaler_ajustado_no_treino).
    """
    # Separar features e target
    X_train = train_df.drop(columns=[target_col]).values
    y_train = train_df[target_col].values
    X_test  = test_df.drop(columns=[target_col]).values
    y_test  = test_df[target_col].values

    # ✅ Normalização correta (sem Data Leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform → treino
    X_test_scaled  = scaler.transform(X_test)         # apenas transform → teste

    # Converter para tensores float32
    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test_t  = torch.tensor(X_test_scaled,  dtype=torch.float32)
    y_test_t  = torch.tensor(y_test,  dtype=torch.float32).reshape(-1, 1)

    # Criar DataLoaders
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,   # embaralhar em treino para evitar viés de ordem
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t),
        batch_size=batch_size,
        shuffle=False,  # manter ordem no teste para rastreabilidade
    )

    print(f"[prepare_dataloaders] Train batches: {len(train_loader)} | "
          f"Test batches: {len(test_loader)}")
    print(f"[prepare_dataloaders] Scaler ajustado em {X_train.shape[0]} "
          f"amostras de treino apenas. ✅")

    return train_loader, test_loader, scaler
