"""
Fase 1: Ingestão e Limpeza de Dados (ETL)
Script: src/data_loading.py

Responsabilidades:
    - Fixar semente para reprodutibilidade
    - Baixar o dataset via kagglehub
    - Versionar dado bruto no W&B (artefato 'raw_data')
    - Remover duplicatas e tratar valores nulos
    - Versionar dado limpo no W&B (artefato 'clean_data')
"""

import os
import random
import sys

import kagglehub
import numpy as np
import pandas as pd
import wandb
import yaml
from sklearn.impute import SimpleImputer

# Garante que o script encontra o config independente de onde é chamado
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Funções Utilitárias
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fixa as sementes do Python, NumPy para garantir reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[set_seed] Semente fixada em {seed}.")


def load_config(config_path: str = None) -> dict:
    """
    Carrega o dicionário de configuração a partir do arquivo YAML.

    Args:
        config_path: Caminho para o config.yaml. Se None, usa o padrão do projeto.

    Returns:
        Dicionário de configuração.
    """
    if config_path is None:
        config_path = os.path.join(ROOT_DIR, "config", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"[load_config] Configurações carregadas de '{config_path}'.")
    return config


# ---------------------------------------------------------------------------
# Funções de Limpeza
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove linhas exatamente duplicadas do DataFrame.

    Args:
        df: DataFrame original.

    Returns:
        DataFrame sem duplicatas.
    """
    n_before = len(df)
    df_clean = df.drop_duplicates()
    n_removed = n_before - len(df_clean)
    print(f"[remove_duplicates] {n_removed} linha(s) duplicada(s) removida(s). "
          f"Restam {len(df_clean)} registros.")
    return df_clean.reset_index(drop=True)


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Trata valores ausentes em três etapas:
      1. Remove colunas com proporção de nulos > threshold.
      2. Imputa colunas numéricas com SimpleImputer (mean ou median).
      3. Preenche colunas categóricas faltantes com a string 'missing'.

    A estratégia 'median' é preferível à 'mean' quando há outliers, pois a
    mediana é uma medida de tendência central robusta (não sensível a valores
    extremos), ao contrário da média.

    Args:
        df: DataFrame a ser tratado.
        strategy: Estratégia de imputação ('mean' ou 'median').
        threshold: Proporção máxima de nulos aceita por coluna (0.0 a 1.0).

    Returns:
        DataFrame com valores ausentes tratados.
    """
    # 1. Remover colunas com excesso de nulos
    null_pct = df.isnull().mean()
    cols_to_drop = null_pct[null_pct > threshold].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"[handle_missing_values] Colunas removidas "
              f"(>{threshold*100:.0f}% nulos): {cols_to_drop}")
    else:
        print(f"[handle_missing_values] Nenhuma coluna excedeu "
              f"o threshold de {threshold*100:.0f}% de nulos.")

    # 2. Imputar colunas numéricas
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if num_cols and df[num_cols].isnull().any().any():
        imputer = SimpleImputer(strategy=strategy)
        df[num_cols] = imputer.fit_transform(df[num_cols])
        print(f"[handle_missing_values] Imputação '{strategy}' aplicada "
              f"em {len(num_cols)} colunas numéricas.")

    # 3. Preencher colunas categóricas
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].fillna("missing")
    if cat_cols:
        print(f"[handle_missing_values] Colunas categóricas preenchidas "
              f"com 'missing': {cat_cols}")

    return df


# ---------------------------------------------------------------------------
# Funções W&B
# ---------------------------------------------------------------------------

def ingest_raw_data(config: dict) -> pd.DataFrame:
    """
    Baixa o dataset do Kaggle via kagglehub e versiona como artefato
    'raw_data' no W&B.

    Args:
        config: Dicionário de configuração global.

    Returns:
        DataFrame bruto.
    """
    run = wandb.init(
        project=config["project"]["name"],
        job_type="load_raw",
        name="load_raw",
    )

    print("[ingest_raw_data] Baixando dataset via kagglehub...")
    dataset_path = kagglehub.dataset_download(
        "mssmartypants/rice-type-classification"
    )
    print(f"[ingest_raw_data] Dataset disponível em: {dataset_path}")

    # Localizar o CSV dentro do diretório retornado
    csv_file = None
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".csv"):
                csv_file = os.path.join(root, file)
                break
    if csv_file is None:
        raise FileNotFoundError("Nenhum CSV encontrado no dataset baixado.")

    df_raw = pd.read_csv(csv_file)
    print(f"[ingest_raw_data] Shape: {df_raw.shape}")
    print(df_raw.describe())

    # Salvar localmente
    raw_path = os.path.join(ROOT_DIR, config["data"]["raw_path"])
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    df_raw.to_csv(raw_path, index=False)

    # Versionar no W&B
    artifact = wandb.Artifact(
        name="raw_data",
        type="dataset",
        description="Dados brutos do Kaggle, sem qualquer modificação.",
    )
    artifact.add_file(raw_path)
    run.log_artifact(artifact)
    print("[ingest_raw_data] Artefato 'raw_data' logado no W&B.")

    wandb.finish()
    return df_raw


def clean_and_log(df_raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Executa a pipeline de limpeza e versiona o resultado como artefato
    'clean_data' no W&B.

    Args:
        df_raw: DataFrame bruto retornado por ingest_raw_data.
        config: Dicionário de configuração global.

    Returns:
        DataFrame limpo.
    """
    run = wandb.init(
        project=config["project"]["name"],
        job_type="clean_data",
        name="clean_data",
    )

    df = df_raw.copy()
    df = remove_duplicates(df)
    df = handle_missing_values(
        df,
        strategy=config["data"]["imputation_strategy"],
        threshold=config["data"]["missing_threshold"],
    )
    print(f"[clean_and_log] Shape final do dado limpo: {df.shape}")

    # Salvar localmente
    clean_path = os.path.join(ROOT_DIR, config["data"]["clean_path"])
    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    df.to_csv(clean_path, index=False)

    # Versionar no W&B
    artifact = wandb.Artifact(
        name="clean_data",
        type="dataset",
        description="Dados após remoção de duplicatas e tratamento de nulos.",
    )
    artifact.add_file(clean_path)
    run.log_artifact(artifact)

    wandb.summary["rows_after_cleaning"] = len(df)
    wandb.summary["cols_after_cleaning"] = df.shape[1]
    print("[clean_and_log] Artefato 'clean_data' logado no W&B.")

    wandb.finish()
    return df


# ---------------------------------------------------------------------------
# Ponto de Entrada
# ---------------------------------------------------------------------------

def main() -> None:
    """Executa a Fase 1 completa: ETL com rastreamento W&B."""
    set_seed(42)
    config = load_config()

    df_raw = ingest_raw_data(config)
    df_clean = clean_and_log(df_raw, config)

    print("\n✅ Fase 1 concluída com sucesso!")
    print(f"   Dados limpos salvos em: {config['data']['clean_path']}")
    print(f"   Shape final: {df_clean.shape}")


if __name__ == "__main__":
    main()
