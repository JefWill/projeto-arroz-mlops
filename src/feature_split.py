"""
Fase 2: Seleção de Variáveis e Divisão de Dados (Feature Selection + Split)
Script: src/feature_split.py

Responsabilidades:
    - Carregar artefato 'clean_data' do W&B
    - Remover coluna 'id' (sem poder preditivo)
    - Aplicar 3 métodos de Feature Selection e gerar ranking unificado
    - Calcular VIF e eliminar multicolinearidade (VIF > 10)
    - Dividir dados estratificadamente (80/20)
    - Executar Teste KS para validar split
    - Versionar 'train_data' e 'test_data' no W&B
"""

import os
import random

import numpy as np
import pandas as pd
import wandb
import yaml
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fixa sementes para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[set_seed] Semente fixada em {seed}.")


def load_config(config_path: str = None) -> dict:
    """Carrega o dicionário de configuração do YAML."""
    if config_path is None:
        config_path = os.path.join(ROOT_DIR, "config", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_minmax(series: pd.Series) -> pd.Series:
    """
    Normaliza uma Series para o intervalo [0, 1] via Min-Max.

    Args:
        series: Série com scores a normalizar.

    Returns:
        Série normalizada.
    """
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_val) / (max_val - min_val)


# ---------------------------------------------------------------------------
# Métodos de Feature Selection
# ---------------------------------------------------------------------------

def compute_pearson_scores(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    Correlação de Pearson (valor absoluto) entre cada feature e o target.
    Captura relações lineares entre variáveis contínuas e o alvo binário.

    Args:
        X: Features.
        y: Variável alvo.

    Returns:
        Series com scores de correlação absoluta.
    """
    scores = X.apply(lambda col: abs(col.corr(y)))
    print(f"[pearson] Calculado para {len(scores)} features.")
    return scores


def compute_mutual_info_scores(
    X: pd.DataFrame, y: pd.Series, random_state: int = 42
) -> pd.Series:
    """
    Informação Mútua para classificação.
    Captura dependências não-lineares que Pearson não detecta.

    Args:
        X: Features.
        y: Variável alvo binária.
        random_state: Semente.

    Returns:
        Series com scores de informação mútua.
    """
    mi = mutual_info_classif(X, y, random_state=random_state)
    print("[mutual_info] Calculado.")
    return pd.Series(mi, index=X.columns)


def compute_rf_importance(
    X: pd.DataFrame, y: pd.Series, random_state: int = 42
) -> pd.Series:
    """
    Importância de features via RandomForestClassifier.
    Baseada na redução de impureza de Gini — robusta a não-linearidades.

    Args:
        X: Features.
        y: Variável alvo.
        random_state: Semente.

    Returns:
        Series com importâncias do RF.
    """
    rf = RandomForestClassifier(
        n_estimators=100, random_state=random_state, n_jobs=-1
    )
    rf.fit(X, y)
    print("[random_forest] Importâncias calculadas.")
    return pd.Series(rf.feature_importances_, index=X.columns)


# ---------------------------------------------------------------------------
# VIF e KS Test
# ---------------------------------------------------------------------------

def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula o Fator de Inflação da Variância (VIF) para detectar
    multicolinearidade. VIF > 10 indica redundância crítica entre features.

    Args:
        X: DataFrame com features a avaliar.

    Returns:
        DataFrame com colunas ['feature', 'VIF'] ordenado descendentemente.
    """
    vif_data = pd.DataFrame({
        "feature": X.columns,
        "VIF": [
            variance_inflation_factor(X.values.astype(float), i)
            for i in range(X.shape[1])
        ],
    })
    return vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)


def run_ks_test(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """
    Teste de Kolmogorov-Smirnov por feature.
    Valida se as distribuições de treino e teste são estatisticamente similares.
    p-valor > 0.05 indica que as distribuições não diferem significativamente.

    Args:
        X_train: Features de treino.
        X_test: Features de teste.

    Returns:
        DataFrame com estatística KS e p-valor por feature.
    """
    results = []
    for col in X_train.columns:
        stat, p_val = ks_2samp(X_train[col], X_test[col])
        results.append({
            "feature": col,
            "KS_statistic": round(stat, 4),
            "p_value": round(p_val, 4),
        })
    return (
        pd.DataFrame(results)
        .sort_values("KS_statistic", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Ponto de Entrada
# ---------------------------------------------------------------------------

def main() -> None:
    """Executa a Fase 2: Feature Selection + Split com rastreamento W&B."""
    set_seed(42)
    config = load_config()

    run = wandb.init(
        project=config["project"]["name"],
        job_type="split_data",
        name="feature_selection_split",
    )

    # --- Passo 1: Carregar artefato clean_data do W&B ---
    print("\n[main] Baixando artefato 'clean_data' do W&B...")
    artifact = run.use_artifact("clean_data:latest", type="dataset")
    artifact_dir = artifact.download()
    csv_file = next(
        f for f in os.listdir(artifact_dir) if f.endswith(".csv")
    )
    df = pd.read_csv(os.path.join(artifact_dir, csv_file))
    print(f"[main] Dados carregados: {df.shape}")

    # --- Passo 2: Remover ID e definir X, y ---
    if "id" in df.columns:
        df = df.drop(columns=["id"])
        print("[main] Coluna 'id' removida (sem poder preditivo).")

    target_col = config["data"]["target_col"]

    # Codificar target se vier como string (ex: "Jasmine", "Gonen")
    if df[target_col].dtype == object:
        le = LabelEncoder()
        df[target_col] = le.fit_transform(df[target_col])
        print(f"[main] Target codificado: {dict(enumerate(le.classes_))}")

    X = df.drop(columns=[target_col])
    y = df[target_col]
    print(f"[main] X: {X.shape} | Distribuição do target:\n{y.value_counts()}")

    # --- Passo 3: 3 Métodos de Feature Selection ---
    print("\n[main] Calculando scores de Feature Selection...")
    seed = config["project"]["random_state"]

    pearson = normalize_minmax(compute_pearson_scores(X, y))
    mi     = normalize_minmax(compute_mutual_info_scores(X, y, seed))
    rf     = normalize_minmax(compute_rf_importance(X, y, seed))

    ranking_df = pd.DataFrame({
        "Pearson":      pearson,
        "MutualInfo":   mi,
        "RandomForest": rf,
    })
    ranking_df["Score_Medio"] = ranking_df.mean(axis=1)
    ranking_df = ranking_df.sort_values("Score_Medio", ascending=False)

    print("\n[main] Ranking de Features (normalizado):")
    print(ranking_df.round(4).to_string())

    wandb.log({
        "feature_ranking": wandb.Table(
            dataframe=ranking_df.reset_index().rename(
                columns={"index": "feature"}
            )
        )
    })

    # --- Passo 4: Filtro por VIF (eliminar multicolinearidade) ---
    print("\n[main] Calculando VIF iterativamente...")
    vif_threshold = config["feature_selection"]["vif_threshold"]
    selected = list(ranking_df.index)

    while True:
        vif_df = calculate_vif(X[selected])
        max_vif_row = vif_df.iloc[0]
        print(f"   VIF máximo: {max_vif_row['feature']} = {max_vif_row['VIF']:.2f}")

        if max_vif_row["VIF"] <= vif_threshold:
            print(f"[main] Todas as features com VIF <= {vif_threshold}. ✅")
            break

        removed = max_vif_row["feature"]
        selected.remove(removed)
        print(f"   Removida por VIF alto: '{removed}'")

    print(f"\n[main] {len(selected)} features selecionadas: {selected}")
    wandb.log({"vif_analysis": wandb.Table(dataframe=vif_df)})
    wandb.summary["n_features"] = len(selected)
    wandb.summary["features_finais"] = str(selected)

    # --- Passo 5: Split Estratificado ---
    X_final = X[selected]
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y,
        test_size=config["data"]["test_size"],
        random_state=config["project"]["random_state"],
        stratify=y,
    )
    print(f"\n[main] Train: {X_train.shape} | Test: {X_test.shape}")

    # --- Passo 6: Teste KS ---
    print("\n[main] Executando Teste de Kolmogorov-Smirnov...")
    ks_df = run_ks_test(X_train, X_test)
    print(ks_df.to_string())
    wandb.log({"ks_test": wandb.Table(dataframe=ks_df)})

    # --- Passo 7: Salvar e versionar artefatos ---
    os.makedirs(os.path.join(ROOT_DIR, "data", "clean"), exist_ok=True)

    train_df = X_train.copy()
    train_df[target_col] = y_train.values
    test_df = X_test.copy()
    test_df[target_col] = y_test.values

    train_path = os.path.join(ROOT_DIR, config["data"]["train_path"])
    test_path  = os.path.join(ROOT_DIR, config["data"]["test_path"])
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    for name, path, desc in [
        ("train_data", train_path, "Dados de treino após feature selection e split estratificado."),
        ("test_data",  test_path,  "Dados de teste após feature selection e split estratificado."),
    ]:
        art = wandb.Artifact(name=name, type="dataset", description=desc)
        art.add_file(path)
        run.log_artifact(art)
        print(f"[main] Artefato '{name}' logado no W&B.")

    print("\n✅ Fase 2 concluída com sucesso!")
    wandb.finish()


if __name__ == "__main__":
    main()
