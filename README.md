# 🌾 Arroz MLOps — Classificação com MLP + PyTorch

**Disciplina:** Tópicos Avançados em IA A — UFRN / CERES / DCT  
**Dataset:** [mssmartypants/rice-type-classification](https://www.kaggle.com/datasets/mssmartypants/rice-type-classification) (Kaggle)  
**Stack:** Python · PyTorch · Scikit-Learn · Weights & Biases · Pandas/NumPy

---

## 📁 Estrutura do Projeto

```
projeto-arroz-mlops/
├── config/
│   └── config.yaml          # Hiperparâmetros e caminhos centralizados
├── data/
│   ├── raw/                 # Dados brutos (gerado na execução — ignorado no Git)
│   └── clean/               # Dados limpos e splits (gerado na execução)
├── src/
│   ├── data_loading.py      # Fase 1: ETL
│   ├── feature_split.py     # Fase 2: Feature Selection + Split
│   ├── model.py             # Fase 3: DataLoaders + Arquitetura MLP
│   └── train_evaluate.py    # Fase 4: Treino, Early Stopping e Métricas
├── env/                   # Ambiente virtual (ignorado no Git)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Instalação

```powershell
# 1. Criar ambiente virtual
python -m venv env

# 2. Ativar (Windows PowerShell)
env\Scripts\Activate.ps1

# 3. Instalar dependências
pip install -r requirements.txt
```

> **Permissão PowerShell:** Se houver erro de execução de scripts:
> ```powershell
> Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

## 🔑 Configuração de Credenciais

### Kaggle
1. Acesse [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token**
2. Mova o `kaggle.json` baixado para `C:\Users\<SEU_USUARIO>\.kaggle\kaggle.json`

### Weights & Biases
```powershell
env\Scripts\wandb login
```
Cole sua API Key quando solicitado (nunca escreva no código).

---

## 🚀 Execução do Pipeline

Execute os scripts **nesta ordem**, dentro do diretório raiz:

```powershell
# Ativar ambiente virtual
env\Scripts\Activate.ps1

# Fase 1: ETL — Download + Limpeza
python src/data_loading.py

# Fase 2: Feature Selection + Split
python src/feature_split.py

# Fase 4: Treinamento + Avaliação
# (model.py é importado automaticamente pelo train_evaluate.py)
python src/train_evaluate.py
```

---

## 📊 Acompanhar Experimentos

Todos os runs, métricas, artefatos e gráficos estão disponíveis em:  
**[wandb.ai](https://wandb.ai)** → Projeto `arroz-mlops-mlp`

---

## 🧪 Pilares MLOps Implementados

| Pilar | Implementação |
|---|---|
| Rastreabilidade | Artefatos W&B: `raw_data → clean_data → train_data/test_data → trained_model` |
| Reprodutibilidade | `set_seed(42)` em todos os scripts |
| Sem Data Leakage | `scaler.fit()` exclusivamente nos dados de treino |
| Parâmetros centralizados | Tudo em `config/config.yaml` |
| Segurança | API Keys via variável de ambiente, nunca no código |
