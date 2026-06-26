# Plant Seedlings Classification - Projeto Final de Deep Learning

Este repositório contém a implementação do trabalho final de Deep Learning para Visão Computacional, focando na classificação de mudas de plantas do dataset "Plant Seedlings Classification" do Kaggle. O projeto foi projetado como um artigo científico/trabalho acadêmico completo com múltiplos experimentos.

## Instalação e Dependências

Crie um ambiente virtual e instale as dependências:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

O projeto requer as seguintes bibliotecas principais:
- PyTorch / Torchvision
- Scikit-learn
- Pandas
- Matplotlib / Seaborn
- tqdm

## Download e Setup do Dataset

1. Obtenha suas credenciais do Kaggle (`kaggle.json`).
2. Instale a biblioteca do Kaggle: `pip install kaggle`
3. Execute o script de download e preparação do dataset. Este script criará as divisões estratificadas de Treino (70%), Validação (15%) e Teste (15%):

```bash
python setup_data.py
```

Isto baixará os dados para `data/raw` e criará os CSVs de split em `data/splits`.

## Estrutura do Projeto

* `data/`: Dados brutos, processados e os splits de treino/validação/teste.
* `src/`: Códigos-fonte Python principais (`preprocessing.py`, `dataset.py`, `train.py`, `evaluate.py`, `run_final_training.py`, `utils.py`).
* `models/`: Definições das arquiteturas dos modelos em `architectures.py`.
* `saved_models/`: Pesos dos modelos treinados (.pth).
* `results/`: Métricas exportadas em formato JSON.
* `figures/`: Gráficos gerados de treinamento e matrizes de confusão.
* `Relatorio_Tecnico.md`: Relatório acadêmico completo com a análise dos resultados.
* `Apresentacao.md`: Slides da apresentação para a disciplina.

## Treinamento

Para executar o treinamento de um modelo, utilize o `src/train.py`. Você pode variar a arquitetura, fine-tuning e hyperparâmetros:

```bash
# Exemplo 1: Treinar ResNet50 baseline congelando as camadas base (Sem Data Augmentation)
python src/train.py --experiment_name exp1_resnet50_no_aug --model_name resnet50 --fine_tune_type classifier_only

# Exemplo 2: Treinar DenseNet com Data Augmentation e Fine-Tuning completo (SOTA)
python src/train.py --experiment_name exp_fase2_densenet_full --model_name densenet121 --fine_tune_type full --use_augmentation
```

## Avaliação

Para avaliar um modelo treinado e gerar matrizes de confusão:

```bash
python src/evaluate.py --experiment_name nome_do_exp --model_name resnet50 --model_path saved_models/nome_do_exp_best.pth
```
Os resultados de acurácia, F1-Score e matriz de confusão serão salvos nos diretórios `results/` e `figures/`.

## Ensemble e Inferência Avançada (TTA)

Você pode realizar a inferência utilizando Test-Time Augmentation (TTA) e um Ensemble de múltiplos modelos simultâneos:

```bash
python src/evaluate_ensemble_tta.py --model_paths saved_models/model1.pth saved_models/model2.pth --use_tta
```

## Reprodução dos Resultados Finais

Para rodar todos os experimentos da bateria final automaticamente:

```bash
python src/run_final_training.py
```
*Aviso: Este script irá treinar 5 arquiteturas completas e no final rodará o Ensemble TTA. Recomendado rodar em ambiente com GPU dedicada.*
