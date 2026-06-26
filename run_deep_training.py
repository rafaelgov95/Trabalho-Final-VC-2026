import os
import subprocess
import glob

def run_cmd(cmd):
    """Executa um comando no shell e exibe a saída em tempo real."""
    print(f"\n{'='*60}")
    print(f"Executando: {cmd}")
    print(f"{'='*60}")
    subprocess.run(cmd, shell=True, check=True)

def main():
    print("Iniciando a Fase 2: Deep Training dos Melhores Modelos...")
    print("Os limites foram ajustados para 1000 épocas. O treinamento irá parar sozinho quando o modelo não aprender mais.")

    # DenseNet121 (Full Fine-Tuning) - Também possui ótima convergência
    run_cmd("python src/train.py --experiment_name exp_fase2_densenet_full --model_name densenet121 --fine_tune_type full --use_augmentation --epochs 1000 --patience 25")

    # EfficientNetV2-S (Full Fine-Tuning) - SOTA
    run_cmd("python src/train.py --experiment_name exp_fase2_efficientnet_v2_s_full --model_name efficientnet_v2_s --fine_tune_type full --use_augmentation --epochs 1000 --patience 25")

    # ConvNeXt Small (Full Fine-Tuning) - SOTA
    run_cmd("python src/train.py --experiment_name exp_fase2_convnext_small_full --model_name convnext_small --fine_tune_type full --use_augmentation --epochs 1000 --patience 25")


    print("\nTodos os treinamentos da Fase 2 foram concluídos! Executando avaliação (Evaluation) final...")

    # Avaliação (Evaluation) Ensemble com TTA para os modelos da Fase 2
    saved_models = glob.glob(os.path.join("saved_models", "exp_fase2_*_best.pth"))
    models_arg = " ".join(saved_models)
    run_cmd(f"python src/evaluate_ensemble_tta.py --model_paths {models_arg} --use_tta")

    print("\nDeep Training Finalizado! Verifique as pastas results/ e figures/ para as curvas consolidadas!")

if __name__ == "__main__":
    os.environ["PYTHONPATH"] = os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
    main()
