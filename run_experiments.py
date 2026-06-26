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
    print("Iniciando a bateria de Experimentos...")

    # Experimento 1: ResNet50 sem Data Augmentation
    run_cmd("python src/train.py --experiment_name exp1_resnet50_no_aug --model_name resnet50 --fine_tune_type classifier_only")

    # Experimento 2: ResNet50 com Data Augmentation
    run_cmd("python src/train.py --experiment_name exp2_resnet50_aug --model_name resnet50 --fine_tune_type classifier_only --use_augmentation")

    # Experimento 3: EfficientNet-B0
    run_cmd("python src/train.py --experiment_name exp3_efficientnet_b0 --model_name efficientnet_b0 --fine_tune_type classifier_only --use_augmentation")

    # Experimento 4: MobileNetV2
    run_cmd("python src/train.py --experiment_name exp4_mobilenet_v2 --model_name mobilenet_v2 --fine_tune_type classifier_only --use_augmentation")

    # Experimento 5: DenseNet121
    run_cmd("python src/train.py --experiment_name exp5_densenet121 --model_name densenet121 --fine_tune_type classifier_only --use_augmentation")

    # Experimento 6: Comparação de Learning Rates (usando ResNet50 + Augmentation)
    run_cmd("python src/train.py --experiment_name exp6_lr_0.01 --model_name resnet50 --fine_tune_type classifier_only --use_augmentation --learning_rate 0.01")
    run_cmd("python src/train.py --experiment_name exp6_lr_0.0001 --model_name resnet50 --fine_tune_type classifier_only --use_augmentation --learning_rate 0.0001")

    # Experimento 7: Comparação de Batch Sizes
    run_cmd("python src/train.py --experiment_name exp7_bs_16 --model_name resnet50 --fine_tune_type classifier_only --use_augmentation --batch_size 16")
    run_cmd("python src/train.py --experiment_name exp7_bs_64 --model_name resnet50 --fine_tune_type classifier_only --use_augmentation --batch_size 64")

    # Experimento 8: Fine-Tuning completo (comparando com classifier_only do Exp 2)
    run_cmd("python src/train.py --experiment_name exp8_finetune_full --model_name resnet50 --fine_tune_type full --use_augmentation")

    print("\nTodos os treinamentos concluídos! Executando avaliação (Evaluation) para os melhores modelos de cada experimento...")

    # Avaliação (Evaluation)
    saved_models = glob.glob(os.path.join("saved_models", "*_best.pth"))
    for model_path in saved_models:
        filename = os.path.basename(model_path)
        exp_name = filename.replace("_best.pth", "")
        
        # Extrair model_name do exp_name (heurística básica)
        arch = "resnet50"
        if "efficientnet" in exp_name:
            arch = "efficientnet_b0"
        elif "mobilenet" in exp_name:
            arch = "mobilenet_v2"
        elif "densenet" in exp_name:
            arch = "densenet121"
            
        print(f"\nAvaliando {exp_name} com arquitetura {arch}...")
        run_cmd(f"python src/evaluate.py --experiment_name {exp_name} --model_name {arch} --model_path {model_path}")

    print("\nTudo finalizado! Verifique as pastas results/ e figures/")

if __name__ == "__main__":
    # Garante que o PYTHONPATH enxergue o diretório atual
    os.environ["PYTHONPATH"] = os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
    main()
