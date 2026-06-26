import os
import sys
import subprocess
import glob

def run_cmd(cmd):
    print(f"\\n{'='*60}")
    print(f"Executando: {cmd}")
    print(f"{'='*60}")
    subprocess.run(cmd, shell=True, check=True)

def main():
    # Change working directory to project root so 'src/train.py' works
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    os.chdir(project_root)
    
    python_exe = sys.executable
    
    print("Iniciando a Bateria Final: Em Busca dos 100%...")
    print("Os modelos utilizarão a máscara HSV e configurações SOTA.")

    # 1. ResNet50
    run_cmd(f"{python_exe} src/train.py --experiment_name final_resnet50 --model_name resnet50 --fine_tune_type full --use_augmentation --epochs 200 --patience 20")

    # 2. EfficientNetV2-S
    run_cmd(f"{python_exe} src/train.py --experiment_name final_efficientnet_v2_s --model_name efficientnet_v2_s --fine_tune_type full --use_augmentation --epochs 200 --patience 20")

    # 3. ConvNeXt Small
    run_cmd(f"{python_exe} src/train.py --experiment_name final_convnext_small --model_name convnext_small --fine_tune_type full --use_augmentation --epochs 200 --patience 20")

    # 4. DenseNet121
    run_cmd(f"{python_exe} src/train.py --experiment_name final_densenet121 --model_name densenet121 --fine_tune_type full --use_augmentation --epochs 200 --patience 20")

    # 5. EfficientNet-B0
    run_cmd(f"{python_exe} src/train.py --experiment_name final_efficientnet_b0 --model_name efficientnet_b0 --fine_tune_type full --use_augmentation --epochs 200 --patience 20")

    print("\\nTreinamentos SOTA concluídos! Executando Avaliação em Ensemble + TTA...")
    
    # Executar Ensemble com Test-Time Augmentation
    best_models = glob.glob(os.path.join("saved_models", "final_*_best.pth"))
    models_arg = " ".join(best_models)
    run_cmd(f"python src/evaluate_ensemble_tta.py --model_paths {models_arg} --use_tta")

    print("\\nProcesso 100% Concluído!")

if __name__ == "__main__":
    os.environ["PYTHONPATH"] = os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
    main()
