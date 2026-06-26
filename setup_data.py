import os
import subprocess
import zipfile
import sys

def run_cmd(cmd):
    try:
        subprocess.run(cmd, shell=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    print("Iniciando setup automático dos dados...")   
    # Verifica se a pasta já tem os dados extraídos
    train_dir = 'data/raw/train'
    if os.path.exists(train_dir) and len(os.listdir(train_dir)) > 0:
        print("Os dados já parecem estar extraídos na pasta data/raw/train!")
    else:
        print("Baixando o dataset do Kaggle...")
        # Garante que a biblioteca kaggle esteja instalada
        subprocess.run(f"{sys.executable} -m pip install kaggle", shell=True)
        # Tenta usar a API do Kaggle
        success = run_cmd(f"{sys.executable} -m kaggle competitions download -c plant-seedlings-classification -p data/raw")
        
        if not success:
            print("\nERRO: O download automático falhou.")
            print("Para baixar datasets do Kaggle automaticamente, você precisa de uma chave de API (kaggle.json).")
            print("Como resolver:")
            print("1. Entre no Kaggle.com -> Account -> Create New API Token.")
            print("2. Coloque o arquivo kaggle.json baixado na pasta ~/.kaggle/")
            print("   (ou rode no terminal: mkdir -p ~/.kaggle && cp /caminho/do/seu/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json)")
            print("Depois disso, rode este script novamente!")
            sys.exit(1)
            
        print("Download concluído! Descompactando os arquivos...")
        zip_path = 'data/raw/plant-seedlings-classification.zip'
        
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('data/raw')
            print("Descompactação concluída!")
            os.remove(zip_path) # Limpar o zip para economizar espaço
        else:
            print(f"Erro: Arquivo {zip_path} não encontrado após o download.")
            sys.exit(1)

    print("\nExecutando o script de Divisão de Dados (Splits)...")
    success = run_cmd("python src/preprocessing.py")
    
    if success:
        print("\nSucesso! Os dados foram baixados e as divisões (splits) foram criadas automaticamente.")
        print("Agora você já pode executar o arquivo run_experiments.py para treinar os modelos!")
    else:
        print("\nOcorreu um erro durante a criação dos splits.")

if __name__ == "__main__":
    # Garante que o diretório atual esteja no PYTHONPATH
    os.environ["PYTHONPATH"] = os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.makedirs('data/raw', exist_ok=True)
    main()
