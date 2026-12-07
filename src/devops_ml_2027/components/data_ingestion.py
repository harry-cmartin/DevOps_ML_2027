

import os
import sys
from devops_ml_2027.exception import CustomException
from devops_ml_2027.logger import logging
import pandas as pd

from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from devops_ml_2027.components.data_transformation import DataTransformationConfig, DataTransformation


'''
Ingestão de dados: lê o dataset original, salva uma cópia bruta (raw)
e divide em arquivos de treino (train.csv) e teste (test.csv) dentro de artifacts/.
'''


# @dataclass cria automaticamente o __init__ para guardar apenas configurações (caminhos de arquivos)
@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join('artifacts', "train.csv")  # onde salvar os dados de treino (80%)
    test_data_path: str = os.path.join('artifacts', "test.csv")    # onde salvar os dados de teste (20%)
    raw_data_path: str = os.path.join('artifacts', "raw.csv")      # cópia intacta do dataset original


class DataIngestion:
    def __init__(self):
        # Ao instanciar DataIngestion(), carrega os caminhos definidos em DataIngestionConfig
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Comecando a ingestão de dados")

        try:
            # 1. Lê o CSV original (fonte de dados) em um DataFrame do Pandas
            df = pd.read_csv('ExploratoryDA/data/stud.csv')
            logging.info("Leitura do dataset")

            # 2. Garante que a pasta 'artifacts/' existe (exist_ok=True evita erro se já existir)
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            # 3. Salva uma cópia bruta do dataset antes de qualquer divisão ou alteração
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            # 4. Divide os dados: 80% treino e 20% teste (random_state=42 garante o mesmo sorteio sempre)
            logging.info("Split de dados de teste")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            # 5. Salva os dois conjuntos separados em CSV (index=False evita salvar coluna extra de índice)
            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info("Ingestion esta completa")

            # 6. Retorna os caminhos de treino e teste para a próxima etapa (DataTransformation)
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            # Captura qualquer erro e relança com arquivo + linha + mensagem via CustomException
            raise CustomException(e, sys)


# Bloco de teste local: só roda quando executamos este arquivo diretamente no terminal
if __name__ == "__main__":
    # Etapa 1: executa a ingestão e recebe os caminhos de train.csv e test.csv
    object = DataIngestion()
    trainData, testData = object.initiate_data_ingestion()

    # Etapa 2: passa os caminhos gerados para a transformação/pré-processamento
    transform = DataTransformation()
    transform.initiate_data_transformation(trainData, testData)


