'''
Validação e tratamento dos dados ingeridos:
preenche valores ausentes, converte textos em números, padroniza escalas
e salva o pré-processador pronto (.pkl) para reutilizar em produção.
'''

import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from devops_ml_2027.utils import save_object
from devops_ml_2027.exception import CustomException
from devops_ml_2027.logger import logging


# Guarda o caminho onde o objeto de pré-processamento treinado será salvo em disco (.pkl)
@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', "processor.pkl")


class DataTransformation:
    def __init__(self):
        # Carrega a configuração com o caminho do processor.pkl
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        '''
        Monta a "receita" (ColumnTransformer) de pré-processamento separada
        para colunas numéricas e colunas categóricas, ainda sem aplicar nos dados.
        '''

        try:
            # Colunas de entrada (features) numéricas e categóricas (note que o alvo math_score fica de fora)
            numerical_Collums = ['writing_score', 'reading_score']
            categoriacal_collums = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course",
            ]

            # Pipeline para colunas NUMÉRICAS:
            # 1) SimpleImputer(median): substitui valores nulos (NaN) pela mediana da coluna
            # 2) StandardScaler: coloca os números na mesma escala (média 0, desvio padrão 1)
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Pipeline para colunas CATEGÓRICAS (texto):
            # 1) SimpleImputer(most_frequent): preenche nulos com o valor mais frequente (moda)
            # 2) OneHotEncoder: transforma categorias de texto em colunas binárias (0 e 1)
            # 3) StandardScaler(with_mean=False): escala sem subtrair a média (obrigatório p/ matriz esparsa do OneHotEncoder)
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder()),
                    ("scaler", StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"Colunas de categoria: {categoriacal_collums}")
            logging.info(f"Colunas numericas: {numerical_Collums}")

            # ColumnTransformer aplica cada pipeline apenas nas suas respectivas colunas e junta o resultado em uma única matriz
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_Collums),
                    ("cat_pipeline", cat_pipeline, categoriacal_collums)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_Path, test_path):
        '''
        Lê train.csv e test.csv, aplica o pré-processamento sem vazamento de dados (data leakage),
        salva o objeto preprocessor em artifacts/processor.pkl e retorna os arrays prontos pro treino.
        '''

        try:
            # 1. Lê os arquivos de treino e teste gerados pelo DataIngestion
            train_df = pd.read_csv(train_Path)
            test_df = pd.read_csv(test_path)
            logging.info("Leitura completa")

            # 2. Obtém o ColumnTransformer (a "receita" de transformação)
            logging.info("Obtendo objeto de pre processamento")
            preprocessing_obj = self.get_data_transformer_object()

            # Define qual coluna queremos prever (target / y)
            target_column_name = "math_score"
            numerical_Collums = ['writing_score', 'reading_score']

            # 3. Separa X (features de entrada) e y (target) no conjunto de TREINO
            input_feature_train_df = train_df.drop(columns=[target_column_name])
            target_feature_train_df = train_df[target_column_name]

            # 4. Separa X (features de entrada) e y (target) no conjunto de TESTE
            input_feature_test_df = test_df.drop(columns=[target_column_name])
            target_feature_test_df = test_df[target_column_name]

            logging.info("Aplicando objeto pre processing nos dados de treino e teste")

            # 5. Aplica o pré-processamento:
            # - fit_transform no TREINO: aprende medianas, médias, categorias e já transforma o treino
            # - transform no TESTE: usa APENAS o que aprendeu no treino (evita vazamento de dados / data leakage)
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # 6. Cola de volta a coluna alvo (y) como última coluna dos arrays NumPy (np.c_ concatena lado a lado)
            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            # 7. Salva o preprocessor já treinado (artifacts/processor.pkl) para aplicar exatamente a mesma transformação em dados novos
            logging.info("Pre processamento salvo")
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            # 8. Retorna as matrizes prontas (treino e teste) + caminho do .pkl para o ModelTrainer
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)
