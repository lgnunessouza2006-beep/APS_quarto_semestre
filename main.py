import os
import logging as logger

from src.modelo import Modelo_RF
import src.libs  # noqa: F401

if __name__ == '__main__':

    arquivos = os.listdir('.')

    if 'CSV_criados' in arquivos and 'dbqueimadas_CSV' in arquivos:
        processor = Modelo_RF()
    else:
        logger.error("Diretórios de dados CSV não encontrados. Certifique-se de que 'CSV_criados' e 'dbqueimadas_CSV' existem.")
        
        exit(1)