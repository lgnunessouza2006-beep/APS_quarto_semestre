#!/bin/bash

# Cores para output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Verifica se o arquivo .jkl e 3 CSVs existem
check_model_and_data() {
    # Conta quantos arquivos CSV existem na pasta CSV_criados
    csv_count=$(find CSV_criados -name '*.csv' 2>/dev/null | wc -l)
    
    # Verifica se o modelo existe E se tem 3 CSVs
    if [ -f "modelo_RF.jkl" ] && [ "$csv_count" -eq 3 ]; then
        return 0  # Arquivo e 3 CSVs existem
    else
        return 1  # Falta arquivo ou CSVs
    fi
}

echo -e "${YELLOW}=== Sistema de Execução ===${NC}\n"

# Se os arquivos existem, oferece opções
if check_model_and_data; then
    echo -e "${GREEN}✓ Modelo e dados (3 CSVs) encontrados!${NC}\n"
    echo "Escolha uma opção:"
    echo "1) Rodar Streamlit"
    echo "2) Rodar main.py"
    echo "3) Sair"
    echo ""
    read -p "Digite sua escolha (1/2/3): " choice
    
    case $choice in
        1)
            echo -e "${GREEN}Iniciando Streamlit...${NC}\n"
            streamlit run src/app/app.py --server.port=8501 --server.address=0.0.0.0
            ;;
        2)
            echo -e "${GREEN}Executando main.py...${NC}\n"
            python main.py
            ;;
        3)
            echo "Saindo..."
            exit 0
            ;;
        *)
            echo -e "${RED}Opção inválida!${NC}"
            exit 1
            ;;
    esac
else
    csv_count=$(find CSV_criados -name '*.csv' 2>/dev/null | wc -l)
    echo -e "${RED}✗ Modelo e arquivos CSV não encontardos!${NC}"
    echo -e "${YELLOW}Executando main.py para fazer o tratamento dos dados e criar o modelo...${NC}\n"
    python main.py
fi