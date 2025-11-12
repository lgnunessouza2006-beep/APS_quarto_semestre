# Use a base image do Python
FROM python:3.13-slim

# Defina o diretório de trabalho dentro do container
WORKDIR /app

# Copie os arquivos necessários para o container
COPY . /app

# Copie o script de entrada
COPY entrypoint.sh /app/entrypoint.sh

# Dê permissão de execução ao script
RUN chmod +x /app/entrypoint.sh

# Instale o pip atualizado
RUN python -m pip install --upgrade pip

# Instale as dependências
RUN pip install scikit-learn pandas numpy matplotlib seaborn joblib streamlit folium streamlit-folium

# Exponha a porta padrão do Streamlit
EXPOSE 8501

# Execute o script de entrada
ENTRYPOINT ["/app/entrypoint.sh"]