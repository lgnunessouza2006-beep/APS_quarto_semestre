# Projeto de Classificação de Dados do INPE com Rotulagem Manual e Random Forest

## 🎯 Objetivo do Projeto

Este projeto tem como objetivo principal demonstrar um pipeline de Machine Learning que combina a flexibilidade da rotulagem manual de dados com a robustez de um modelo de classificação avançado. Especificamente, ele aborda:

-   **Leitura de Dados**: Utiliza a biblioteca padrão `csv` do Python para carregar dados brutos do INPE.
-   **Pré-processamento e Limpeza**:
    -   Remove registros que contêm valores inválidos (representados por `999`) em colunas de features numéricas.
    -   Filtra o dataset para incluir apenas amostras pertencentes ao bioma **Amazônia**.
    -   Converte as features numéricas para o tipo `float`.
-   **Rotulagem Manual com TADs**:
    -   Emprega Tipos Abstratos de Dados (TADs) — **Fila (Queue)** — para gerenciar o processo de rotulagem manual.
    -   A Fila é usada para enfileirar exemplos que precisam de um rótulo.
-   **Divisão de Dados**: Após a rotulagem, o conjunto de dados é dividido em 80% para treinamento do modelo e 20% para teste, garantindo uma avaliação imparcial.
-   **Treinamento e Avaliação do Modelo**:
    -   Utiliza o algoritmo **Random Forest Progression** da biblioteca `scikit-learn` para treinar um modelo de classificação.
    -   Avalia o desempenho do modelo usando métricas como acurácia, relatório de classificação (precision, recall, F1-score) e matriz de confusão.
    -   Analisa a importância das features para entender quais variáveis mais contribuem para as previsões do modelo.
-   **Validação do Modelo**:
    -   Realiza validação com dados reais e com médias históricas para simular o comportamento em produção.
    -   Gera gráficos comparativos de desempenho, incluindo acurácia, F1-score e matriz de confusão.
-   **Predição e Visualização**:
    -   Implementa uma aplicação interativa com Streamlit para realizar predições de risco de queimadas.
    -   Gera mapas sensoriais com Folium para visualizar os resultados das predições.

Este projeto é ideal para cenários onde a qualidade dos rótulos é crítica e exige intervenção humana, ao mesmo tempo em que se beneficia de um classificador poderoso.

---

## 🚀 Como Ativar o Ambiente Virtual (venv)

É altamente recomendável usar um ambiente virtual para isolar as dependências do projeto.

### Pré-requisitos

-   **Python 3.12+** (versão recomendada)
-   **pip** (gerenciador de pacotes do Python) atualizado:
    ```bash
    python -m pip install --upgrade pip
    ```

### 💻 macOS e Linux

1.  **Criar o ambiente virtual**:
    ```bash
    python3 -m venv .venv
    ```
2.  **Ativar o ambiente virtual**:
    ```bash
    source .venv/bin/activate
    ```
3.  **Desativar o ambiente virtual** (quando terminar de trabalhar no projeto):
    ```bash
    deactivate
    ```

### 🖥️ Windows (PowerShell)

1.  **Criar o ambiente virtual**:
    ```powershell
    python -m venv .venv
    ```
2.  **Ativar o ambiente virtual**:
    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```
    *Se você encontrar um erro de execução de script, pode ser necessário ajustar a política de execução do PowerShell. Abra o PowerShell como **Administrador** e execute:*
    ```powershell
    Set-ExecutionPolicy RemoteSigned
    ```
    *Após isso, tente ativar o ambiente virtual novamente.*

3.  **Desativar o ambiente virtual**:
    ```powershell
    deactivate
    ```

---

## 📂 Estrutura do Projeto

-   **`src/modelo.py`**: Contém a classe `Modelo_RF`, responsável por processar os dados, treinar o modelo Random Forest e salvar o modelo treinado.
-   **`src/tratando_dados.py`**: Contém a classe `Tratando_Dados`, que realiza o pré-processamento e limpeza dos dados utilizando multiprocessing.
-   **`src/preditor.py`**: Contém a classe `PredictorQueimadas`, que carrega o modelo treinado e realiza predições com base nos dados fornecidos.
-   **`src/app/app.py`**: Implementa a interface interativa com Streamlit para realizar predições e visualizar os resultados em um mapa sensorial.
-   **`src/libs/log.py`**: Gerencia o sistema de logging para registrar informações importantes durante a execução do pipeline.
-   **`entrypoint.sh`**: Script de entrada que verifica os arquivos necessários e oferece opções para rodar o Streamlit ou o processamento de dados.
-   **`Dockerfile`**: Arquivo de configuração para criar uma imagem Docker que executa o projeto.

---

## 🛠️ Como Executar o Projeto

### 1. Criar o Modelo

Para processar os dados e treinar o modelo Random Forest, execute o seguinte comando:

```bash
python main.py
```

Isso irá:
- Processar os dados na pasta `dbqueimadas_CSV`.
- Gerar o arquivo do modelo treinado `modelo_RF.jkl`.
- Salvar os dados processados na pasta `CSV_criados`.

### 2. Rodar a Aplicação Streamlit

Para iniciar a interface interativa com Streamlit, execute o seguinte comando:

```bash
streamlit run src/app/app.py
```

Isso abrirá uma interface web onde você poderá:
- Selecionar a data e os municípios para predição.
- Visualizar os resultados em um mapa sensorial interativo.

### 3. Executar com Docker ou Podman

#### Pré-requisitos

Certifique-se de que:
- As pastas **dbqueimadas_CSV** e **CSV_criados** estão criadas.
- Os arquivos CSV necessários estão dentro dessas pastas.
- O modelo treinado `modelo_RF.jkl` está presente na raiz do projeto.

#### Construir a Imagem Docker

Para criar a imagem Docker, execute:

```bash
docker build -t meu-streamlit:1.0 .
```

Ou, se estiver usando Podman:

```bash
podman build -t meu-streamlit:1.0 .
```

#### Rodar o Container

Para executar o container, use:

```bash
docker run -p 8501:8501 meu-streamlit:1.0
```

Ou, com Podman:

```bash
podman run -p 8501:8501 meu-streamlit:1.0
```

Isso irá:
- Iniciar o script de entrada `entrypoint.sh`.
- Verificar se os arquivos necessários estão presentes.
- Oferecer opções para rodar o Streamlit ou o processamento de dados.

---

## 🖥️ Considerações sobre Multiprocessing

O projeto utiliza multiprocessing para otimizar o processamento de grandes volumes de dados. Essa técnica permite dividir o trabalho entre múltiplos núcleos do processador, reduzindo o tempo de execução. No entanto, o comportamento do multiprocessing pode variar dependendo do sistema operacional:

- **Linux e macOS**: Multiprocessing funciona de forma eficiente, aproveitando os núcleos disponíveis.
- **Windows**: Pode haver diferenças na inicialização dos processos devido à forma como o sistema operacional gerencia multiprocessing.

### Recomendação para Processamento de Dados e Criação do Modelo

Para garantir a execução consistente e eficiente do processamento de dados e criação do modelo, é altamente recomendável:

1. **Utilizar Docker ou Podman**:
    - Essas ferramentas garantem que o ambiente seja configurado corretamente, independentemente do sistema operacional.
    - O Dockerfile incluído no projeto configura o ambiente e executa o script de entrada `entrypoint.sh`, que verifica os arquivos necessários e oferece opções para rodar o Streamlit ou o processamento de dados.

---

## 📦 Bibliotecas Utilizadas

As seguintes bibliotecas Python são necessárias para executar este projeto:

-   **`scikit-learn`**: Para a implementação do modelo Random Forest e métricas de avaliação.
-   **`pandas`**: Embora a leitura inicial use `csv` padrão, `pandas` é uma ferramenta poderosa para manipulação e análise de dados, sendo uma dependência comum em projetos de ML.
-   **`numpy`**: Biblioteca fundamental para computação numérica em Python, base para `pandas` e `scikit-learn`.
-   **`matplotlib`**: Para a criação de gráficos e visualizações (ex: matriz de confusão, importância de features).
-   **`seaborn`**: Baseado em `matplotlib`, oferece uma interface de alto nível para criar gráficos estatísticos atraentes e informativos.
-   **`joblib`**: Para salvar e carregar o modelo treinado.
-   **`logging`**: Para registrar informações importantes durante a execução do pipeline.
-   **`streamlit`**: Para criar uma interface web interativa para predições.
-   **`folium`**: Para gerar mapas interativos com visualização de risco de queimadas.
-   **`streamlit-folium`**: Para integrar mapas Folium na aplicação Streamlit.

### Instalação das Bibliotecas

Com o ambiente virtual ativado, instale todas as dependências de uma vez:

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib streamlit folium streamlit-folium
```

---

### Importante: Pré-requisito para Rodar o Streamlit

Antes de iniciar a aplicação Streamlit, é necessário garantir que o modelo treinado e os arquivos de dados processados estejam disponíveis. Caso contrário, a aplicação não poderá ser executada.

Para criar o modelo e processar os dados utilizando Docker:

1. Certifique-se de que o Docker está instalado e configurado corretamente em sua máquina.

2. Construa a imagem Docker do projeto utilizando o `Dockerfile` incluído:
    ```bash
    docker build -t meu-streamlit:1.0 .
    ```

3. Execute o container criado a partir da imagem:
    ```bash
    docker run -p 8501:8501 meu-streamlit:1.0
    ```

    Isso irá:
    - Processar os dados na pasta `dbqueimadas_CSV`.
    - Gerar o arquivo do modelo treinado `modelo_RF.jkl`.
    - Salvar os dados processados na pasta `CSV_criados`.
    - Iniciar automaticamente a aplicação Streamlit após a criação do modelo.

4. Após o container estar em execução, acesse a aplicação Streamlit no navegador em: [http://localhost:8501](http://localhost:8501).