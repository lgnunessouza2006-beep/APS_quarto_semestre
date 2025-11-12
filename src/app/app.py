import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
from datetime import datetime
from preditor import PredictorQueimadas


def criar_mapa_sensorial(resultados):
    """
    Cria um mapa sensorial com cores baseadas no risco.
    
    Args:
        resultados: DataFrame com predições e coordenadas
    """
    
    # Criar mapa centrado na Amazônia
    mapa = folium.Map(
        location=[-4.0, -60.0],
        zoom_start=5,
        tiles="CartoDB dark_matter"
    )
    
    # Mapear cores por categoria
    cores_mapa = {
        'Baixo': 'green',
        'Médio': 'orange',
        'Alto': 'red'
    }
    
    # Adicionar marker para cada município
    for idx, row in resultados.iterrows():
        lat = row['latitude']
        lon = row['longitude']
        categoria = row['categoria']
        cor = cores_mapa.get(categoria, 'gray')
        
        # Criar popup com informações
        popup_text = f"""
        <b>{row['municipio_nome']}</b><br>
        Categoria: <b>{categoria}</b><br>
        Confiança: {row['confianca']:.1%}<br>
        Risco Fogo: {row['risco_fogo']:.2f}<br>
        Dias sem Chuva: {row['dias_sem_chuva']:.1f}<br>
        Precipitação: {row['precipitacao']:.2f}
        """
        
        if pd.isna(lat) or pd.isna(lon):
            print(row) 

        # Adicionar círculo colorido (maior que marker padrão)
        folium.CircleMarker(
            location=[lat, lon],
            radius=8,
            popup=folium.Popup(popup_text, max_width=300),
            color=cor,
            fill=True,
            fillColor=cor,
            fillOpacity=0.7,
            weight=2,
            opacity=0.8
        ).add_to(mapa)
    
    return mapa


# Inicializar preditor (cache para não recarregar toda vez)
@st.cache_resource
def load_predictor():
    return PredictorQueimadas(
        caminho_modelo='modelo_RF.jkl',
        caminho_dados='CSV_criados/consolidado_final_com_agregacao_e_features.csv'
    )


# Configuração da página
st.set_page_config(
    page_title="Predição de Queimadas na Amazônia",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 Predição de Risco de Queimadas na Amazônia")

predictor = load_predictor()

# Seleção de data e municípios
st.subheader("Configurações da Predição")

# Layout ajustado: esquerda (municipios), direita (data)
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 🏘️ Municípios")

    if 'municipios_selecionados' not in st.session_state:
        st.session_state['municipios_selecionados'] = []

    municipios_selecionados = st.multiselect(
        "Selecione os municípios",
        options=list(predictor.municipios.values()),
        default=st.session_state['municipios_selecionados'],
        label_visibility="collapsed",
        key="multiselect_municipios"
    )

    st.session_state['municipios_selecionados'] = municipios_selecionados

    # callback que executa antes do rerun e atualiza o estado do widget
    def selecionar_todos():
        todos = list(predictor.municipios.values())
        st.session_state['multiselect_municipios'] = todos
        st.session_state['municipios_selecionados'] = todos

    st.button("✅ Selecionar Todos os Municípios", on_click=selecionar_todos)


with col2:
    st.markdown("### 📅 Data")
    data_pred = st.date_input(
        "Selecione a data para predição",
        label_visibility="collapsed"
    )

# Converter nomes para códigos
municipios_codigos = [cod for cod, nome in predictor.municipios.items() 
                      if nome in st.session_state.municipios_selecionados]

# Botão de predição (ÚNICO)
if st.button("🚀 Fazer Predição", width='stretch', type="primary"):
    if not municipios_codigos:
        st.error("❌ Selecione pelo menos um município!")
    else:
        with st.spinner("Fazendo predições... ⏳"):
            data_pred_datetime = datetime(data_pred.year, data_pred.month, data_pred.day)
            st.session_state.resultados = predictor.prever_multiplos_municipios(data_pred_datetime, municipios_codigos)
            st.session_state.data_pred_realizada = data_pred
        st.rerun()

# Mostrar resultados se existirem
if 'resultados' in st.session_state and not st.session_state.resultados.empty:
    st.success("✓ Predições concluídas!")
    resultados = st.session_state.resultados
    
    if not resultados.empty:
        # Criar abas: Mapa, Tabela e Estatísticas
        tab1, tab2, tab3 = st.tabs(["🗺️ Mapa Sensorial", "📊 Tabela de Dados", "📈 Estatísticas"])
        
        with tab1:
            st.subheader("Mapa de Risco de Queimadas")
            mapa = criar_mapa_sensorial(resultados)
            st_folium(mapa, width=1200, height=600)
            
            # Legenda
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("🟢 **Baixo Risco** - Condições favoráveis")
            with col2:
                st.markdown("🟠 **Médio Risco** - Atenção necessária")
            with col3:
                st.markdown("🔴 **Alto Risco** - Perigo iminente")
        
        with tab2:
            st.subheader("Detalhes das Predições")
            
            # Filtrar colunas importantes
            df_display = resultados[['municipio_nome', 'categoria', 'confianca', 'risco_fogo', 'dias_sem_chuva', 'precipitacao']].copy()
            
            # Formatar confiança como percentual
            df_display['confianca'] = df_display['confianca'].apply(lambda x: f"{x:.1%}")
            
            st.dataframe(
                df_display,
                width='stretch',
                hide_index=True
            )
            
            # Opção de download
            csv = df_display.to_csv(index=False)
            st.download_button(
                label="📥 Baixar dados como CSV",
                data=csv,
                file_name=f"predicoes_{st.session_state.data_pred_realizada}.csv",
                mime="text/csv"
            )
        
        with tab3:
            st.subheader("Estatísticas da Predição")
            
            # Métricas principais
            col1, col2, col3 = st.columns(3)
            
            baixos = (resultados['categoria'] == 'Baixo').sum()
            medios = (resultados['categoria'] == 'Médio').sum()
            altos = (resultados['categoria'] == 'Alto').sum()
            
            with col1:
                st.metric(
                    "🟢 Baixo Risco",
                    f"{baixos}",
                    f"{baixos/len(resultados)*100:.1f}%"
                )
            with col2:
                st.metric(
                    "🟠 Médio Risco",
                    f"{medios}",
                    f"{medios/len(resultados)*100:.1f}%"
                )
            with col3:
                st.metric(
                    "🔴 Alto Risco",
                    f"{altos}",
                    f"{altos/len(resultados)*100:.1f}%"
                )
            
            # Gráfico de confiança média por categoria
            st.markdown("---")
            st.markdown("### Confiança Média por Categoria")
            
            confianca_por_categoria = resultados.groupby('categoria')['confianca'].mean().sort_values(ascending=False)
            st.bar_chart(confianca_por_categoria)
            
            # Tabela de estatísticas
            st.markdown("---")
            st.markdown("### Dados Meteorológicos Médios")
            
            stats = pd.DataFrame({
                'Categoria': resultados['categoria'].unique(),
                'Risco Fogo Médio': [resultados[resultados['categoria'] == cat]['risco_fogo'].mean() for cat in resultados['categoria'].unique()],
                'Dias sem Chuva Médio': [resultados[resultados['categoria'] == cat]['dias_sem_chuva'].mean() for cat in resultados['categoria'].unique()],
                'Precipitação Média': [resultados[resultados['categoria'] == cat]['precipitacao'].mean() for cat in resultados['categoria'].unique()],
            })
            
            st.dataframe(stats, width='stretch', hide_index=True)
    
    else:
        st.error("❌ Nenhuma predição foi feita. Tente novamente.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray;'>
        <small>Sistema de Predição de Queimadas na Amazônia | Modelo: RandomForest | Atualizado: 2025</small>
    </div>
""", unsafe_allow_html=True)