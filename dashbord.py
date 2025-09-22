import streamlit as st
import xgboost as xgb
import requests
import plotly.express as px
import shap
import pandas as pd
import numpy as np
import plotly.graph_objects as go 
import joblib
import matplotlib.pyplot as plt
from PIL import Image



# URL de l'API (à changer pour l'URL de déploiement)
#API_URL = "http://127.0.0.1:5000/predict"
API_URL = "https://api-14sd.onrender.com/predict"


#--------------------------------
## Logo dans la sidebar
#--------------------------------
@st.cache_data
def load_logo():
    try:
        image = Image.open('logo.png')
        return image
    except FileNotFoundError:
        return None

logo = load_logo()
if logo:
    st.sidebar.image(logo, use_container_width=True)

# Charger le modèle et les colonnes encodées
# ----------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    columns = joblib.load("columns.joblib")  # Colonnes après get_dummies
    return model, columns

model, model_columns = load_model()


# ----------------------------------
# Générer la feature importance globale
# -----------------------------------

@st.cache_resource
def compute_global_shap_values(_model, _data_sample):
    explainer = shap.Explainer(_model)
    shap_values = explainer(_data_sample)
    return explainer, shap_values


# ----------------------------
# Fonction : Cadrant (compteur visuel)
# ----------------------------
def plot_gauge_chart(score):
    fig = go.Figure(go.Indicator(
        domain={'x': [0, 1], 'y': [0, 1]},
        value=score,
        mode="gauge+number",
        title={'text': "Probabilité de défaut", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [None, 1]},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 0.3], 'color': 'green'},
                {'range': [0.3, 0.7], 'color': 'yellow'},
                {'range': [0.7, 1], 'color': 'red'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': score
            }}))

    fig.update_layout(font={'color': "black", 'family': "Arial"},
                      paper_bgcolor='rgba(255,255,255,1)',
                      plot_bgcolor='rgba(255,255,255,1)',
                      margin=dict(l=20, r=20, t=80, b=20))
    
    return fig


# ----------------------------
# Interface utilisateur
# ----------------------------
st.title(" Dashboard de Prédiction")
st.write("Entrez un identifiant client pour estimer la probabilité de défaut.")

# Charger les données clients
df_clients = pd.read_csv("./data/data_cleaned.csv")
client_ids = df_clients["SK_ID_CURR"].tolist()
client_id = st.selectbox("Sélectionnez un client :", client_ids)

# On prend un échantillon de données pour ne pas surcharger SHAP
global_sample = df_clients.drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")
global_sample_encoded = pd.get_dummies(global_sample)
global_sample_encoded = global_sample_encoded.reindex(columns=model_columns, fill_value=0)

explainer, global_shap_values = compute_global_shap_values(_model=model, _data_sample =global_sample_encoded.sample(100))

# ----------------------------
# Préparer les données du client
# ----------------------------
client_data = df_clients[df_clients["SK_ID_CURR"] == client_id]
X_client = client_data.drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")

# Affichage des features du client
st.subheader(" Informations du client sélectionné")
st.dataframe(client_data.drop(columns=["TARGET"], errors="ignore"))

# Encodage
client_data_dict = X_client.iloc[0].to_dict()

# ----------------------------
# Prédiction via l'API
# ----------------------------
st.subheader("Résultat de la prédiction :")

# Ajout d'un bouton pour déclencher l'appel API
if st.button("Prédire le score"):
    try:
        # Envoyer les données au format JSON
        response = requests.post(API_URL, json={'client_data': client_data_dict})

        # Vérifier le statut de la réponse
        if response.status_code == 200:
            result = response.json()
            proba = result['score']
            st.metric(label="Probabilité de défaut", value=f"{proba:.2%}")
            
            # Afficher le graphique
            fig = plot_gauge_chart(proba)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(f"Erreur de l'API : {response.status_code} - {response.text}")
            
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur de connexion à l'API : {e}")

