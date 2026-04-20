import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# Page configuration
st.set_page_config(
    page_title="Obesity Level Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .bmi-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2E86AB;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.1rem;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    try:
        df = pd.read_csv("ObesityDataSet_raw_and_data_sinthetic.csv")
        return df
    except FileNotFoundError:
        st.error("❌ Dataset file not found! Please ensure 'ObesityDataSet_raw_and_data_sinthetic.csv' is in the same directory.")
        return None

@st.cache_resource
def train_model():
    """Train and cache the XGBoost model"""
    df = load_data()
    if df is None:
        return None, None, None, None, None
    
    # Preprocess data
    data = df.copy()
    categorical_cols = data.select_dtypes(include="object").columns
    
    label_encoders = {}
    for col in categorical_cols:
        if col != "NObeyesdad":
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            label_encoders[col] = le
    
    target_encoder = LabelEncoder()
    data["NObeyesdad"] = target_encoder.fit_transform(data["NObeyesdad"])
    
    X = data.drop("NObeyesdad", axis=1)
    y = data["NObeyesdad"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = XGBClassifier(
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_estimators=100
    )
    model.fit(X_train, y_train)
    
    # Calculate accuracy
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    return model, scaler, label_encoders, target_encoder, (train_accuracy, test_accuracy)

def get_obesity_info(prediction):
    """Get information about the predicted obesity level"""
    info = {
        "Insufficient_Weight": {
            "color": "#FFB6C1",
            "description": "BMI < 18.5 - Underweight",
            "recommendation": "Consider consulting a nutritionist for healthy weight gain."
        },
        "Normal_Weight": {
            "color": "#90EE90",
            "description": "BMI 18.5-24.9 - Healthy weight",
            "recommendation": "Maintain your current healthy lifestyle!"
        },
        "Overweight_Level_I": {
            "color": "#FFD700",
            "description": "BMI 25-26.9 - Slight overweight",
            "recommendation": "Consider increasing physical activity and monitoring diet."
        },
        "Overweight_Level_II": {
            "color": "#FFA500",
            "description": "BMI 27-29.9 - Overweight",
            "recommendation": "Focus on regular exercise and balanced nutrition."
        },
        "Obesity_Type_I": {
            "color": "#FF6347",
            "description": "BMI 30-34.9 - Obesity Class I",
            "recommendation": "Consult healthcare provider for personalized weight management plan."
        },
        "Obesity_Type_II": {
            "color": "#DC143C",
            "description": "BMI 35-39.9 - Obesity Class II",
            "recommendation": "Seek professional medical advice for comprehensive weight management."
        },
        "Obesity_Type_III": {
            "color": "#8B0000",
            "description": "BMI ≥ 40 - Obesity Class III (Severe)",
            "recommendation": "Immediate medical consultation recommended for specialized care."
        }
    }
    return info.get(prediction, {"color": "#808080", "description": "Unknown", "recommendation": ""})

def main():
    # Header
    st.markdown('<h1 class="main-header">🏥 Obesity Level Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict obesity levels based on lifestyle, dietary habits, and demographics</p>', unsafe_allow_html=True)
    
    # Load data and train model
    with st.spinner("🔄 Loading model..."):
        model, scaler, label_encoders, target_encoder, accuracies = train_model()
    
    if model is None:
        st.stop()
    
    # Display model accuracy
    col1, col2 = st.columns(2)
    with col1:
        st.metric("📊 Training Accuracy", f"{accuracies[0]:.1%}")
    with col2:
        st.metric("📊 Test Accuracy", f"{accuracies[1]:.1%}")
    
    st.divider()
    
    # Create input form
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Input Information")
        
        # Demographics section
        st.subheader("👤 Demographics")
        demo_col1, demo_col2 = st.columns(2)
        with demo_col1:
            age = st.slider("Age (years)", 14, 61, 25, 1)
            gender = st.selectbox("Gender", ["Male", "Female"])
        with demo_col2:
            height = st.slider("Height (meters)", 1.45, 1.98, 1.70, 0.01)
            weight = st.slider("Weight (kg)", 39.0, 173.0, 70.0, 0.5)
        
        # Calculate and display BMI
        bmi = weight / (height ** 2)
        bmi_category = ""
        if bmi < 18.5:
            bmi_category = "Underweight"
        elif bmi < 25:
            bmi_category = "Normal"
        elif bmi < 30:
            bmi_category = "Overweight"
        else:
            bmi_category = "Obese"
        
        st.markdown(f"""
        <div class="bmi-box">
            <h4>📏 BMI Calculation</h4>
            <p><strong>BMI:</strong> {bmi:.2f} - <strong>Category:</strong> {bmi_category}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Lifestyle section
        st.subheader("🏃 Lifestyle")
        lifestyle_col1, lifestyle_col2 = st.columns(2)
        with lifestyle_col1:
            faf = st.slider("Physical Activity Frequency (FAF)", 0.0, 3.0, 1.0, 0.1,
                          help="How often do you engage in physical activity? (0=Never, 3=Always)")
            tue = st.slider("Technology Usage (TUE)", 0.0, 2.0, 1.0, 0.1,
                          help="Time spent using technology devices (0=None, 2=High)")
            mtrans = st.selectbox("Transportation Mode", 
                                ["Walking", "Bike", "Motorbike", "Automobile", "Public_Transportation"],
                                help="Primary mode of transportation")
        with lifestyle_col2:
            calc = st.selectbox("Alcohol Consumption (CALC)", 
                              ["no", "Sometimes", "Frequently", "Always"],
                              help="Frequency of alcohol consumption")
            caec = st.selectbox("Food Between Meals (CAEC)", 
                              ["no", "Sometimes", "Frequently", "Always"],
                              help="Do you eat food between meals?")
        
        # Eating habits section
        st.subheader("🍎 Eating Habits")
        eating_col1, eating_col2 = st.columns(2)
        with eating_col1:
            favc = st.radio("Frequent High Caloric Food (FAVC)", 
                          ["yes", "no"],
                          help="Do you frequently eat high caloric food?")
            fcvc = st.slider("Fruit Consumption (FCVC)", 1.0, 3.0, 2.0, 0.1,
                           help="Frequency of fruit consumption (1=Never, 3=Always)")
            ncp = st.slider("Number of Main Meals (NCP)", 1.0, 4.0, 3.0, 1.0,
                          help="Number of main meals per day")
        with eating_col2:
            scc = st.radio("Calorie Monitoring (SCC)", 
                         ["yes", "no"],
                         help="Do you monitor calories in your food?")
            ch2o = st.slider("Water Consumption (CH2O)", 1.0, 3.0, 2.0, 0.1,
                           help="Daily water consumption (1=Less than 1L, 3=More than 2L)")
        
        # Health section
        st.subheader("🏥 Health Information")
        health_col1, health_col2 = st.columns(2)
        with health_col1:
            family_history = st.radio("Family History with Overweight", 
                                    ["yes", "no"],
                                    help="Family history of overweight/obesity")
        with health_col2:
            smoke = st.radio("Smoking Status", 
                           ["yes", "no"],
                           help="Do you smoke?")
    
    with col2:
        st.header("🔮 Prediction Results")
        
        # Prediction button
        if st.button("🚀 Predict Obesity Level", type="primary", use_container_width=True):
            # Prepare input data
            input_data = {
                'Age': age,
                'Gender': gender,
                'Height': height,
                'Weight': weight,
                'CALC': calc,
                'FAVC': favc,
                'FCVC': fcvc,
                'NCP': ncp,
                'SCC': scc,
                'SMOKE': smoke,
                'CH2O': ch2o,
                'family_history_with_overweight': family_history,
                'FAF': faf,
                'TUE': tue,
                'CAEC': caec,
                'MTRANS': mtrans
            }
            
            # Create DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Encode categorical variables
            encoded_data = input_df.copy()
            for col in label_encoders.keys():
                if col in encoded_data.columns:
                    # Handle unseen categories
                    try:
                        encoded_data[col] = label_encoders[col].transform(encoded_data[col])
                    except ValueError:
                        # If category not seen during training, use most common
                        encoded_data[col] = 0
            
            # Scale the data
            X_input = encoded_data.values
            X_input_scaled = scaler.transform(X_input)
            
            # Make prediction
            prediction_encoded = model.predict(X_input_scaled)[0]
            probabilities = model.predict_proba(X_input_scaled)[0]
            
            # Decode prediction
            prediction = target_encoder.inverse_transform([prediction_encoded])[0]
            
            # Get obesity info
            info = get_obesity_info(prediction)
            
            # Display prediction
            st.markdown(f"""
            <div class="prediction-box">
                <h2>Prediction Result</h2>
                <h1 style="font-size: 2.5rem; margin: 1rem 0;">{prediction.replace('_', ' ')}</h1>
                <p style="font-size: 1.2rem; margin-top: 0.5rem;">Confidence: {max(probabilities):.1%}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display description
            st.info(f"📋 {info['description']}")
            
            # Display recommendation
            st.success(f"💡 {info['recommendation']}")
            
            # Display probability distribution
            st.subheader("📊 Probability Distribution")
            classes = target_encoder.classes_
            prob_df = pd.DataFrame({
                'Obesity Level': [c.replace('_', ' ') for c in classes],
                'Probability': probabilities
            }).sort_values('Probability', ascending=True)
            
            # Create horizontal bar chart
            fig = px.bar(
                prob_df,
                x='Probability',
                y='Obesity Level',
                orientation='h',
                color='Probability',
                color_continuous_scale='RdYlGn_r',
                text='Probability',
                labels={'Probability': 'Probability', 'Obesity Level': 'Obesity Level'}
            )
            fig.update_traces(texttemplate='%{text:.1%}', textposition='outside')
            fig.update_layout(
                height=400,
                showlegend=False,
                xaxis_title="Probability",
                yaxis_title="",
                xaxis=dict(range=[0, 1])
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Store prediction in session state
            st.session_state['prediction'] = prediction
            st.session_state['probabilities'] = probabilities
            st.session_state['bmi'] = bmi
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>⚠️ <strong>Disclaimer:</strong> This tool is for educational and informational purposes only. 
        It is not a substitute for professional medical advice, diagnosis, or treatment. 
        Always consult with a healthcare provider for personalized health guidance.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

