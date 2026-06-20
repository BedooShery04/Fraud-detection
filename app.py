import findspark
findspark.init()

import builtins
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.classification import LogisticRegressionModel, RandomForestClassificationModel, GBTClassificationModel
from pyspark.ml.feature import VectorAssembler, StandardScalerModel
from pyspark.sql import Row

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS
# ============================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .fraud-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    .legit-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .review-card {
        background: linear-gradient(135deg, #ffd93d 0%, #ff8c00 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .risk-high {
        background-color: #ff6b6b;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffd93d;
        color: #333;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        font-weight: bold;
    }
    .risk-low {
        background-color: #6bcf7f;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
        font-weight: bold;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# SPARK SESSION
# ============================================
@st.cache_resource
def init_spark():
    python_exec = sys.executable
    os.environ['PYSPARK_PYTHON'] = python_exec
    os.environ['PYSPARK_DRIVER_PYTHON'] = python_exec
    
    spark = SparkSession.builder \
        .appName("FraudDetectionApp") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "2g") \
        .config("spark.driver.maxResultSize", "2g") \
        .config("spark.python.worker.reuse", "true") \
        .config("spark.python.worker.memory", "512m") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "false") \
        .config("spark.python.profile", "false") \
        .master("local[1]") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    return spark

# ============================================
# MODEL LOADING
# ============================================
@st.cache_resource
def load_models():
    """Load all trained models and preprocessing components"""
    spark = init_spark()
    models = {}
    model_info = None
    config = None
    merchants = []
    assembler = None
    scaler = None
    load_errors = []
    
    if not os.path.exists("models"):
        load_errors.append("'models' folder not found!")
        return models, model_info, config, merchants, assembler, scaler, load_errors
    
    # Load model info
    if os.path.exists("models/model_info.json"):
        try:
            with open("models/model_info.json", "r") as f:
                model_info = json.load(f)
        except Exception as e:
            load_errors.append(f"model_info.json: {str(e)[:100]}")
    
    # Load preprocessing config
    if os.path.exists("models/preprocessing_config.json"):
        try:
            with open("models/preprocessing_config.json", "r") as f:
                config = json.load(f)
        except Exception as e:
            load_errors.append(f"preprocessing_config: {str(e)[:100]}")
    
    # Load merchant categories
    if os.path.exists("models/merchant_categories.json"):
        try:
            with open("models/merchant_categories.json", "r") as f:
                merchants = json.load(f)
        except Exception as e:
            load_errors.append(f"merchant_categories: {str(e)[:100]}")
    
    # Load models
    model_paths = {
        "Logistic Regression": ("models/logistic_regression", LogisticRegressionModel),
        "Random Forest": ("models/random_forest", RandomForestClassificationModel),
        "Gradient Boosted Trees": ("models/gradient_boosted_trees", GBTClassificationModel),
    }
    
    for name, (path, model_class) in model_paths.items():
        if os.path.exists(path):
            try:
                models[name] = model_class.load(path)
            except Exception as e:
                error_msg = str(e)
                if "treeID" in error_msg or "UNRESOLVED_COLUMN" in error_msg:
                    load_errors.append(f"{name}: Tree model compatibility issue")
                else:
                    load_errors.append(f"{name}: {error_msg[:100]}")
        else:
            load_errors.append(f"Model not found: {path}")
    
    # Load assembler
    if os.path.exists("models/assembler"):
        try:
            assembler = VectorAssembler.load("models/assembler")
        except Exception as e:
            load_errors.append(f"Assembler: {str(e)[:100]}")
    else:
        load_errors.append("Assembler not found")
    
    # Load scaler
    if os.path.exists("models/scaler"):
        try:
            scaler = StandardScalerModel.load("models/scaler")
        except Exception as e:
            load_errors.append(f"Scaler: {str(e)[:100]}")
    else:
        load_errors.append("Scaler not found")
    
    return models, model_info, config, merchants, assembler, scaler, load_errors

# ============================================
# PREDICTION FUNCTION
# ============================================
def predict_transaction(model, amount, merchant, hour, day_of_week,
                       customer_fraud_rate=0.02, merchant_fraud_rate=None,
                       customer_txn_count=10, customer_fraud_count=0,
                       merchant_volatility=0.01, assembler=None, scaler=None, 
                       config=None, debug=False):
    
    merchant_risk = {
        "electronics": 0.03, "travel": 0.04, "entertainment": 0.025,
        "clothing": 0.02, "grocery": 0.008, "restaurant": 0.01,
        "home": 0.015, "health": 0.012, "automotive": 0.02,
        "jewelry": 0.05, "other": 0.015
    }
    
    if merchant_fraud_rate is None:
        merchant_fraud_rate = merchant_risk.get(merchant.lower(), 0.015)
    
    spark = init_spark()
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
    
    try:
        df = spark.createDataFrame([Row(
            amount=float(amount),
            hour=float(hour),
            day_of_week=float(day_of_week),
            customer_fraud_rate=float(customer_fraud_rate),
            merchant_fraud_rate=float(merchant_fraud_rate),
            customer_transaction_count=float(customer_txn_count),
            customer_fraud_count=float(customer_fraud_count),
            merchant_fraud_volatility=float(merchant_volatility)
        )])
        
        if debug:
            st.write("**Input features:**")
            for col_name in df.columns:
                st.write(f"  {col_name}: {df.first()[col_name]}")
        
        # Apply assembler
        if assembler is not None:
            try:
                df = assembler.transform(df)
                if debug:
                    st.success("✓ Assembler applied")
            except Exception as e:
                if debug:
                    st.error(f"Assembler error: {str(e)[:200]}")
                return 0, 0.0
            
            # Apply scaler
            if scaler is not None:
                try:
                    df = scaler.transform(df)
                    if debug:
                        st.success("✓ Scaler applied")
                except Exception as e:
                    if debug:
                        st.warning(f"Scaler error: {str(e)[:100]}")
        
        # Rename features_scaled to features (what model expects)
        if 'features_scaled' in df.columns:
            df = df.withColumnRenamed('features_scaled', 'features')
            if debug:
                st.success("Renamed 'features_scaled' to 'features'")
        elif 'features' not in df.columns:
            if debug:
                st.error("Neither 'features_scaled' nor 'features' found")
                st.write("Available columns:", df.columns)
            return 0, 0.0
        
        if 'features' not in df.columns:
            if debug:
                st.error("'features' column not found")
            return 0, 0.0
        
        if debug:
            features_val = df.select("features").first()[0]
            st.write(f"Features type: {type(features_val)}")
            if hasattr(features_val, 'toArray'):
                st.write(f"Features array: {features_val.toArray()}")
        
        # Predict
        result = model.transform(df)
        
        if debug:
            st.success("Model transform successful")
            if "rawPrediction" in result.columns:
                raw = result.select("rawPrediction").first()[0]
                if hasattr(raw, 'toArray'):
                    st.write(f"Raw scores: [Legit: {raw.toArray()[0]:.4f}, Fraud: {raw.toArray()[1]:.4f}]")
        
        if "prediction" not in result.columns:
            if debug:
                st.error("'prediction' column missing")
            return 0, 0.0
        
        # Extract prediction
        try:
            result_row = result.select("prediction").first()
            if result_row is None:
                if debug:
                    st.error("Empty prediction result")
                return 0, 0.0
            prediction = int(result_row[0])
            if debug:
                st.write(f"**Prediction: {prediction}**")
        except Exception as e:
            if debug:
                st.error(f"Failed to extract prediction: {str(e)[:150]}")
            return 0, 0.0
        
        # Extract probability
        probability = 0.5
        
        if "probability" in result.columns:
            try:
                prob_result = result.select("probability").first()
                if prob_result is not None:
                    prob_vector = prob_result[0]
                    
                    if hasattr(prob_vector, 'toArray'):
                        prob_array = prob_vector.toArray()
                        if len(prob_array) >= 2:
                            probability = float(prob_array[1])
                        elif len(prob_array) == 1:
                            probability = float(prob_array[0])
                    elif hasattr(prob_vector, '__getitem__'):
                        if len(prob_vector) >= 2:
                            probability = float(prob_vector[1])
                        elif len(prob_vector) == 1:
                            probability = float(prob_vector[0])
                    else:
                        probability = float(prob_vector)
                    
                    if debug:
                        st.write(f"**Fraud probability: {probability:.4f} ({probability:.1%})**")
            except Exception as e:
                if debug:
                    st.write(f"Could not extract probability: {str(e)[:100]}")
        
        if debug:
            if prediction == 1 and probability > 0.7:
                st.error(f"HIGH RISK: Fraud probability {probability:.1%}")
            elif prediction == 1:
                st.warning(f"SUSPICIOUS: Fraud probability {probability:.1%}")
            else:
                st.success(f"LEGITIMATE: Safe probability {1-probability:.1%}")
        
        return prediction, probability
    
    except Exception as e:
        if debug:
            st.error(f"Prediction failed: {str(e)[:150]}")
            import traceback
            st.code(traceback.format_exc())
        return 0, 0.0

# ============================================
# ENSEMBLE PREDICTION FUNCTION (WITH ADJUSTED THRESHOLDS)
# ============================================
def ensemble_predict(models, amount, merchant, hour, day_of_week,
                    customer_fraud_rate=0.02, customer_txn_count=10,
                    customer_fraud_count=0, merchant_volatility=0.01,
                    assembler=None, scaler=None, config=None, debug=False):
    if len(models) < 3:
        st.warning("Ensemble requires all 3 models. Falling back to single model.")
        model = list(models.values())[0]
        pred, prob = predict_transaction(
            model, amount, merchant, hour, day_of_week,
            customer_fraud_rate=customer_fraud_rate,
            customer_txn_count=customer_txn_count,
            customer_fraud_count=customer_fraud_count,
            merchant_volatility=merchant_volatility,
            assembler=assembler, scaler=scaler, config=config, debug=debug
        )
        return pred, prob, {"action": "SINGLE_MODEL", "votes": 0}
    
    predictions = {}
    probabilities = {}
    fraud_votes = 0
    total_models = 0
    
    # Custom thresholds per model (LR gets higher threshold to reduce false positives)
    thresholds = {
        "Logistic Regression": 0.7,
        "Random Forest": 0.5,
        "Gradient Boosted Trees": 0.5
    }
    
    if debug:
        st.subheader("🔬 Ensemble Voting Process")
        st.write("**Custom Thresholds:**")
        for model_name, threshold in thresholds.items():
            st.write(f"  • {model_name}: fraud probability ≥ {threshold:.0%}")
        st.write("")
    
    for model_name, model in models.items():
        try:
            pred, prob = predict_transaction(
                model, amount, merchant, hour, day_of_week,
                customer_fraud_rate=customer_fraud_rate,
                customer_txn_count=customer_txn_count,
                customer_fraud_count=customer_fraud_count,
                merchant_volatility=merchant_volatility,
                assembler=assembler, scaler=scaler, config=config, debug=False
            )
            
            probabilities[model_name] = prob
            total_models += 1
            
            # Apply custom threshold
            threshold = thresholds.get(model_name, 0.5)
            
            if prob >= threshold:
                predictions[model_name] = 1
                fraud_votes += 1
            else:
                predictions[model_name] = 0
            
            if debug:
                vote_icon = "FRAUD" if predictions[model_name] == 1 else "LEGIT"
                threshold_info = f"(threshold: {threshold:.0%})"
                st.write(f"  {model_name}: {vote_icon} - {prob:.1%} {threshold_info}")
        
        except Exception as e:
            if debug:
                st.warning(f"  {model_name}: Failed - {str(e)[:100]}")
    
    if total_models == 0:
        return 0, 0.0, {"action": "ERROR", "votes": 0}
    
    # Ensemble logic
    if fraud_votes >= 2:
        action = "AUTOMATIC BLOCK"
        action_code = "BLOCK"
        final_prediction = 1
    elif fraud_votes == 1:
        action = "MANUAL REVIEW REQUIRED"
        action_code = "REVIEW"
        final_prediction = 1
    else:
        action = "APPROVE"
        action_code = "APPROVE"
        final_prediction = 0
    
    avg_fraud_prob = np.mean([p for p in probabilities.values()]) if probabilities else 0.5
    
    result = {
        "action": action_code,
        "action_display": action,
        "fraud_votes": fraud_votes,
        "total_votes": total_models,
        "predictions": predictions,
        "probabilities": probabilities,
        "avg_fraud_probability": avg_fraud_prob,
        "thresholds": thresholds
    }
    
    if debug:
        st.subheader("Ensemble Result")
        st.write(f"**Fraud Votes:** {fraud_votes}/{total_models}")
        st.write(f"**Action:** {action}")
        st.write(f"**Avg Fraud Probability:** {avg_fraud_prob:.1%}")
    
    return final_prediction, avg_fraud_prob, result

# ============================================
# DATA LOADING FOR EDA
# ============================================
@st.cache_data
def load_eda_data(limit=50000):
    """Load data for exploratory analysis"""
    spark = init_spark()
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
    
    parquet_path = "processed_fraud_data_balanced.parquet"
    
    if os.path.exists(parquet_path):
        try:
            df = spark.read.parquet(parquet_path)
            
            # Drop vector columns before converting to pandas
            vector_columns = [c for c in df.columns if 'features' in c.lower() or 'vector' in c.lower()]
            if vector_columns:
                df = df.drop(*vector_columns)
            
            pdf = df.limit(limit).toPandas()
            return pdf
        except Exception as e:
            st.error(f"Could not load parquet: {e}")
            return pd.DataFrame()
    else:
        return pd.DataFrame()

# ============================================
# RISK ASSESSMENT
# ============================================
def assess_risk(amount, merchant, hour, customer_fraud_count, prediction, probability):
    """Calculate risk factors"""
    risk_factors = []
    
    if amount > 5000:
        risk_factors.append(("Exceptionally high amount (>$5000)", "high"))
    elif amount > 2000:
        risk_factors.append(("Very high amount (>$2000)", "high"))
    elif amount > 1000:
        risk_factors.append(("High amount (>$1000)", "medium"))
    
    high_risk_merchants = ["electronics", "travel", "jewelry"]
    if merchant.lower() in high_risk_merchants:
        risk_factors.append(("High-risk merchant category", "high"))
    
    if hour < 6 or hour > 22:
        risk_factors.append(("Unusual transaction time", "medium"))
    
    if customer_fraud_count > 0:
        risk_factors.append((f"Customer has {customer_fraud_count} previous frauds", "high"))
    
    if prediction == 1 and probability > 0.7:
        risk_factors.append(("High model confidence in fraud", "high"))
    
    return risk_factors

# ============================================
# SINGLE PREDICTION PAGE (WITH ENSEMBLE)
# ============================================
def single_prediction_page(models, model_info, merchants, config, assembler, scaler):
    st.header("Real-time Fraud Prediction")
    
    if not models:
        st.error("No models available. Check the System Status in the sidebar.")
        return
    
    # Prediction mode selection
    prediction_mode = st.radio(
        "Prediction Mode",
        ["Ensemble (Recommended)", "Single Model"],
        horizontal=True,
        help="Ensemble uses all 3 models with voting logic. Single model lets you pick one."
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Transaction Details")
        amount = st.number_input("Transaction Amount ($)", min_value=0.01, value=150.00, step=25.0)
        
        default_merchants = ["electronics", "clothing", "grocery", "travel", "entertainment", 
                             "restaurant", "home", "health", "automotive", "jewelry", "other"]
        merchant_options = merchants if merchants else default_merchants
        merchant = st.selectbox("Merchant Category", merchant_options)
        
        date = st.date_input("Transaction Date", datetime.now())
        time = st.time_input("Transaction Time", datetime.now().time())
        
        hour = time.hour
        day_of_week = date.weekday() + 1
    
    with col2:
        if prediction_mode == "Single Model":
            st.subheader("Model Selection")
            model_names = list(models.keys())
            selected_model_name = st.selectbox("Select Model", model_names)
            selected_model = models[selected_model_name]
            
            if model_info and model_info.get('metrics'):
                metrics = model_info['metrics'].get(selected_model_name, {})
                if metrics:
                    st.metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")
                    st.metric("AUC-ROC", f"{metrics.get('AUC-ROC', 0):.3f}")
        else:
            # Show all model metrics
            if model_info and model_info.get('metrics'):
                with st.expander("Individual Model Performance"):
                    metrics_df = pd.DataFrame(model_info['metrics']).T.round(3)
                    st.dataframe(metrics_df)
        
        with st.expander("Customer History (Optional)"):
            customer_fraud_rate = st.slider("Historical Fraud Rate", 0.0, 0.5, 0.02, 0.005)
            customer_txn_count = st.number_input("Total Transactions", 1, 1000, 10)
            customer_fraud_count = st.number_input("Previous Fraud Count", 0, 100, 0)
            merchant_volatility = st.slider("Merchant Volatility", 0.0, 0.5, 0.01, 0.01)
    
    col1, col2 = st.columns(2)
    with col1:
        predict_btn = st.button("Predict", use_container_width=True)
    with col2:
        debug_mode = st.checkbox("Debug Mode", value=False)
    
    if predict_btn:
        with st.spinner("Processing prediction..."):
            
            if prediction_mode == "Ensemble (Recommended)":
                # Ensemble prediction
                with st.status("Running ensemble prediction on all 3 models...", expanded=debug_mode) as status:
                    prediction, probability, ensemble_result = ensemble_predict(
                        models, amount, merchant, hour, day_of_week,
                        customer_fraud_rate=customer_fraud_rate,
                        customer_txn_count=customer_txn_count,
                        customer_fraud_count=customer_fraud_count,
                        merchant_volatility=merchant_volatility,
                        assembler=assembler,
                        scaler=scaler,
                        config=config,
                        debug=debug_mode
                    )
                    status.update(label="Prediction complete!", state="complete")
                
                # Display results
                st.markdown("---")
                
                action = ensemble_result['action']
                
                if action == "BLOCK":
                    st.markdown("""
                    <div class="fraud-card" style="padding: 2rem;">
                        <h1>AUTOMATIC BLOCK</h1>
                        <h3 style="margin: 1rem 0;">Transaction Blocked - High Fraud Risk</h3>
                        <p style="font-size: 1.1rem;">Multiple models detected fraudulent patterns</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif action == "REVIEW":
                    st.markdown("""
                    <div class="review-card" style="padding: 2rem;">
                        <h1>MANUAL REVIEW REQUIRED</h1>
                        <h3 style="margin: 1rem 0;">Suspicious Transaction - Needs Review</h3>
                        <p style="font-size: 1.1rem;">One model flagged this transaction as fraudulent</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="legit-card" style="padding: 2rem;">
                        <h1>APPROVE</h1>
                        <h3 style="margin: 1rem 0;">Transaction Approved</h3>
                        <p style="font-size: 1.1rem;">All models agree this is legitimate</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show voting breakdown
                st.subheader("📊 Voting Breakdown")
                
                if ensemble_result['predictions']:
                    vote_cols = st.columns(len(ensemble_result['predictions']))
                    for idx, (model_name, vote) in enumerate(ensemble_result['predictions'].items()):
                        with vote_cols[idx]:
                            threshold = ensemble_result['thresholds'].get(model_name, 0.5)
                            if vote == 1:
                                st.error(f"**{model_name}**\nFRAUD\n≥{threshold:.0%} threshold")
                            else:
                                st.success(f"**{model_name}**\nLEGIT\n<{threshold:.0%} threshold")
                
                # Metrics row
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Fraud Votes", f"{ensemble_result['fraud_votes']}/{ensemble_result['total_votes']}")
                with col2:
                    st.metric("Avg Fraud Probability", f"{ensemble_result['avg_fraud_probability']:.1%}")
                with col3:
                    st.metric("Action", ensemble_result['action_display'])
                with col4:
                    st.metric("Models Used", len(models))
                
                # Risk assessment
                risk_factors = assess_risk(amount, merchant, hour, customer_fraud_count, prediction, probability)
                
                if risk_factors:
                    st.subheader("Risk Factors")
                    for factor, level in risk_factors:
                        st.markdown(f'<div class="risk-{level}">{factor}</div>', unsafe_allow_html=True)
                
            else:
                # Single model prediction
                selected_model = models[selected_model_name]
                prediction, probability = predict_transaction(
                    selected_model, amount, merchant, hour, day_of_week,
                    customer_fraud_rate=customer_fraud_rate,
                    customer_txn_count=customer_txn_count,
                    customer_fraud_count=customer_fraud_count,
                    merchant_volatility=merchant_volatility,
                    assembler=assembler,
                    scaler=scaler,
                    config=config,
                    debug=debug_mode
                )
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.markdown("""
                        <div class="fraud-card">
                            <h2>FRAUD DETECTED</h2>
                            <p>High Risk Transaction</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="legit-card">
                            <h2>LEGITIMATE</h2>
                            <p>Safe Transaction</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with col2:
                    st.metric("Confidence Level", f"{probability:.1%}")
                    st.metric("Model Used", selected_model_name)
                
                risk_factors = assess_risk(amount, merchant, hour, customer_fraud_count, prediction, probability)
                
                if risk_factors:
                    st.subheader("Risk Factors")
                    for factor, level in risk_factors:
                        st.markdown(f'<div class="risk-{level}">{factor}</div>', unsafe_allow_html=True)

# ============================================
# BATCH UPLOAD PAGE
# ============================================
def batch_upload_page(models, config, assembler, scaler):
    st.header("📁 Batch Transaction Analysis")
    
    if not models:
        st.error("No models available.")
        return
    
    with st.expander("CSV Format Requirements"):
        sample = pd.DataFrame({
            'customer_id': [1001, 1002, 1003],
            'transaction_id': [50001, 50002, 50003],
            'transaction_timestamp': ['2024-01-15 14:30:00', '2024-01-15 22:15:00', '2024-01-16 09:45:00'],
            'amount': [150.00, 2500.00, 45.50],
            'merchant_category': ['electronics', 'travel', 'grocery']
        })
        st.dataframe(sample)
        st.download_button("Download Sample Template", sample.to_csv(index=False), "batch_template.csv")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"Loaded {len(df)} transactions")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                if 'amount' in df.columns:
                    st.metric("Total Amount", f"${df['amount'].sum():,.2f}")
            
            st.subheader("Data Preview")
            st.dataframe(df.head())
            
            required_cols = ['amount', 'merchant_category', 'transaction_timestamp']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
                return
            
            # Batch prediction mode
            batch_mode = st.radio(
                "Batch Prediction Mode",
                ["Ensemble (Recommended)", "Single Model"],
                horizontal=True
            )
            
            if batch_mode == "Single Model":
                model_name = st.selectbox("Select Model", list(models.keys()))
                model = models[model_name]
            
            show_detailed = st.checkbox("Show detailed analysis", value=False)
            confidence_threshold = st.slider("Confidence Threshold for Alerts", 0.5, 1.0, 0.8, 0.05)
            
            if st.button("Run Batch Analysis", type="primary", use_container_width=True):
                with st.spinner(f"Processing {len(df)} transactions..."):
                    results = []
                    fraud_count = 0
                    high_confidence_frauds = 0
                    block_count = 0
                    review_count = 0
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, row in df.iterrows():
                        try:
                            timestamp = pd.to_datetime(row['transaction_timestamp'])
                            hour = timestamp.hour
                            day_of_week = timestamp.dayofweek + 1
                            merchant = str(row['merchant_category']).lower()
                            
                            if batch_mode == "Ensemble (Recommended)":
                                pred, prob, ensemble_result = ensemble_predict(
                                    models, float(row['amount']), merchant, hour, day_of_week,
                                    assembler=assembler, scaler=scaler, config=config
                                )
                                action = ensemble_result.get('action', 'UNKNOWN')
                                if action == "BLOCK":
                                    block_count += 1
                                elif action == "REVIEW":
                                    review_count += 1
                            else:
                                pred, prob = predict_transaction(
                                    model, float(row['amount']), merchant, hour, day_of_week,
                                    assembler=assembler, scaler=scaler, config=config
                                )
                                action = "BLOCK" if (pred == 1 and prob >= confidence_threshold) else ("REVIEW" if pred == 1 else "APPROVE")
                            
                            if pred == 1:
                                fraud_count += 1
                                if prob >= confidence_threshold:
                                    high_confidence_frauds += 1
                            
                            if pred == 1:
                                if prob >= 0.9:
                                    risk_level = "CRITICAL"
                                elif prob >= 0.7:
                                    risk_level = "HIGH"
                                elif prob >= 0.5:
                                    risk_level = "MEDIUM"
                                else:
                                    risk_level = "LOW"
                            else:
                                risk_level = "LEGIT"
                            
                            results.append({
                                'transaction_id': row.get('transaction_id', idx),
                                'customer_id': row.get('customer_id', 'N/A'),
                                'amount': float(row['amount']),
                                'merchant_category': merchant.title(),
                                'transaction_time': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                                'hour': hour,
                                'day_of_week': timestamp.strftime('%A'),
                                'prediction': 'FRAUD' if pred == 1 else 'LEGITIMATE',
                                'confidence': prob,
                                'risk_level': risk_level,
                                'action': action
                            })
                            
                            progress_bar.progress((idx + 1) / len(df))
                            status_text.text(f"Processed {idx + 1}/{len(df)}... | Frauds: {fraud_count} | Blocks: {block_count} | Reviews: {review_count}")
                            
                        except Exception as e:
                            st.warning(f"Error processing row {idx}: {str(e)}")
                            continue
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    results_df = pd.DataFrame(results)
                    
                    if results_df.empty:
                        st.error("No transactions were processed successfully!")
                        return
                    
                    st.markdown("---")
                    st.subheader("Batch Analysis Summary")
                    
                    col1, col2, col3, col4, col5 = st.columns(5)
                    with col1:
                        st.metric("Total Transactions", len(results_df))
                    with col2:
                        st.metric("Fraud Detected", fraud_count)
                    with col3:
                        fraud_rate = (fraud_count / len(results_df)) * 100 if len(results_df) > 0 else 0
                        st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
                    with col4:
                        st.metric("Auto Blocks", block_count)
                    with col5:
                        st.metric("For Review", review_count)
                    
                    st.subheader("Detailed Results")
                    display_df = results_df.copy()
                    display_df['amount'] = display_df['amount'].apply(lambda x: f"${x:,.2f}")
                    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
                    display_df['prediction'] = display_df['prediction'].apply(lambda x: '🚨 FRAUD' if x == 'FRAUD' else '✅ LEGITIMATE')
                    st.dataframe(display_df, use_container_width=True)
                    
                    # Download options
                    st.subheader("Export Results")
                    col1, col2 = st.columns(2)
                    with col1:
                        summary = results_df[['transaction_id', 'customer_id', 'amount', 'merchant_category', 'prediction', 'confidence', 'action']].copy()
                        summary['amount'] = summary['amount'].apply(lambda x: f"${x:,.2f}")
                        summary['confidence'] = summary['confidence'].apply(lambda x: f"{x:.1%}")
                        st.download_button("Download Summary (CSV)", summary.to_csv(index=False), "batch_summary.csv", "text/csv")
                    with col2:
                        full = results_df.copy()
                        full['amount'] = full['amount'].apply(lambda x: f"${x:,.2f}")
                        full['confidence'] = full['confidence'].apply(lambda x: f"{x:.1%}")
                        st.download_button("Download Full Report (CSV)", full.to_csv(index=False), "batch_full_report.csv", "text/csv")
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

# ============================================
# EDA PAGE
# ============================================
def eda_page():
    st.header("Exploratory Data Analysis")
    
    with st.spinner("Loading data..."):
        df = load_eda_data()
    
    if df.empty:
        st.warning("""
        No training data available. 
        **Please ensure:**
        - `processed_fraud_data_balanced.parquet` folder exists
        - Run the training script first to generate the parquet file
        """)
        return
    
    # Remove non-serializable columns
    columns_to_drop = []
    for col in df.columns:
        if len(df) > 0:
            first_val = df[col].iloc[0]
            if 'DenseVector' in str(type(first_val)) or 'SparseVector' in str(type(first_val)):
                columns_to_drop.append(col)
    
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
    
    problem_columns = ['features_scaled', 'features_raw', 'features']
    for col in problem_columns:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    df_copy = df.copy()
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Amount Analysis", "Time Patterns", "Fraud Insights",
        "Merchant Analysis", "Data Overview"
    ])
    
    with tab1:
        st.subheader("Transaction Amount Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df_copy, x='amount', nbins=50, 
                title='Distribution of Transaction Amounts',
                labels={'amount': 'Amount ($)', 'count': 'Number of Transactions'},
                color_discrete_sequence=['#667eea'])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df_copy, y='amount', x='target',
                title='Amount Distribution by Transaction Type',
                labels={'amount': 'Amount ($)', 'target': 'Is Fraud'},
                color='target', color_discrete_map={0: '#4facfe', 1: '#f5576c'})
            st.plotly_chart(fig, use_container_width=True)
        
        col3, col4, col5, col6 = st.columns(4)
        with col3:
            st.metric("Mean Amount", f"${df_copy['amount'].mean():.2f}")
        with col4:
            st.metric("Median Amount", f"${df_copy['amount'].median():.2f}")
        with col5:
            st.metric("Max Amount", f"${df_copy['amount'].max():.2f}")
        with col6:
            st.metric("Min Amount", f"${df_copy['amount'].min():.2f}")
        
        if 'amount_category' in df_copy.columns:
            st.subheader("Amount Categories Distribution")
            amount_cat_counts = df_copy['amount_category'].value_counts().reset_index()
            amount_cat_counts.columns = ['category', 'count']
            fig = px.pie(amount_cat_counts, values='count', names='category',
                title='Transaction Volume by Amount Category',
                color_discrete_sequence=px.colors.sequential.Purples_r)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Time Pattern Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            hourly_counts = df_copy.groupby('hour').size().reset_index(name='count')
            fig = px.line(hourly_counts, x='hour', y='count',
                title='Transactions by Hour of Day',
                labels={'hour': 'Hour (0-23)', 'count': 'Number of Transactions'},
                markers=True, color_discrete_sequence=['#667eea'])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_counts = df_copy.groupby('day_of_week').size().reset_index(name='count')
            dow_counts['day_name'] = dow_counts['day_of_week'].map(lambda x: days[int(x)-1] if 1 <= x <= 7 else 'Unknown')
            
            fig = px.bar(dow_counts, x='day_name', y='count',
                title='Transactions by Day of Week',
                labels={'day_name': 'Day', 'count': 'Number of Transactions'},
                color_discrete_sequence=['#764ba2'])
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Fraud Patterns by Hour")
        hourly_fraud = df_copy.groupby('hour')['target'].mean().reset_index(name='fraud_rate')
        fig = px.bar(hourly_fraud, x='hour', y='fraud_rate',
            title='Fraud Rate by Hour of Day',
            labels={'hour': 'Hour', 'fraud_rate': 'Fraud Rate'},
            color='fraud_rate', color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
        
        dow_fraud = df_copy.groupby('day_of_week')['target'].mean().reset_index(name='fraud_rate')
        dow_fraud['day_name'] = dow_fraud['day_of_week'].map(lambda x: days[int(x)-1] if 1 <= x <= 7 else 'Unknown')
        fig = px.bar(dow_fraud, x='day_name', y='fraud_rate',
            title='Fraud Rate by Day of Week',
            labels={'day_name': 'Day', 'fraud_rate': 'Fraud Rate'},
            color='fraud_rate', color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Fraud Insights")
        
        fraud_rate = df_copy['target'].mean() * 100
        fraud_count = df_copy['target'].sum()
        legit_count = len(df_copy) - fraud_count
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Transactions", f"{len(df_copy):,}")
        with col2:
            st.metric("Fraudulent Transactions", f"{fraud_count:,}", delta=f"{fraud_rate:.1f}%")
        with col3:
            st.metric("Legitimate Transactions", f"{legit_count:,}", delta=f"{100-fraud_rate:.1f}%")
        with col4:
            ratio = legit_count/fraud_count if fraud_count > 0 else 0
            st.metric("Fraud Ratio", f"1:{ratio:.0f}")
        
        st.subheader("Fraud by Amount Range")
        temp_df = df_copy.copy()
        temp_df['amount_range'] = pd.cut(temp_df['amount'], 
            bins=[0, 100, 500, 1000, 5000, float('inf')], 
            labels=['<$100', '$100-500', '$500-1000', '$1000-5000', '>$5000'])
        fraud_by_amount = temp_df.groupby('amount_range', observed=True)['target'].mean().reset_index()
        fig = px.bar(fraud_by_amount, x='amount_range', y='target',
            title='Fraud Rate by Amount Range',
            labels={'amount_range': 'Amount Range', 'target': 'Fraud Rate'},
            color_discrete_sequence=['#f5576c'])
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Customer Risk Profile")
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df_copy, x='customer_fraud_rate', nbins=50,
                title='Distribution of Customer Historical Fraud Rates',
                labels={'customer_fraud_rate': 'Customer Fraud Rate', 'count': 'Number of Customers'},
                color_discrete_sequence=['#00f2fe'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df_copy, y='customer_fraud_rate', x='target',
                title='Customer Fraud Rate by Transaction Type',
                labels={'customer_fraud_rate': 'Customer Fraud Rate', 'target': 'Is Fraud'},
                color='target', color_discrete_map={0: '#4facfe', 1: '#f5576c'})
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("Merchant Analysis")
        
        merchant_counts = df_copy['merchant_category'].value_counts().head(10).reset_index()
        merchant_counts.columns = ['merchant_category', 'count']
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(merchant_counts, x='merchant_category', y='count',
                title='Top 10 Merchant Categories by Transaction Volume',
                labels={'merchant_category': 'Merchant Category', 'count': 'Number of Transactions'},
                color_discrete_sequence=['#764ba2'])
            st.plotly_chart(fig, use_container_width=True)
        
        fraud_by_merchant = df_copy.groupby('merchant_category')['target'].mean().sort_values(ascending=False).head(10).reset_index()
        
        with col2:
            fig = px.bar(fraud_by_merchant, x='merchant_category', y='target',
                title='Top 10 High-Risk Merchant Categories',
                labels={'merchant_category': 'Merchant Category', 'target': 'Fraud Rate'},
                color='target', color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Merchant Risk Profile")
        merchant_sample = df_copy.groupby('merchant_category').agg({
            'merchant_fraud_rate': 'first', 'merchant_fraud_volatility': 'first', 'target': 'mean'
        }).reset_index()
        
        fig = px.scatter(merchant_sample, x='merchant_fraud_rate', y='merchant_fraud_volatility',
            size='target', color='target', text='merchant_category',
            title='Merchant Risk Analysis: Fraud Rate vs Volatility',
            labels={'merchant_fraud_rate': 'Merchant Fraud Rate', 'merchant_fraud_volatility': 'Merchant Volatility', 'target': 'Observed Fraud Rate'},
            color_continuous_scale='Reds', size_max=40)
        fig.update_traces(textposition='top center')
        st.plotly_chart(fig, use_container_width=True)
    
    with tab5:
        st.subheader("Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Dataset Shape:**")
            st.write(f"Rows: {len(df_copy):,}")
            st.write(f"Columns: {len(df_copy.columns)}")
            
            st.write("**Target Variable Distribution:**")
            target_dist = df_copy['target'].value_counts().reset_index()
            target_dist.columns = ['Is Fraud', 'Count']
            target_dist['Is Fraud'] = target_dist['Is Fraud'].map({0: 'Legitimate', 1: 'Fraud'})
            st.dataframe(target_dist, use_container_width=True)
        
        with col2:
            st.write("**Missing Values:**")
            missing = df_copy.isnull().sum()
            missing = missing[missing > 0]
            if len(missing) > 0:
                st.dataframe(pd.DataFrame({'Missing Count': missing}), use_container_width=True)
            else:
                st.success("No missing values found in the dataset!")
        
        feature_cols = ['amount', 'hour', 'day_of_week', 'customer_fraud_rate', 
                       'merchant_fraud_rate', 'customer_transaction_count', 
                       'customer_fraud_count', 'merchant_fraud_volatility']
        
        available_features = [col for col in feature_cols if col in df_copy.columns]
        st.write(f"{len(available_features)} features available:")
        
        feature_stats = df_copy[available_features].describe().round(4)
        st.dataframe(feature_stats, use_container_width=True)
        
        st.subheader("Feature Correlation Matrix")
        try:
            numeric_cols = available_features + ['target']
            correlation_data = df_copy[numeric_cols].select_dtypes(include=[np.number])
            
            if len(correlation_data.columns) > 1 and len(correlation_data) > 0:
                corr_matrix = correlation_data.corr()
                fig = px.imshow(corr_matrix, text_auto='.2f', aspect='auto',
                    color_continuous_scale='RdBu', title='Feature Correlation Heatmap',
                    labels=dict(color="Correlation"), zmin=-1, zmax=1)
                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not generate correlation matrix: {str(e)[:100]}")

# ============================================
# MODEL COMPARISON PAGE
# ============================================
def model_comparison_page(models, config, assembler, scaler):
    st.header("Model Performance Comparison")
    
    if not models:
        st.error("No models available.")
        return
    
    if os.path.exists("models/model_info.json"):
        with open("models/model_info.json", "r") as f:
            model_info = json.load(f)
        
        if model_info.get('metrics'):
            st.subheader("Model Performance Metrics (from training)")
            metrics_df = pd.DataFrame(model_info['metrics']).T.round(4)
            st.dataframe(metrics_df, use_container_width=True)
            
            fig = px.bar(
                metrics_df.reset_index().melt(id_vars='index', value_vars=['F1-Score', 'AUC-ROC']),
                x='index', y='value', color='variable',
                title='Model Performance Comparison',
                labels={'index': 'Model', 'value': 'Score', 'variable': 'Metric'},
                barmode='group', color_discrete_sequence=['#667eea', '#764ba2'])
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Test Predictions on New Data")
    
    col1, col2 = st.columns(2)
    with col1:
        test_amount = st.number_input("Transaction Amount ($)", 0.01, 10000.0, 500.0, step=100.0)
        test_merchant = st.selectbox("Merchant Category", 
            ["electronics", "clothing", "grocery", "travel", "entertainment", 
             "restaurant", "home", "health", "automotive", "jewelry"])
    with col2:
        test_hour = st.slider("Hour of Day", 0, 23, 14)
        test_day = st.selectbox("Day of Week", 
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        test_day_num = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(test_day) + 1
    
    if st.button("🚀 Compare All Models", type="primary", use_container_width=True):
        with st.spinner("Running predictions on all models..."):
            results = []
            for name, model in models.items():
                pred, prob = predict_transaction(
                    model, test_amount, test_merchant, test_hour, test_day_num,
                    assembler=assembler, scaler=scaler, config=config)
                results.append({
                    "Model": name,
                    "Prediction": "FRAUD" if pred == 1 else "LEGITIMATE",
                    "Confidence": f"{prob:.1%}" if prob else "N/A",
                    "Confidence_Value": prob if prob else 0
                })
        
        results_df = pd.DataFrame(results)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            fraud_models = len([r for r in results if "FRAUD" in r['Prediction']])
            st.metric("Models Predicting Fraud", f"{fraud_models}/{len(models)}")
        with col2:
            st.metric("Average Confidence", f"{results_df['Confidence_Value'].mean():.1%}")
        with col3:
            st.metric("Most Confident Model", results_df.loc[results_df['Confidence_Value'].idxmax(), 'Model'])
        
        fig = px.bar(results_df, x='Model', y='Confidence_Value',
            title='Model Confidence Comparison',
            labels={'Model': 'Model', 'Confidence_Value': 'Confidence'},
            color='Prediction',
            color_discrete_map={'FRAUD': '#f5576c', 'LEGITIMATE': '#4facfe'})
        fig.update_layout(showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("🔍 Detailed Results")
        cols = st.columns(builtins.min(len(models), 3))
        for idx, result in enumerate(results):
            with cols[idx % len(cols)]:
                if "FRAUD" in result['Prediction']:
                    st.markdown(f"""
                    <div class="fraud-card" style="margin: 10px 0; padding: 1rem;">
                        <h4>{result['Model']}</h4>
                        <h3>{result['Prediction']}</h3>
                        <p>Confidence: {result['Confidence']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="legit-card" style="margin: 10px 0; padding: 1rem;">
                        <h4>{result['Model']}</h4>
                        <h3>{result['Prediction']}</h3>
                        <p>Confidence: {result['Confidence']}</p>
                    </div>
                    """, unsafe_allow_html=True)

# ============================================
# MODEL DIAGNOSTICS PAGE
# ============================================
def model_diagnostics_page(models, config, assembler, scaler):
    st.header("🔬 Model Diagnostics")
    
    if not models:
        st.error("No models available!")
        return
    
    spark = init_spark()
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
    
    # Test multiple scenarios
    test_scenarios = {
        "Normal Transaction": {
            "amount": 50.0, "hour": 14.0, "day_of_week": 3.0,
            "customer_fraud_rate": 0.01, "merchant_fraud_rate": 0.01,
            "customer_transaction_count": 100.0, "customer_fraud_count": 0.0,
            "merchant_fraud_volatility": 0.005, "merchant": "grocery"
        },
        "Slightly Suspicious": {
            "amount": 500.0, "hour": 22.0, "day_of_week": 6.0,
            "customer_fraud_rate": 0.05, "merchant_fraud_rate": 0.03,
            "customer_transaction_count": 10.0, "customer_fraud_count": 1.0,
            "merchant_fraud_volatility": 0.02, "merchant": "electronics"
        },
        "Highly Suspicious": {
            "amount": 5000.0, "hour": 3.0, "day_of_week": 7.0,
            "customer_fraud_rate": 0.3, "merchant_fraud_rate": 0.05,
            "customer_transaction_count": 3.0, "customer_fraud_count": 2.0,
            "merchant_fraud_volatility": 0.04, "merchant": "jewelry"
        }
    }
    
    for scenario_name, params in test_scenarios.items():
        st.subheader(f"Scenario: {scenario_name}")
        
        df = spark.createDataFrame([Row(
            amount=params["amount"], hour=params["hour"],
            day_of_week=params["day_of_week"],
            customer_fraud_rate=params["customer_fraud_rate"],
            merchant_fraud_rate=params["merchant_fraud_rate"],
            customer_transaction_count=params["customer_transaction_count"],
            customer_fraud_count=params["customer_fraud_count"],
            merchant_fraud_volatility=params["merchant_fraud_volatility"]
        )])
        
        if assembler:
            df = assembler.transform(df)
        if scaler:
            df = scaler.transform(df)
        if 'features_scaled' in df.columns:
            df = df.withColumnRenamed('features_scaled', 'features')
        
        for model_name, model in models.items():
            try:
                predictions = model.transform(df)
                pred = int(predictions.select("prediction").first()[0])
                
                prob = 0.5
                if "probability" in predictions.columns:
                    prob_vec = predictions.select("probability").first()[0]
                    if hasattr(prob_vec, 'toArray'):
                        prob = float(prob_vec.toArray()[1])
                
                if pred == 1:
                    st.error(f"**{model_name}:** FRAUD (Confidence: {prob:.1%})")
                else:
                    st.success(f"**{model_name}:**LEGIT (Confidence: {1-prob:.1%})")
                
            except Exception as e:
                st.warning(f"Error with {model_name}: {str(e)[:100]}")
        
        st.markdown("---")
    
    # LR Coefficient Analysis
    if "Logistic Regression" in models:
        st.subheader("Logistic Regression Coefficients")
        
        lr_model = models["Logistic Regression"]
        
        try:
            coefficients = lr_model.coefficients.toArray()
            intercept = lr_model.intercept
            
            st.write(f"**Intercept (bias):** {intercept:.4f}")
            
            feature_names = [
                "amount", "hour", "day_of_week", "customer_fraud_rate",
                "merchant_fraud_rate", "customer_transaction_count",
                "customer_fraud_count", "merchant_fraud_volatility"
            ]
            
            coef_data = []
            for name, coef in zip(feature_names, coefficients):
                impact = "Fraud" if coef > 0 else "Legit"
                coef_data.append({
                    "Feature": name,
                    "Coefficient": coef,
                    "Impact": impact,
                    "Abs Value": abs(coef)
                })
            
            coef_df = pd.DataFrame(coef_data).sort_values("Abs Value", ascending=False)
            st.dataframe(coef_df, use_container_width=True)
            
            fig = px.bar(coef_df, x='Feature', y='Coefficient',
                        title='Logistic Regression Feature Weights',
                        color='Coefficient',
                        color_continuous_scale=['green', 'white', 'red'],
                        text=coef_df['Coefficient'].round(4))
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
                        
        except Exception as e:
            st.warning(f"Could not extract coefficients: {str(e)[:100]}")
    
    # Training performance
    if os.path.exists("models/model_info.json"):
        with open("models/model_info.json", "r") as f:
            model_info = json.load(f)
        
        if model_info.get('metrics'):
            st.subheader("Training Performance Comparison")
            metrics_df = pd.DataFrame(model_info['metrics']).T
            
            fig = go.Figure()
            for metric in ['F1-Score', 'Precision', 'Recall', 'AUC-ROC']:
                if metric in metrics_df.columns:
                    fig.add_trace(go.Bar(name=metric, x=metrics_df.index, 
                                        y=metrics_df[metric], text=metrics_df[metric].round(3)))
            
            fig.update_layout(title="Model Performance Metrics", barmode='group', yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# MAIN APP
# ============================================
def main():
    st.markdown("""
    <div class="main-header">
        <h1>Advanced Fraud Detection System</h1>
        <p>Real-time transaction fraud detection powered by PySpark MLlib</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("##Navigation")
        
        page = st.radio(
            "Select Page",
            ["Single Prediction", "Batch Upload", "EDA & Insights", 
             "Model Comparison", "Model Diagnostics"]
        )
        
        st.markdown("---")
        st.markdown("### System Status")
        
        with st.spinner("Loading models..."):
            models, model_info, config, merchants, assembler, scaler, _ = load_models()
        
        if models:
            st.success(f"{len(models)} models loaded")
        else:
            st.error("No models loaded")
    
    # Page routing
    pages = {
        "Single Prediction": lambda: single_prediction_page(models, model_info, merchants, config, assembler, scaler),
        "Batch Upload": lambda: batch_upload_page(models, config, assembler, scaler),
        "EDA & Insights": eda_page,
        "Model Comparison": lambda: model_comparison_page(models, config, assembler, scaler),
        "Model Diagnostics": lambda: model_diagnostics_page(models, config, assembler, scaler),
    }
    
    pages[page]()

# ============================================
# RUN APP
# ============================================
if __name__ == "__main__":
    main()