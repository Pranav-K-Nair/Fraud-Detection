import joblib
import inflection
import pandas as pd
import streamlit as st

class Fraud:
    
    def __init__(self):
        self.minmaxscaler = joblib.load('minmaxscaler.joblib')
        self.onehotencoder = joblib.load('onehotencoder.joblib')
        
    def data_cleaning(self, df1):
        cols_old = df1.columns.tolist()
        
        snakecase = lambda i: inflection.underscore(i)
        cols_new = list(map(snakecase, cols_old))
        
        df1.columns = cols_new
        
        return df1
    
    def feature_engineering(self, df2):
        df2['step_days'] = df2['step'].apply(lambda i: i/24)
        df2['step_weeks'] = df2['step'].apply(lambda i: i/(24*7))

        df2['diff_new_old_orig'] = df2['newbalance_orig'] - df2['oldbalance_org']

        df2['diff_new_old_dest'] = df2['newbalance_dest'] - df2['oldbalance_dest']

        df2['name_orig'] = df2['name_orig'].apply(lambda i: i[0])
        df2['name_dest'] = df2['name_dest'].apply(lambda i: i[0])
        
        return df2.drop(columns=['name_orig', 'name_dest', 'step_weeks', 'step_days'], axis=1, errors='ignore')
    
    def data_preparation(self, df3):
        df3 = self.onehotencoder.transform(df3)

        num_columns = ['amount', 'oldbalance_org', 'newbalance_orig', 'oldbalance_dest', 
                       'newbalance_dest', 'diff_new_old_orig', 'diff_new_old_dest']
        df3[num_columns] = self.minmaxscaler.transform(df3[num_columns])
        
        final_columns_selected = ['step', 'amount', 'oldbalance_org', 'newbalance_orig', 'newbalance_dest',
                                  'diff_new_old_orig', 'diff_new_old_dest', 'type_TRANSFER', 'type_CASH_OUT']
        
        return df3[final_columns_selected]

model = joblib.load("final_model.joblib")
fraud_pipeline = Fraud()

# ==============================
# Streamlit App
# ==============================
st.set_page_config(page_title="Fraud Detection App", page_icon="💳", layout="centered")
st.title("💳 Fraud Detection Form")
st.write("Enter transaction details below to check if it's fraudulent.")

with st.form(key="fraud_form"):
    step = st.number_input("Step (Hour)", min_value=0, max_value=1000)
    transaction_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_IN", "CASH_OUT", "PAYMENT", "DEBIT"])
    amount = st.number_input("Amount", min_value=0.0)
    oldbalance_org = st.number_input("Old Balance (Origin)", min_value=0.0)
    newbalance_orig = st.number_input("New Balance (Origin)", min_value=0.0)
    oldbalance_dest = st.number_input("Old Balance (Destination)", min_value=0.0)
    newbalance_dest = st.number_input("New Balance (Destination)", min_value=0.0)
    name_orig = st.text_input("Name Origin (e.g., C12345)")
    name_dest = st.text_input("Name Destination (e.g., C67890)")
    submit_button = st.form_submit_button(label="Predict Fraud")

if submit_button:
    # Create dataframe from user input
    user_data = pd.DataFrame([{
        "step": step,
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalance_org,
        "newbalanceOrig": newbalance_orig,
        "oldbalanceDest": oldbalance_dest,
        "newbalanceDest": newbalance_dest,
        "nameOrig": name_orig,
        "nameDest": name_dest
    }])

    # Run through pipeline
    cleaned = fraud_pipeline.data_cleaning(user_data)
    engineered = fraud_pipeline.feature_engineering(cleaned)
    prepared = fraud_pipeline.data_preparation(engineered)
    print(prepared)

    # Prediction
    prediction = model.predict(prepared)[0]
    print(prediction)
    result = "🚨 Fraudulent Transaction!" if prediction == 1 else "✅ Legitimate Transaction"

    st.subheader("Prediction Result")
    st.write(result)
