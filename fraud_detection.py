# web app framework that turns Python scripts into interactive dashboards without needing HTML/CSS/JS
import streamlit as st 
import pandas as pd  # data manipulation library for working with tables/dataframes
import joblib  # library for saving and loading Python objects (like trained machine learning models)

# load the trained fraud detection model from file
model = joblib.load("fraud_detection_pipeline.pkl")

# display the main title of the web app
st.title("Fraud Detection Prediction App")
# display descriptive text below the title
st.markdown("Please enter the transaction details and use the predict button")
# add a visual line separator
st.divider()

# create a dropdown menu for user to select transaction type
transaction_type = st.selectbox("Transaction Type", ['PAYMENT','TRANSFER','CASH_OUT','CASH_IN','DEBIT'])
# create a number input box for transaction amount (min 0, default 1000)
amount = st.number_input("Amount", min_value=0.0, value=1000.0)
# create a number input for sender's old balance (before transaction)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value = 10000.0)
# create a number input for sender's new balance (after transaction)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value = 9000.0)
# create a number input for receiver's old balance
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value = 0.0)
# create a number input for receiver's new balance
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value = 0.0)

# if user clicks the predict button, run this code block
if st.button("Predict"):
    # create a dataframe with the user's input data formatted for the model
    input_data = pd.DataFrame([{
        'type' : transaction_type,
        'amount' : amount,
        'oldbalanceOrg' : oldbalanceOrg,
        'newbalanceOrig' : newbalanceOrig,
        'oldbalanceDest' : oldbalanceDest,
        'newbalanceDest' : newbalanceDest
    }])

    # use the trained model to predict (0=not fraud, 1=fraud), [0] gets the first result
    prediction = model.predict(input_data)[0]
    # display the prediction result as a subheading
    st.subheader(f"Prediction: '{int(prediction)}'")

    # if prediction is 1 (fraud), display an error message in red
    if prediction == 1:
        st.error("This transaction could be fraud.")
    # otherwise, display a success message in green
    else:
        st.success("This transaction looks like it is not fraud.")