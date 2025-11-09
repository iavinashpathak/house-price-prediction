import streamlit as st
import joblib
import pandas as pd

# --- 1. Load the Model ---
MODEL_PATH = 'house_price_predictor.joblib'
try:
    model_pipeline = joblib.load(MODEL_PATH)
except:
    st.error("Could not load model. Make sure 'house_price_predictor.joblib' is in the same directory.")
    st.stop()

# --- 2. Define Defaults for ALL 79 Features ---
# This is a "dummy" house with average/typical values for everything.
# We will ONLY overwrite the 10 features the user changes.
default_house = {'1st Flr SF': 1370,
 '2nd Flr SF': 0,
 '3Ssn Porch': 0,
 'Alley': 'None',
 'Bedroom AbvGr': 3,
 'Bldg Type': '1Fam',
 'Bsmt Cond': 'TA',
 'Bsmt Exposure': 'No',
 'Bsmt Full Bath': 0.0,
 'Bsmt Half Bath': 0.0,
 'Bsmt Qual': 'Gd',
 'Bsmt Unf SF': 1090.0,
 'BsmtFin SF 1': 0.0,
 'BsmtFin SF 2': 0.0,
 'BsmtFin Type 1': 'Unf',
 'BsmtFin Type 2': 'Unf',
 'Central Air': 'Y',
 'Condition 1': 'Norm',
 'Condition 2': 'Norm',
 'Electrical': 'SBrkr',
 'Enclosed Porch': 0,
 'Exter Cond': 'TA',
 'Exter Qual': 'TA',
 'Exterior 1st': 'HdBoard',
 'Exterior 2nd': 'HdBoard',
 'Fence': 'MnPrv',
 'Fireplace Qu': 'TA',
 'Fireplaces': 1,
 'Foundation': 'CBlock',
 'Full Bath': 2,
 'Functional': 'Typ',
 'Garage Area': 479.0,
 'Garage Cars': 2.0,
 'Garage Cond': 'TA',
 'Garage Finish': 'RFn',
 'Garage Qual': 'TA',
 'Garage Type': 'Attchd',
 'Garage Yr Blt': 1976.0,
 'Gr Liv Area': 1370,
 'Half Bath': 0,
 'Heating': 'GasA',
 'Heating QC': 'TA',
 'House Style': '1Story',
 'Kitchen AbvGr': 1,
 'Kitchen Qual': 'TA',
 'Land Contour': 'Lvl',
 'Land Slope': 'Gtl',
 'Lot Area': 10400,
 'Lot Config': 'Inside',
 'Lot Frontage': 80.0,
 'Lot Shape': 'Reg',
 'Low Qual Fin SF': 0,
 'MS SubClass': 20,
 'MS Zoning': 'RL',
 'Mas Vnr Area': 189.0,
 'Mas Vnr Type': 'BrkFace',
 'Misc Feature': 'None',
 'Misc Val': 0,
 'Mo Sold': 6,
 'Neighborhood': 'NWAmes',
 'Open Porch SF': 0,
 'Overall Cond': 5,
 'Overall Qual': 7,
 'Paved Drive': 'Y',
 'Pool Area': 0,
 'Pool QC': 'None',
 'Roof Matl': 'CompShg',
 'Roof Style': 'Gable',
 'Sale Condition': 'Family',
 'Sale Type': 'WD ',
 'Screen Porch': 0,
 'Street': 'Pave',
 'TotRms AbvGrd': 6,
 'Total Bsmt SF': 1090.0,
 'Utilities': 'AllPub',
 'Wood Deck SF': 0,
 'Year Built': 1976,
 'Year Remod/Add': 1976,
 'Yr Sold': 2009,
 'age': 33}

# --- 3. Streamlit UI ---
st.title("🏡 House Price Predictor")
st.write("Tweak the top 10 features to see how they impact the predicted price.")

# Create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    # The most important features usually related to Size and Quality
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
    gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", 500, 5000, 1500)
    year_built = st.number_input("Year Built", 1872, 2010, 1980)
    total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", 0, 3000, 1000)
    garage_cars = st.selectbox("Garage Size (cars)", [0, 1, 2, 3, 4], index=2)

with col2:
    # Other key features
    bsmt_fin_sf1 = st.number_input("Finished Basement Area (sq ft)", 0, 2000, 400)
    first_flr_sf = st.number_input("1st Floor Area (sq ft)", 500, 3000, 1000)
    second_flr_sf = st.number_input("2nd Floor Area (sq ft) (0 if none)", 0, 2000, 0)
    kitchen_qual = st.selectbox("Kitchen Quality", options=['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
    lot_area = st.number_input("Lot Area (sq ft)", 1000, 50000, 9500)

# --- 4. Prediction Logic ---
# --- 4. Prediction Logic ---
if st.button("Predict Price 💰", type="primary"):
    # 1. Start with a COPY of the full default dictionary
    # This dictionary MUST have all 79 keys.
    user_data = default_house.copy()

    # 2. Update ONLY the keys that correspond to your widgets
    user_data['OverallQual'] = overall_qual
    user_data['GrLivArea'] = gr_liv_area
    user_data['YearBuilt'] = year_built
    user_data['TotalBsmtSF'] = total_bsmt_sf
    user_data['GarageCars'] = garage_cars
    user_data['BsmtFinSF1'] = bsmt_fin_sf1
    user_data['1stFlrSF'] = first_flr_sf
    user_data['2ndFlrSF'] = second_flr_sf
    user_data['KitchenQual'] = kitchen_qual
    user_data['LotArea'] = lot_area

    # 3. Convert to DataFrame
    # verifying the number of columns before prediction
    df = pd.DataFrame([user_data])
    # st.write(f"Debug: Sending {len(df.columns)} columns to model.") # Uncomment to debug

    # 4. Predict
    try:
        prediction = model_pipeline.predict(df)[0]
        st.balloons()
        st.success(f"Predicted Sale Price: ${prediction:,.2f}")
    except Exception as e:
        st.error(f"Prediction Error: {e}")