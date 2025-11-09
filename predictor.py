import joblib
import pandas as pd
import numpy as np


MODEL_PATH = 'house_price_predictor.joblib'
try:
    MODEL_PIPELINE = joblib.load(MODEL_PATH)
    print("House Price Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    MODEL_PIPELINE = None

def predict_price(raw_data):
    """
    Predicts house price from raw data dictionary.
    """
    if MODEL_PIPELINE is None:
        return {"error": "Model not loaded"}

    try:
        # Convert single dictionary to DataFrame (1 row)
        df = pd.DataFrame([raw_data])

        # --- CRITICAL: Ensure correct data types ---
        # MSSubClass must be a string because that's how we trained it!
        if 'MSSubClass' in df.columns:
            df['MSSubClass'] = df['MSSubClass'].astype(str)

        # Make prediction (returns an array like [185000.50])
        st.write("Debug Gr Liv Area:", df['Gr Liv Area'].iloc[0])
        prediction = MODEL_PIPELINE.predict(df)

        return {"predicted_price": float(prediction[0]), "status": "OK"}

    except Exception as e:
        return {"error": str(e), "status": "Error"}

# Simple test to run locally
if __name__ == '__main__':
    sample_house = {
        'MSSubClass': '60',         # MUST BE STRING
        'MSZoning': 'RL',
        'LotFrontage': 65.0,
        'LotArea': 8450,
        'Street': 'Pave',
        'Alley': 'NA',              # Remember our fillna('NA')!
        'LotShape': 'Reg',
        'LandContour': 'Lvl',
        'Utilities': 'AllPub',
        'LotConfig': 'Inside',
        'LandSlope': 'Gtl',
        'Neighborhood': 'CollgCr',
        'Condition1': 'Norm',
        'Condition2': 'Norm',
        'BldgType': '1Fam',
        'HouseStyle': '2Story',
        'OverallQual': 7,
        'OverallCond': 5,
        'YearBuilt': 2003,
        'YearRemodAdd': 2003,
        'RoofStyle': 'Gable',
        'RoofMatl': 'CompShg',
        'Exterior1st': 'VinylSd',
        'Exterior2nd': 'VinylSd',
        'MasVnrType': 'BrkFace',
        'MasVnrArea': 196.0,
        'ExterQual': 'Gd',
        'ExterCond': 'TA',
        'Foundation': 'PConc',
        'BsmtQual': 'Gd',
        'BsmtCond': 'TA',
        'BsmtExposure': 'No',
        'BsmtFinType1': 'GLQ',
        'BsmtFinSF1': 706,
        'BsmtFinType2': 'Unf',
        'BsmtFinSF2': 0,
        'BsmtUnfSF': 150,
        'TotalBsmtSF': 856,
        'Heating': 'GasA',
        'HeatingQC': 'Ex',
        'CentralAir': 'Y',
        'Electrical': 'SBrkr',
        '1stFlrSF': 856,
        '2ndFlrSF': 854,
        'LowQualFinSF': 0,
        'GrLivArea': 1710,
        'BsmtFullBath': 1,
        'BsmtHalfBath': 0,
        'FullBath': 2,
        'HalfBath': 1,
        'BedroomAbvGr': 3,
        'KitchenAbvGr': 1,
        'KitchenQual': 'Gd',
        'TotRmsAbvGrd': 8,
        'Functional': 'Typ',
        'Fireplaces': 0,
        'FireplaceQu': 'NA',
        'GarageType': 'Attchd',
        'GarageYrBlt': 2003.0,
        'GarageFinish': 'RFn',
        'GarageCars': 2,
        'GarageArea': 548,
        'GarageQual': 'TA',
        'GarageCond': 'TA',
        'PavedDrive': 'Y',
        'WoodDeckSF': 0,
        'OpenPorchSF': 61,
        'EnclosedPorch': 0,
        '3SsnPorch': 0,
        'ScreenPorch': 0,
        'PoolArea': 0,
        'PoolQC': 'NA',
        'Fence': 'NA',
        'MiscFeature': 'NA',
        'MiscVal': 0,
        'MoSold': 2,
        'YrSold': 2008,
        'SaleType': 'WD',
        'SaleCondition': 'Normal'
    }
    print(predict_price(sample_house))