import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

def run_live_bot():
    print("Fetching live market data from Yahoo Finance...")
    
    # 1. Download recent live data for Gold, DXY, and US10Y (last 6 months to have enough history for indicators)
    tickers = {
        'Gold': 'GC=F',       # Gold Futures
        'DXY': 'DX-Y.NYB',    # US Dollar Index
        'US10Y': '^TNX'       # US 10-Year Treasury Yield
    }
    
    data = yf.download(list(tickers.values()), period="6mo", interval="1d", progress=False)['Close']
    
    # Clean column names
    data.columns = ['DXY', 'Gold', 'US10Y'] if len(data.columns) == 3 else data.columns
    # Rename properly based on available columns
    df = pd.DataFrame()
    df['Close'] = data['GC=F'] if 'GC=F' in data else data.iloc[:, 0]
    df['Volume'] = yf.download('GC=F', period="6mo", interval="1d", progress=False)['Volume'].iloc[:, 0] if 'Volume' in yf.download('GC=F', period="6mo", interval="1d", progress=False) else 1000
    
    # Add Macro data
    df['DXY'] = yf.download('DX-Y.NYB', period="6mo", interval="1d", progress=False)['Close']
    df['US10Y'] = yf.download('^TNX', period="6mo", interval="1d", progress=False)['Close']
    
    df.dropna(inplace=True)

    # 2. Calculate Technical & Macro Features on the fly
    df['RSI_14'] = 100 - (100 / (1 + df['Close'].diff().clip(lower=0).rolling(14).mean() / df['Close'].diff().abs().rolling(14).mean()))
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Dist_SMA_50'] = (df['Close'] - df['SMA_50']) / df['SMA_50']
    
    rolling_std = df['Close'].rolling(20).std()
    df['BB_Width'] = (rolling_std * 4) / df['Close'].rolling(20).mean()
    df['Dist_BB_upper'] = (df['Close'] - (df['Close'].rolling(20).mean() + (rolling_std * 2))) / df['Close']
    
    df['Volume_Change'] = df['Volume'].pct_change()
    df['DXY_Daily_Return'] = df['DXY'].pct_change()
    df['DXY_Weekly_Return'] = df['DXY'].pct_change(5)
    df['US10Y_Daily_Return'] = df['US10Y'].pct_change()
    df['US10Y_SMA_20'] = df['US10Y'].rolling(20).mean()
    df['Dist_US10Y_SMA_20'] = (df['US10Y'] - df['US10Y_SMA_20']) / df['US10Y_SMA_20']

    # Target for training
    df['Target_Return_5D'] = df['Close'].shift(-5) / df['Close'] - 1
    
    features = [
        'RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change',
        'DXY_Daily_Return', 'DXY_Weekly_Return', 
        'US10Y_Daily_Return', 'Dist_US10Y_SMA_20'
    ]
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # 3. Train ML Model on live historical data
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
    model.fit(df[features], df['Target_Return_5D'])
    
    # Predict the VERY LATEST live market state
    latest_features = df[features].iloc[[-1]]
    pred_ret = model.predict(latest_features)[0]
    
    # 4. Get capital input from user
    try:
        capital = float(input("\nEnter your total wallet capital (in USD): "))
    except ValueError:
        print("Invalid input. Please enter a valid number.")
        return

    # 5. Calculate position and allocation
    weight = 1.0 + (pred_ret * 120)
    weight = np.clip(weight, 0.4, 1.6)
    
    allocation_percentage = round(weight * 100, 1)
    allocated_amount = round(capital * weight, 2)
    signal_type = "LONG" if pred_ret > 0 else "SHORT"
    
    # 6. Print Live Report
    print("\n" + "=" * 45)
    print("🪙 LIVE AI Gold Signal Report")
    print("=" * 45)
    print(f"• Position Direction: {signal_type}")
    print(f"• Capital Allocation: {allocation_percentage}% of wallet")
    print(f"• Allocated Amount: ${allocated_amount}")
    print("=" * 45)

if __name__ == "__main__":
    run_live_bot()
    