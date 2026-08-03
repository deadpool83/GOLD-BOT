import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

def run_1m_live_bot():
    print("Fetching 1-minute live data from Yahoo Finance...")
    
    # 1. Download 5 days of 1-minute candles for Gold Futures
    df = yf.download('GC=F', period="5d", interval="1m", progress=False)
    
    # Handle multi-index columns for recent yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs('GC=F', level=1, axis=1)
        
    df.dropna(subset=['Close'], inplace=True)
    
    # Extract live info for confirmation
    latest_timestamp = df.index[-1]
    latest_price = round(df['Close'].iloc[-1], 2)

    # 2. Calculate 1-minute technical indicators
    df['RSI_14'] = 100 - (100 / (1 + df['Close'].diff().clip(lower=0).rolling(14).mean() / df['Close'].diff().abs().rolling(14).mean()))
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Dist_SMA_50'] = (df['Close'] - df['SMA_50']) / df['SMA_50']
    
    rolling_std = df['Close'].rolling(20).std()
    df['BB_Width'] = (rolling_std * 4) / df['Close'].rolling(20).mean()
    df['Dist_BB_upper'] = (df['Close'] - (df['Close'].rolling(20).mean() + (rolling_std * 2))) / df['Close']
    df['Volume_Change'] = df['Volume'].pct_change()

    # Target: 5-minute future return
    df['Target_Return_5M'] = df['Close'].shift(-5) / df['Close'] - 1
    
    features = ['RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change']
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # 3. Quick AI Training on 1-minute history
    model = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(df[features], df['Target_Return_5M'])
    
    # Predict using the absolute latest minute bar
    latest_features = df[features].iloc[[-1]]
    pred_ret = model.predict(latest_features)[0]
    
    # 4. Input Capital
    try:
        capital = float(input("\nEnter your total wallet capital (in USD): "))
    except ValueError:
        print("Invalid input. Please enter a valid number.")
        return

    # 5. Position Weighting (adjusted multiplier for minute returns)
    weight = 1.0 + (pred_ret * 600)
    weight = np.clip(weight, 0.4, 1.6)
    
    allocation_percentage = round(weight * 100, 1)
    allocated_amount = round(capital * weight, 2)
    signal_type = "LONG" if pred_ret > 0 else "SHORT"
    
    # 6. Clean Terminal Output with LIVE Timestamp & Price
    print("\n" + "=" * 50)
    print("🪙 1-MINUTE LIVE AI GOLD SIGNAL REPORT")
    print("=" * 50)
    print(f"• Data Timestamp:    {latest_timestamp}")
    print(f"• Live Gold Price:   ${latest_price}")
    print(f"• Position Direction: {signal_type}")
    print(f"• Capital Allocation: {allocation_percentage}% of wallet")
    print(f"• Allocated Amount:  ${allocated_amount}")
    print("=" * 50)

if __name__ == "__main__":
    run_1m_live_bot()