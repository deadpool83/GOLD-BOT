import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

def run_interactive_bot():
    print("=" * 50)
    print("🤖 AI GOLD TRADING BOT - INITIALIZING")
    print("=" * 50)
    
    # 1. Input: Timeframe Selection
    print("\nSelect Timeframe:")
    print("1. 1d  (Daily - Full AI Macro Strategy - WINNER MODEL)")
    print("2. 1h  (1 Hour - Intra-day Swing)")
    print("3. 1m  (1 Minute - Fast Scalp / Live Connection Test)")
    
    tf_option = input("\nEnter your option (1, 2, or 3): ").strip()
    
    if tf_option == '1':
        interval = '1d'
        period = '2y'
        multiplier = 120
        use_macro = True
    elif tf_option == '2':
        interval = '1h'
        period = '1mo'
        multiplier = 300
        use_macro = False
    else:
        interval = '1m'
        period = '5d'
        multiplier = 600
        use_macro = False

    # 2. Input: Wallet Capital
    try:
        capital = float(input("Enter your total wallet capital (in USD): "))
    except ValueError:
        print("Invalid capital input. Please enter a number.")
        return

    print(f"\nFetching live data for [{interval}] timeframe...")

    # 3. Download Data
    df = yf.download('GC=F', period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs('GC=F', level=1, axis=1)
    df.dropna(subset=['Close'], inplace=True)

    latest_timestamp = df.index[-1]
    latest_price = round(df['Close'].iloc[-1], 2)

    # Technical Features
    df['RSI_14'] = 100 - (100 / (1 + df['Close'].diff().clip(lower=0).rolling(14).mean() / df['Close'].diff().abs().rolling(14).mean()))
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Dist_SMA_50'] = (df['Close'] - df['SMA_50']) / df['SMA_50']
    
    rolling_std = df['Close'].rolling(20).std()
    df['BB_Width'] = (rolling_std * 4) / df['Close'].rolling(20).mean()
    df['Dist_BB_upper'] = (df['Close'] - (df['Close'].rolling(20).mean() + (rolling_std * 2))) / df['Close']
    df['Volume_Change'] = df['Volume'].pct_change()

    features = ['RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change']

    # Include Macro Data if Daily Timeframe
    if use_macro:
        dxy = yf.download('DX-Y.NYB', period=period, interval=interval, progress=False)['Close']
        us10y = yf.download('^TNX', period=period, interval=interval, progress=False)['Close']
        
        df['DXY_Daily_Return'] = dxy.pct_change()
        df['DXY_Weekly_Return'] = dxy.pct_change(5)
        df['US10Y_Daily_Return'] = us10y.pct_change()
        df['Dist_US10Y_SMA_20'] = (us10y - us10y.rolling(20).mean()) / us10y.rolling(20).mean()
        
        features.extend(['DXY_Daily_Return', 'DXY_Weekly_Return', 'US10Y_Daily_Return', 'Dist_US10Y_SMA_20'])

    # Target
    df['Target_Return'] = df['Close'].shift(-5) / df['Close'] - 1
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # 4. Train Model & Predict
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
    model.fit(df[features], df['Target_Return'])
    
    latest_features = df[features].iloc[[-1]]
    pred_ret = model.predict(latest_features)[0]

    # 5. Position Weighting
    weight = 1.0 + (pred_ret * multiplier)
    weight = np.clip(weight, 0.4, 1.6)
    
    allocation_percentage = round(weight * 100, 1)
    allocated_amount = round(capital * weight, 2)
    signal_type = "LONG" if pred_ret > 0 else "SHORT"

    # 6. Output Report
    print("\n" + "=" * 50)
    print(f"🪙 LIVE AI GOLD SIGNAL REPORT [{interval.upper()}]")
    print("=" * 50)
    print(f"• Timestamp:         {latest_timestamp}")
    print(f"• Live Gold Price:   ${latest_price}")
    print(f"• Macro Integrated:  {'YES' if use_macro else 'NO (Technical Only)'}")
    print(f"• Position Direction: {signal_type}")
    print(f"• Capital Allocation: {allocation_percentage}% of wallet")
    print(f"• Allocated Amount:  ${allocated_amount}")
    print("=" * 50)

if __name__ == "__main__":
    run_interactive_bot()