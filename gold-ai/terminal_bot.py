import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

def run_terminal_bot():
    print("Loading data and analyzing gold market...")
    
    # 1. Read data
    try:
        df = pd.read_csv('gold_macro_stationary.csv', index_col='Date', parse_dates=True)
    except FileNotFoundError:
        print("Error: 'gold_macro_stationary.csv' not found! Please place it next to this script.")
        return

    # 2. Prepare features and ML model
    df['Target_Return_5D'] = df['Close'].shift(-5) / df['Close'] - 1
    features = [
        'RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change',
        'DXY_Daily_Return', 'DXY_Weekly_Return', 
        'US10Y_Daily_Return', 'Dist_US10Y_SMA_20'
    ]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
    model.fit(df[features], df['Target_Return_5D'])
    
    latest_features = df[features].iloc[[-1]]
    pred_ret = model.predict(latest_features)[0]
    
    # 3. Get capital input from user
    try:
        capital = float(input("\nEnter your total wallet capital (in USD): "))
    except ValueError:
        print("Invalid input. Please enter a valid number.")
        return

    # 4. Calculate position weight and capital allocation
    weight = 1.0 + (pred_ret * 120)
    weight = np.clip(weight, 0.4, 1.6) # Limited between 40% and 160%
    
    allocation_percentage = round(weight * 100, 1)
    allocated_amount = round(capital * weight, 2)
    
    # 5. Determine signal direction
    signal_type = "LONG" if pred_ret > 0 else "SHORT"
    
    # 6. Print clean English output
    print("\n" + "=" * 45)
    print("🪙 AI Gold Signal Report")
    print("=" * 45)
    print(f"• Position Direction: {signal_type}")
    print(f"• Capital Allocation: {allocation_percentage}% of wallet")
    print(f"• Allocated Amount: ${allocated_amount}")
    print("=" * 45)

if __name__ == "__main__":
    run_terminal_bot()