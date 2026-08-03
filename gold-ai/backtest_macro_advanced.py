import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

print("⏳ در حال پردازش داده‌ها برای مدل رگرسیون کوانت...")

# ۱. خواندن داده‌های ایستا و ماکرو
df = pd.read_csv('gold_macro_stationary.csv', index_col='Date', parse_dates=True)

# ۲. تغییر رویکرد: پیش‌بینی مقدار بازدهی ۵ روز آینده (به صورت پیوسته/Regressor)
df['Target_Return_5D'] = df['Close'].shift(-5) / df['Close'] - 1

# ۳. انتخاب ویژگی‌های ترکیبی (تکنیکال + اقتصاد کلان)
features = [
    'RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change',
    'DXY_Daily_Return', 'DXY_Weekly_Return', 
    'US10Y_Daily_Return', 'Dist_US10Y_SMA_20'
]

# پاکسازی مقادیر بی‌نهایت و خالی
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# ۴. تقسیم داده‌ها (۸۰ درصد آموزش، ۲۰ درصد تست)
split = int(len(df) * 0.8)
train = df.iloc[:split]
test = df.iloc[split:].copy()

print("🧠 در حال آموزش مدل رگرسیون هوش مصنوعی...")
# استفاده از Regressor به جای Classifier برای پیش‌بینی دقیق مقدار بازدهی
model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
model.fit(train[features], train['Target_Return_5D'])

# پیش‌بینی میزان بازدهی در دیتای تست
test['Pred_Return'] = model.predict(test[features])

# ۵. منطق معاملاتی پویا بر اساس پیش‌بینی بازدهی
positions = []
current_pos = 0

for i in range(len(test)):
    pred_ret = test['Pred_Return'].iloc[i]
    
    # اگر مدل پیش‌بینی کند که بازار بیش از 0.2% سود دارد، وارد پوزیشن خرید شو
    if current_pos == 0 and pred_ret > 0.002:
        current_pos = 1
    # اگر مدل پیش‌بینی افت یا رکود کرد، از بازار خارج شو
    elif current_pos == 1 and pred_ret < -0.001:
        current_pos = 0
        
    positions.append(current_pos)

test['Signal'] = positions
test['Position'] = test['Signal'].shift(1).fillna(0)

# ۶. محاسبه بازدهی، کارمزد و لغزش (Slippage)
fee_rate = 0.001 
test['Daily_Return'] = test['Close'].pct_change().fillna(0)
test['Trades'] = test['Position'].diff().fillna(0).abs()
test['Strategy_Net_Return'] = (test['Daily_Return'] * test['Position']) - (test['Trades'] * fee_rate)

test['Cum_Market'] = (1 + test['Daily_Return']).cumprod()
test['Cum_Strategy'] = (1 + test['Strategy_Net_Return']).cumprod()

# ۷. ارزیابی ریسک و مدیریت سرمایه
test['Market_Peak'] = test['Cum_Market'].cummax()
test['Strategy_Peak'] = test['Cum_Strategy'].cummax()

max_market_dd = ((test['Cum_Market'] - test['Market_Peak']) / test['Market_Peak']).min() * 100
max_strategy_dd = ((test['Cum_Strategy'] - test['Strategy_Peak']) / test['Strategy_Peak']).min() * 100

market_sharpe = (test['Daily_Return'].mean() / test['Daily_Return'].std()) * np.sqrt(252)
strategy_sharpe = (test['Strategy_Net_Return'].mean() / test['Strategy_Net_Return'].std()) * np.sqrt(252)

print("\n=== نتایج بک‌تست مدل رگرسیون کوانت طلا ===")
print(f"Total Trades Executed: {int(test['Trades'].sum())}")
print(f"Market Return (Buy & Hold): {test['Cum_Market'].iloc[-1]:.2f}x | Max DD: {max_market_dd:.2f}% | Sharpe: {market_sharpe:.2f}")
print(f"AI Strategy Return: {test['Cum_Strategy'].iloc[-1]:.2f}x | Max DD: {max_strategy_dd:.2f}% | Sharpe: {strategy_sharpe:.2f}")

# ۸. رسم نمودار نهایی
plt.figure(figsize=(14, 7))
plt.plot(test.index, test['Cum_Market'], label=f'Market | MDD: {max_market_dd:.2f}%', color='blue', alpha=0.6)
plt.plot(test.index, test['Cum_Strategy'], label=f'Quant Regressor AI | MDD: {max_strategy_dd:.2f}%', color='purple', linewidth=2)
plt.title('Institutional-Grade Gold AI (Quant Regressor + Macro Alpha)')
plt.ylabel('Cumulative Return (Multiplier)')
plt.xlabel('Date')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()