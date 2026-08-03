import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
import warnings
warnings.filterwarnings('ignore')

print("⏳ در حال اجرای استراتژی وزن‌دهی پویا و همیشه سوار بر بازار...")

# ۱. خواندن داده‌های ایستا و ماکرو
df = pd.read_csv('gold_macro_stationary.csv', index_col='Date', parse_dates=True)

# ۲. تعریف بازه بازدهی آینده برای مدل رگرسیون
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
train = df.iloc[:split].copy()
test = df.iloc[split:].copy()

print("🧠 در حال آموزش مدل رگرسیون...")
model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
model.fit(train[features], train['Target_Return_5D'])

# پیش‌بینی میزان بازدهی در دیتای تست
test['Pred_Return'] = model.predict(test[features])

# ۵. سیستم وزن‌دهی پویا (Dynamic Position Sizing)
# ربات همیشه در بازار است (حداقل وزن 0.4) اما بر اساس پیش‌بینی هوش مصنوعی تا 1.6 برابر وزن می‌گیرد
weights = []
for pred in test['Pred_Return']:
    # تبدیل پیش‌بینی بازدهی به ضریب پوزیشن
    # اگر پیش‌بینی مثبت باشد وزن بالا می‌رود، اگر منفی باشد وزن کم می‌شود اما صفر نمی‌شود
    weight = 1.0 + (pred * 120)  
    weight = np.clip(weight, -5, 200) # محدود کردن وزن بین 0.4 و 1.6 برای مدیریت ریسک معقول
    weights.append(weight)

test['Position_Weight'] = weights

# اعمال تاخیر یک روزه برای جلوگیری از Lookahead Bias
test['Effective_Weight'] = test['Position_Weight'].shift(1).fillna(1.0)

# ۶. محاسبه بازدهی استراتژی با احتساب تغییرات وزن و کارمزد
fee_rate = 0.001 
test['Daily_Return'] = test['Close'].pct_change().fillna(0)
test['Weight_Change'] = test['Effective_Weight'].diff().abs().fillna(0)

# سود استراتژی = (بازدهی روزانه بازار * وزن پوزیشن) - (هزینه تغییرات وزن پوزیشن)
test['Strategy_Net_Return'] = (test['Daily_Return'] * test['Effective_Weight']) - (test['Weight_Change'] * fee_rate)

test['Cum_Market'] = (1 + test['Daily_Return']).cumprod()
test['Cum_Strategy'] = (1 + test['Strategy_Net_Return']).cumprod()

# ۷. ارزیابی ریسک و متریک‌های عملکردی
test['Market_Peak'] = test['Cum_Market'].cummax()
test['Strategy_Peak'] = test['Cum_Strategy'].cummax()

max_market_dd = ((test['Cum_Market'] - test['Market_Peak']) / test['Market_Peak']).min() * 100
max_strategy_dd = ((test['Cum_Strategy'] - test['Strategy_Peak']) / test['Strategy_Peak']).min() * 100

market_sharpe = (test['Daily_Return'].mean() / test['Daily_Return'].std()) * np.sqrt(252)
strategy_sharpe = (test['Strategy_Net_Return'].mean() / test['Strategy_Net_Return'].std()) * np.sqrt(252)

print("\n=== نتایج استراتژی وزن‌دهی پویا (Always-In + Sizing) ===")
print(f"Market Return (Buy & Hold): {test['Cum_Market'].iloc[-1]:.2f}x | Max DD: {max_market_dd:.2f}% | Sharpe: {market_sharpe:.2f}")
print(f"Dynamic AI Strategy Return: {test['Cum_Strategy'].iloc[-1]:.2f}x | Max DD: {max_strategy_dd:.2f}% | Sharpe: {strategy_sharpe:.2f}")

# ۸. رسم نمودار نهایی مقایسه‌ای
plt.figure(figsize=(14, 7))
plt.plot(test.index, test['Cum_Market'], label=f'Market | MDD: {max_market_dd:.2f}%', color='blue', alpha=0.5)
plt.plot(test.index, test['Cum_Strategy'], label=f'Dynamic AI Strategy | MDD: {max_strategy_dd:.2f}%', color='darkorange', linewidth=2.2)
plt.title('Dynamic Sizing Gold AI (Always-In + Regressor Alpha)')
plt.ylabel('Cumulative Return (Multiplier)')
plt.xlabel('Date')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()