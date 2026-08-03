import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

# ۱. خواندن داده‌های یکپارچه (حاوی ویژگی‌های ایستا)
# در اینجا از فایلی که در مرحله make_stationary ساخته شد استفاده می‌کنیم
df = pd.read_csv('gold_stationary_features.csv', index_col='Date', parse_dates=True)

# ۲. اضافه کردن ویژگی‌های سری زمانی و رژیم بازار که در بک‌تست قبلی بود
df['Ret_5'] = df['Close'].pct_change(5)
df['Ret_20'] = df['Close'].pct_change(20)
df['Vol_20'] = df['Close'].pct_change().rolling(20).std()

# محاسبه مجدد SMA_200 برای تعیین رژیم بلندمدت (چون در فایل ایستا نبود)
df['SMA_200'] = df['Close'].rolling(200).mean()
# فیلتر رژیم صعودی بسیار قوی
df['Bull_Regime'] = np.where((df['Close'] > df['SMA_50']) & (df['SMA_50'] > df['SMA_200']), 1, 0)

# پاکسازی مقادیر بی‌نهایت احتمالی
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# ۳. اصلاح تارگت: پیش‌بینی بازدهی ۱ روز آینده (چون استراتژی روزانه است)
lookahead = 1
df['Future_Ret'] = df['Close'].shift(-lookahead) / df['Close'] - 1

# آستانه سود 0.1% برای کندل یک روزه (به جای 0.5% برای 10 روز)
df['Target'] = np.where(df['Future_Ret'] > 0.001, 1, 0) 

df.dropna(inplace=True)

# تجمیع ویژگی‌های مدل (ترکیب ویژگی‌های ایستا و تکنیکال)
features = [
    'Ret_5', 'Ret_20', 'Vol_20', 'RSI_14', 'Bull_Regime',
    'Dist_SMA_20', 'Dist_SMA_50', 'Dist_EMA_20', 
    'BB_Width', 'Dist_BB_Upper', 'Volume_Change'
]

# ۴. تقسیم داده‌ها به آموزش و تست (۸۰ به ۲۰)
split = int(len(df) * 0.8)
train = df.iloc[:split]
test = df.iloc[split:].copy()

# ۵. آموزش مدل با Gradient Boosting
model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(train[features], train['Target'])

# گرفتن پیش‌بینی احتمالات روی دیتای تست
test['Prob_Up'] = model.predict_proba(test[features])[:, 1]

# ۶. منطق ورود/خروج ترکیبی (هوش مصنوعی + فیلتر رژیم)
positions = []
current_pos = 0

for i in range(len(test)):
    prob = test['Prob_Up'].iloc[i]
    bull_regime = test['Bull_Regime'].iloc[i]
    
    # آستانه‌ها برای تارگت ۱ روزه تنظیم شده‌اند (حساسیت بالاتر)
    entry_threshold = 0.52 if bull_regime == 1 else 0.55
    exit_threshold = 0.48
    
    if current_pos == 0 and prob > entry_threshold:
        current_pos = 1
    elif current_pos == 1 and prob < exit_threshold and bull_regime == 0:
        # خروج محافظه‌کارانه: فقط وقتی که احتمال ریزش بالاست و رژیم صعودی هم شکسته
        current_pos = 0
        
    positions.append(current_pos)

test['Signal'] = positions
# اعمال تاخیر ۱ روزه برای واقع‌گرایی (خرید با قیمت بسته شدن امروز برای فردا)
test['Position'] = test['Signal'].shift(1).fillna(0)

# ۷. محاسبه بازدهی و لحاظ کردن کمیسیون
test['Daily_Return'] = test['Close'].pct_change().fillna(0)
test['Trades'] = test['Position'].diff().fillna(0).abs()

fee_rate = 0.001 # 0.1% کارمزد و اسپرد
test['Strategy_Net_Return'] = (test['Daily_Return'] * test['Position']) - (test['Trades'] * fee_rate)

test['Cum_Market'] = (1 + test['Daily_Return']).cumprod()
test['Cum_Strategy'] = (1 + test['Strategy_Net_Return']).cumprod()

# --- بخش جدید: محاسبه معیارهای مدیریت ریسک ---
# محاسبه Maximum Drawdown
test['Market_Peak'] = test['Cum_Market'].cummax()
test['Strategy_Peak'] = test['Cum_Strategy'].cummax()

market_dd = (test['Cum_Market'] - test['Market_Peak']) / test['Market_Peak']
strategy_dd = (test['Cum_Strategy'] - test['Strategy_Peak']) / test['Strategy_Peak']

max_market_dd = market_dd.min() * 100
max_strategy_dd = strategy_dd.min() * 100

# محاسبه Sharpe Ratio (سالانه شده - فرض نرخ بدون ریسک 0)
market_sharpe = (test['Daily_Return'].mean() / test['Daily_Return'].std()) * np.sqrt(252)
strategy_sharpe = (test['Strategy_Net_Return'].mean() / test['Strategy_Net_Return'].std()) * np.sqrt(252)

# ۸. چاپ نتایج و رسم نمودار
total_trades = test['Trades'].sum()
print("\n=== نتایج بک‌تست یکپارچه هوش مصنوعی ===")
print(f"تعداد کل معاملات (Total Trades): {int(total_trades)}")
print(f"بازدهی استراتژی خرید و نگهداری بازار: {test['Cum_Market'].iloc[-1]:.2f}x")
print(f"بازدهی خالص ربات هوش مصنوعی: {test['Cum_Strategy'].iloc[-1]:.2f}x")
print("-" * 40)
print(f"بیشترین افت سرمایه بازار (Market Max Drawdown): {max_market_dd:.2f}%")
print(f"بیشترین افت سرمایه ربات (AI Max Drawdown): {max_strategy_dd:.2f}%")
print(f"نسبت شارپ بازار (Market Sharpe Ratio): {market_sharpe:.2f}")
print(f"نسبت شارپ ربات (AI Sharpe Ratio): {strategy_sharpe:.2f}")

plt.figure(figsize=(14, 7))
plt.plot(test.index, test['Cum_Market'], label=f'Market (Buy & Hold) | MDD: {max_market_dd:.2f}%', color='blue', alpha=0.7)
plt.plot(test.index, test['Cum_Strategy'], label=f'AI Strategy | MDD: {max_strategy_dd:.2f}%', color='green', linewidth=2)
plt.title('Advanced Gold AI Strategy vs Market (with Stationary Features)')
plt.ylabel('Cumulative Return (Multiplier)')
plt.xlabel('Date')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()