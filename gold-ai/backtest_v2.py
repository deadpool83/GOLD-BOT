import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

# ۱. خواندن داده‌ها
df = pd.read_csv('gold_data_with_indicators.csv')
df.set_index('Date', inplace=True)
df.index = pd.to_datetime(df.index)

# ۲. ویژگی‌های جدید (مقاوم در برابر شکست سقف‌های تاریخی)
df['Ret_5'] = df['Close'].pct_change(5)   # بازدهی هفته اخیر
df['Ret_20'] = df['Close'].pct_change(20) # بازدهی ماه اخیر
df['Vol_20'] = df['Close'].pct_change().rolling(20).std()

# تشخیص رژیم بازار (آیا در یک سوپر-ترند صعودی هستیم؟)
df['SMA_50'] = df['Close'].rolling(50).mean()
df['SMA_200'] = df['Close'].rolling(200).mean()
df['Bull_Regime'] = np.where((df['Close'] > df['SMA_50']) & (df['SMA_50'] > df['SMA_200']), 1, 0)

df.replace([np.inf, -np.inf], np.nan, inplace=True)

# ۳. تعریف هدف: آیا ۱۰ روز آینده صعودی است؟
lookahead = 10
df['Future_Ret'] = df['Close'].shift(-lookahead) / df['Close'] - 1
df['Target'] = np.where(df['Future_Ret'] > 0.005, 1, 0) # حداقل نیم درصد رشد

df.dropna(inplace=True)

# ویژگی‌های مدل
features = ['Ret_5', 'Ret_20', 'Vol_20', 'RSI_14', 'Bull_Regime']

# ۴. تقسیم داده‌ها
split = int(len(df) * 0.8)
train = df.iloc[:split]
test = df.iloc[split:].copy()

# ۵. آموزش مدل
model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(train[features], train['Target'])

test['Prob_Up'] = model.predict_proba(test[features])[:, 1]

# ۶. منطق ورود/خروج ترکیبی (AI + Regime)
positions = []
current_pos = 0

for i in range(len(test)):
    prob = test['Prob_Up'].iloc[i]
    bull_regime = test['Bull_Regime'].iloc[i]
    
    # اگر بازار شدیدا صعودی است (رژیم گاوی)، ربات با اطمینان کمتری هم وارد می‌شود (آسان‌گیری)
    entry_threshold = 0.50 if bull_regime == 1 else 0.60
    exit_threshold = 0.40
    
    if current_pos == 0 and prob > entry_threshold:
        current_pos = 1
    elif current_pos == 1 and prob < exit_threshold and bull_regime == 0:
        # فقط در صورتی خارج شو که هم اطمینان افت کرده باشد و هم ساختار صعودی بازار شکسته باشد
        current_pos = 0
        
    positions.append(current_pos)

test['Signal'] = positions
test['Position'] = test['Signal'].shift(1).fillna(0)

# ۷. محاسبه بازدهی
test['Daily_Return'] = test['Close'].pct_change().fillna(0)
test['Trades'] = test['Position'].diff().fillna(0).abs()

fee_rate = 0.001
test['Strategy_Net_Return'] = (test['Daily_Return'] * test['Position']) - (test['Trades'] * fee_rate)

test['Cum_Market'] = (1 + test['Daily_Return']).cumprod()
test['Cum_Strategy'] = (1 + test['Strategy_Net_Return']).cumprod()

# ۸. رسم نمودار
total_trades = test['Trades'].sum()
print(f"Total Trades Executed: {int(total_trades)}")
print(f"Total Market Return: {test['Cum_Market'].iloc[-1]:.2f}x")
print(f"Total AI Strategy Return: {test['Cum_Strategy'].iloc[-1]:.2f}x")

plt.figure(figsize=(12, 6))
plt.plot(test.index, test['Cum_Market'], label='Market (Buy & Hold)', color='blue')
plt.plot(test.index, test['Cum_Strategy'], label='AI Strategy (Regime Filter + ML)', color='green', linewidth=2)
plt.title('Gold AI vs Market (Bull Regime Empowered)')
plt.ylabel('Cumulative Return (Multiplier)')
plt.xlabel('Date')
plt.legend()
plt.grid(True)
plt.show()
