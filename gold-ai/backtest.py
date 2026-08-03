import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# 1. خواندن داده‌ها
df = pd.read_csv('gold_stationary_features.csv', index_col=0)
df.index = pd.to_datetime(df.index, errors='coerce')
df = df[df.index.notnull()]
df = df.apply(pd.to_numeric, errors='coerce')
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# 2. تارگت 5 روزه
df['Future_5d_Return'] = df['Daily_Return'].shift(-1).rolling(window=5).sum()
df['Target'] = np.where(df['Future_5d_Return'] > 0, 1, 0)
df.dropna(inplace=True)

features = ['Daily_Return', 'Dist_SMA_20', 'Dist_SMA_50', 'Dist_EMA_20', 
            'RSI_14', 'BB_Width', 'Dist_BB_Upper', 'Volume_Change']
X = df[features]
y = df['Target']

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
df_test = df.iloc[split_idx:].copy()

# 3. آموزش مدل (جنگل تصادفی با عمق محدود برای جلوگیری از حفظ کردن دیتا)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# پیش‌بینی خام هوش مصنوعی
df_test['AI_Signal'] = model.predict(X_test)

# 4. اعمال فیلتر روند (Trend Filter)
# اگر هوش مصنوعی گفت بخر (1) یا قیمت در روند صعودی قوی بود (Dist_SMA_50 > 0)، پوزیشن خرید بگیر
df_test['Raw_Position'] = np.where((df_test['AI_Signal'] == 1) | (df_test['Dist_SMA_50'] > 0), 1, 0)

# شیفت دادن برای جلوگیری از تقلب (معامله در روز بعد انجام می‌شود)
df_test['Position'] = df_test['Raw_Position'].shift(1)
df_test['Position'].fillna(0, inplace=True) 

commission_rate = 0.001

df_test['Market_Return'] = df_test['Daily_Return']
df_test['Trades'] = df_test['Position'].diff().abs()
df_test['Trades'].fillna(0, inplace=True)

df_test['Strategy_Return_Gross'] = df_test['Position'] * df_test['Daily_Return']
df_test['Strategy_Return_Net'] = df_test['Strategy_Return_Gross'] - (df_test['Trades'] * commission_rate)

df_test['Cum_Market'] = (1 + df_test['Market_Return']).cumprod()
df_test['Cum_Strategy_Net'] = (1 + df_test['Strategy_Return_Net']).cumprod()

total_trades = df_test['Trades'].sum()

print("-" * 50)
print(f"Total Trades Executed by AI (With Trend Filter): {int(total_trades)}")
print(f"Total Market Return (Buy and Hold): {df_test['Cum_Market'].iloc[-1]:.2f}x")
print(f"Total AI Strategy Return (AFTER Fees): {df_test['Cum_Strategy_Net'].iloc[-1]:.2f}x")
print("-" * 50)

plt.figure(figsize=(12, 6))
plt.plot(df_test.index, df_test['Cum_Market'], label='Market (Buy & Hold)', color='blue')
plt.plot(df_test.index, df_test['Cum_Strategy_Net'], label='AI Strategy (Trend-Filtered)', color='green', linewidth=2)
plt.title('Gold AI vs Market (AI + Macro Trend Filter)')
plt.xlabel('Date')
plt.ylabel('Cumulative Return (Multiplier)')
plt.legend()
plt.grid(True)
plt.show()
