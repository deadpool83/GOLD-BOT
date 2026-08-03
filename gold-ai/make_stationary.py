import pandas as pd

# خواندن داده‌های قبلی
df = pd.read_csv('gold_data_with_indicators.csv', index_col='Date', parse_dates=True)

# 1. بازدهی روزانه (درصد تغییر قیمت نسبت به روز قبل)
df['Daily_Return'] = df['Close'].pct_change()

# 2. فاصله نسبی قیمت از میانگین‌ها (به جای قیمت خام)
df['Dist_SMA_20'] = df['Close'] / df['SMA_20'] - 1
df['Dist_SMA_50'] = df['Close'] / df['SMA_50'] - 1
df['Dist_EMA_20'] = df['Close'] / df['EMA_20'] - 1

# 3. عرض باندهای بولینگر (برای درک میزان نوسان و هیجان بازار)
df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Mid']

# 4. فاصله قیمت از باند بالای بولینگر
df['Dist_BB_Upper'] = df['Close'] / df['BB_Upper'] - 1

# 5. درصد تغییر حجم معاملات
df['Volume_Change'] = df['Volume'].pct_change()

# حذف ردیف‌های خالی (NaN) که به خاطر محاسبات جدید ایجاد شده‌اند
df.dropna(inplace=True)

# ذخیره در فایل جدید
df.to_csv('gold_stationary_features.csv')
print("ویژگی‌های ایستا (Stationary) ساخته شدند و در 'gold_stationary_features.csv' ذخیره شدند.")
