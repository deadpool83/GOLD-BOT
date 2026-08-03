import pandas as pd
import numpy as np

# 1. خواندن ایمن داده‌ها
# مستقیماً ستون اول را به عنوان ایندکس (تاریخ) می‌خوانیم
df = pd.read_csv('gold_historical_data.csv', index_col=0)

# تبدیل امنِ ایندکس به تاریخ: هر ردیف مزاحم مثل کلمه 'Date' تبدیل به مقدار خالی (NaT) می‌شود تا ارور ندهد
df.index = pd.to_datetime(df.index, errors='coerce')

# ردیف‌هایی که تاریخ نامعتبر داشتند را کلا حذف می‌کنیم
df = df[df.index.notnull()]

# تبدیل تمام ستون‌های دیگر به عدد (باز هم برای جلوگیری از خطاهای متنی)
df = df.apply(pd.to_numeric, errors='coerce')

# 2. محاسبه اندیکاتور میانگین متحرک ساده (SMA) و نمایی (EMA)
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

# 3. محاسبه اندیکاتور قدرت نسبی (RSI)
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).ewm(alpha=1/14, adjust=False).mean()
loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
rs = gain / loss
df['RSI_14'] = 100 - (100 / (1 + rs))

# 4. محاسبه باندهای بولینگر (Bollinger Bands)
df['BB_Mid'] = df['Close'].rolling(window=20).mean()
std = df['Close'].rolling(window=20).std()
df['BB_Upper'] = df['BB_Mid'] + (std * 2)
df['BB_Lower'] = df['BB_Mid'] - (std * 2)

# نام ستون ایندکس را به Date برمی‌گردانیم
df.index.name = 'Date'

# حذف ردیف‌هایی که به دلیل محاسبات خالی شده‌اند
df.dropna(inplace=True)

# 5. ذخیره داده‌های جدید
df.to_csv('gold_data_with_indicators.csv')
print("✅ داده‌ها با موفقیت پردازش، پاکسازی و در فایل gold_data_with_indicators.csv ذخیره شدند.")
