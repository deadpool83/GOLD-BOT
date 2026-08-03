import pandas as pd

print("⏳ در حال پردازش و ایستا کردن داده‌های کلان و تکنیکال...")

# خواندن داده‌های جدید حاوی متغیرهای کلان که در مرحله قبل ساختیم
df = pd.read_csv('gold_macro_data.csv', index_col='Date', parse_dates=True)

# ۱. ویژگی‌های ایستای مربوط به قیمت طلا 
df['Daily_Return'] = df['Close'].pct_change()
df['Dist_SMA_50'] = df['Close'] / df['SMA_50'] - 1

# ۲. مهندسی ویژگی برای متغیرهای اقتصاد کلان (بخش جدید و حیاتی)
# درصد تغییرات روزانه و هفتگی شاخص دلار آمریکا
df['DXY_Daily_Return'] = df['DXY'].pct_change()
df['DXY_Weekly_Return'] = df['DXY'].pct_change(5)

# درصد تغییرات اوراق قرضه و فاصله آن از میانگین ۲۰ روزه‌اش
df['US10Y_Daily_Return'] = df['US10Y'].pct_change()
df['US10Y_SMA_20'] = df['US10Y'].rolling(window=20).mean()
df['Dist_US10Y_SMA_20'] = df['US10Y'] / df['US10Y_SMA_20'] - 1

# ۳. ویژگی‌های نوسانی و تکنیکال طلا
df['BB_Width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_mid']
df['Dist_BB_upper'] = df['Close'] / df['BB_upper'] - 1

# ۴. درصد تغییرات حجم معاملات طلا
df['Volume_Change'] = df['Volume'].pct_change()

# حذف ردیف‌های خالی که به دلیل محاسبات شیفت‌دار ایجاد شده‌اند
df.dropna(inplace=True)

# ذخیره داده‌های نهایی و آماده برای آموزش هوش مصنوعی
df.to_csv('gold_macro_stationary.csv')
print("✅ ویژگی‌های ایستای پیشرفته با موفقیت ساخته شدند و در 'gold_macro_stationary.csv' ذخیره شدند.")