import yfinance as yf
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

def get_advanced_gold_data():
    print("⏳ در حال دریافت داده‌های طلا و اقتصاد کلان...")
    
    # ۱. دریافت داده‌های آتی طلا (Gold Futures)
    gold = yf.download("GC=F", start="2015-01-01", end="2026-08-01")
    if gold.empty:
        print("❌ خطا در دریافت داده‌های طلا!")
        return None
    
    # ساخت دیتابیس اصلی با قیمت بسته شدن و حجم طلا
    df = pd.DataFrame()
    df['Close'] = gold['Close']
    df['Volume'] = gold['Volume']
    
    # ۲. دریافت شاخص قدرت دلار (US Dollar Index)
    dxy = yf.download("DX-Y.NYB", start="2015-01-01", end="2026-08-01")
    df['DXY'] = dxy['Close']
    
    # ۳. دریافت بازدهی اوراق قرضه ۱۰ ساله آمریکا (US 10-Year Yield)
    us10y = yf.download("^TNX", start="2015-01-01", end="2026-08-01")
    df['US10Y'] = us10y['Close']
    
    # ۴. همگام‌سازی داده‌ها: پر کردن روزهایی که یکی از بازارها (مثلا اوراق) تعطیل بوده با قیمت روز قبل
    df.ffill(inplace=True)
    
    print("📈 در حال محاسبه اندیکاتورهای تکنیکال...")
    
    # اندیکاتورهای تکنیکال کلاسیک
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    
    # محاسبه RSI_14
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    # محاسبه باندهای بولینگر
    df['BB_mid'] = df['Close'].rolling(window=20).mean()
    df['BB_std'] = df['Close'].rolling(window=20).std()
    df['BB_upper'] = df['BB_mid'] + (2 * df['BB_std'])
    df['BB_lower'] = df['BB_mid'] - (2 * df['BB_std'])

    # ۵. پاکسازی و ذخیره
    df.dropna(inplace=True)
    df.to_csv("gold_macro_data.csv")
    print("✅ داده‌های ترکیبی با موفقیت در فایل 'gold_macro_data.csv' ذخیره شدند.")
    
    return df

# اجرای تابع و نمایش چند ردیف آخر
data = get_advanced_gold_data()
if data is not None:
    print("\nنمونه‌ای از داده‌های جدید (ترکیب طلا، دلار و اوراق):")
    print(data[['Close', 'DXY', 'US10Y', 'RSI_14']].tail())