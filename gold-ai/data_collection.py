import yfinance as yf
import pandas as pd

def get_gold_data():
    print("Downloading Gold data...")
    # دریافت داده‌های آتی طلا (Gold Futures)
    df = yf.download("GC=F", start="2015-01-01", end="2026-08-01")
    
    if df.empty:
        print("No data fetched!")
        return None

    print("Calculating Technical Indicators manually...")
    
    # 1. محاسبه میانگین متحرک ساده ۵۰ روزه ($SMA_{50}$)
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # 2. محاسبه میانگین متحرک نمایی ۲۰۰ روزه ($EMA_{200}$)
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    
    # 3. محاسبه شاخص قدرت نسبی ۱۴ روزه ($RSI_{14}$)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    # 4. محاسبه باندهای بولینگر ۲۰ روزه ($Bollinger Bands$)
    df['BB_mid'] = df['Close'].rolling(window=20).mean()
    df['BB_std'] = df['Close'].rolling(window=20).std()
    df['BB_upper'] = df['BB_mid'] + (2 * df['BB_std'])
    df['BB_lower'] = df['BB_mid'] - (2 * df['BB_std'])

    # حذف داده‌های فاقد مقدار (NaN) که در روزهای ابتدایی ایجاد می‌شوند
    df.dropna(inplace=True)

    # ذخیره داده‌ها در یک فایل CSV
    df.to_csv("gold_historical_data.csv")
    print("Data successfully saved to 'gold_historical_data.csv'")
    
    return df

# اجرای تابع
data = get_gold_data()

if data is not None:
    print(data.tail())

