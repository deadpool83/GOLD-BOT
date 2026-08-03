import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
import warnings

# غیرفعال کردن هشدارهای اضافی
warnings.filterwarnings('ignore')

def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def run_interactive_bot():
    print("=========================================")
    print("🤖 Welcome to Gold AI Interactive Bot v2")
    print("=========================================")
    
    # -----------------------------------------
    # 1. انتخاب حالت کاربری (Mode Selection)
    # -----------------------------------------
    print("\nلطفا حالت کاربری خود را انتخاب کنید:")
    print("1: حالت ساده (Basic) - بدون اهرم، بدون فروش استقراضی (برای سرمایه‌گذاران عادی و اسپات)")
    print("2: حالت حرفه‌ای (Pro) - امکان تنظیم اهرم و فروش استقراضی (برای تریدرهای فیوچرز)")
    mode_choice = input("انتخاب شما (1 یا 2): ").strip()
    
    if mode_choice == '2':
        is_pro = True
        print("\n--- تنظیمات حالت حرفه‌ای ---")
        try:
            min_weight = float(input("حداقل وزن درگیری سرمایه (مثلا -0.5 برای Short یا 0.0): "))
            max_weight = float(input("حداکثر وزن درگیری سرمایه (مثلا 2.0 برای اهرم 2x یا 1.0): "))
        except ValueError:
            print("⚠️ مقدار نامعتبر! مقادیر پیش‌فرض حرفه‌ای (0.4 تا 1.6) اعمال شد.")
            min_weight, max_weight = 0.4, 1.6
    else:
        is_pro = False
        min_weight, max_weight = 0.0, 1.0 # قفل شده برای جلوگیری از اهرم و شورت
        
    # -----------------------------------------
    # 2. انتخاب تایم‌فریم (Timeframe Selection)
    # -----------------------------------------
    print("\nSelect Timeframe / انتخاب تایم‌فریم:")
    print("1: 1D (Daily)   - بهترین برای روند کلان (استفاده از داده‌های اقتصادی)")
    print("2: 1H (Hourly)  - بهترین برای معاملات نوسان‌گیری (Swing)")
    print("3: 1m (Minute)  - بهترین برای اسکالپ سریع")
    tf_choice = input("Enter choice (1/2/3): ").strip()

    if tf_choice == '1':
        interval = '1d'
        period = '2y'
        multiplier = 120
        use_macro = True
    elif tf_choice == '2':
        interval = '1h'
        period = '1mo'
        multiplier = 300
        use_macro = False
    else:
        interval = '1m'
        period = '5d'
        multiplier = 600
        use_macro = False

    # -----------------------------------------
    # 3. دریافت موجودی کاربر (Capital Input)
    # -----------------------------------------
    try:
        if is_pro:
            capital = float(input("\nEnter your total wallet capital (in USD): "))
        else:
            capital = float(input("\nموجودی کل شما (نقد + طلا) به دلار چقدر است؟: "))
    except ValueError:
        print("Invalid amount. Exiting.")
        return

    # -----------------------------------------
    # 4. دریافت داده‌ها و ساخت ویژگی‌ها
    # -----------------------------------------
    print(f"\n📥 Fetching {interval} data for Gold...")
    df = yf.download('GC=F', period=period, interval=interval, progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(subset=['Close'], inplace=True)
    
    # ویژگی‌های تکنیکال (Technical Features)
    df['RSI_14'] = calculate_rsi(df['Close'], 14)
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Dist_SMA_50'] = df['Close'] / df['SMA_50'] - 1
    
    # Bollinger Bands
    df['BB_middle'] = df['Close'].rolling(20).mean()
    df['BB_std'] = df['Close'].rolling(20).std()
    df['BB_upper'] = df['BB_middle'] + 2 * df['BB_std']
    df['BB_lower'] = df['BB_middle'] - 2 * df['BB_std']
    df['BB_Width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
    df['Dist_BB_upper'] = df['Close'] / df['BB_upper'] - 1
    
    df['Volume_Change'] = df['Volume'].pct_change()
    
    features = ['RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change']

    # داده‌های اقتصاد کلان (فقط برای روزانه)
    if use_macro:
        print("📥 Fetching Macro Data (DXY, US10Y)...")
        dxy = yf.download('DX-Y.NYB', period=period, interval=interval, progress=False)
        us10y = yf.download('^TNX', period=period, interval=interval, progress=False)
        
        if isinstance(dxy.columns, pd.MultiIndex): dxy.columns = dxy.columns.get_level_values(0)
        if isinstance(us10y.columns, pd.MultiIndex): us10y.columns = us10y.columns.get_level_values(0)
        
        df['DXY_Close'] = dxy['Close']
        df['US10Y_Close'] = us10y['Close']
        
        # پر کردن مقادیر خالی (Forward Fill)
        df['DXY_Close'] = df['DXY_Close'].ffill()
        df['US10Y_Close'] = df['US10Y_Close'].ffill()
        
        df['DXY_Daily_Return'] = df['DXY_Close'].pct_change()
        df['DXY_Weekly_Return'] = df['DXY_Close'].pct_change(5)
        df['US10Y_Daily_Return'] = df['US10Y_Close'].pct_change()
        df['US10Y_SMA_20'] = df['US10Y_Close'].rolling(20).mean()
        df['Dist_US10Y_SMA_20'] = df['US10Y_Close'] / df['US10Y_SMA_20'] - 1
        
        macro_features = ['DXY_Daily_Return', 'DXY_Weekly_Return', 'US10Y_Daily_Return', 'Dist_US10Y_SMA_20']
        features.extend(macro_features)

    # -----------------------------------------
    # 5. ساخت تارگت، پاک‌سازی و آموزش مدل
    # -----------------------------------------
    # پیش‌بینی بازده برای 5 دوره آینده
    df['Target_Return'] = df['Close'].shift(-5) / df['Close'] - 1
    
    # حذف داده‌های نامعتبر
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=features + ['Target_Return'], inplace=True)
    
    print("🧠 Training AI Model...")
    X = df[features]
    y = df['Target_Return']
    
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
    model.fit(X, y)
    
    # پیش‌بینی آخرین وضعیت بازار (آخرین ردیف داده‌ها)
    latest_features = df[features].iloc[[-1]]
    pred_ret = model.predict(latest_features)[0]
    
    # -----------------------------------------
    # 6. محاسبه وزن پوزیشن و استراتژی
    # -----------------------------------------
    raw_weight = 1.0 + (pred_ret * multiplier)
    
    # *** جادوی این نسخه: محدود کردن پوزیشن بر اساس انتخاب کاربر ***
    weight = np.clip(raw_weight, min_weight, max_weight)
    
    allocation_percentage = round(weight * 100, 1)
    allocated_amount = capital * weight
    current_price = df['Close'].iloc[-1]

    # -----------------------------------------
    # 7. چاپ خروجی بر اساس حالت انتخابی
    # -----------------------------------------
    if is_pro:
        # خروجی حالت حرفه‌ای
        signal_type = "LONG" if weight > 0 else ("SHORT" if weight < 0 else "FLAT (NO POSITION)")
        print("\n" + "="*45)
        print(f"📊 PRO MODE SIGNAL ({interval.upper()})")
        print("="*45)
        print(f"Last Price:       ${current_price:,.2f}")
        print(f"AI Prediction:    {'Bullish' if pred_ret > 0 else 'Bearish'} ({pred_ret*100:.3f}% over next 5 bars)")
        print(f"Signal Type:      {signal_type}")
        print(f"Suggested Weight: {weight:.2f}x ({allocation_percentage}%)")
        print(f"Position Value:   ${allocated_amount:,.2f}")
        print("="*45)
        
    else:
        # خروجی حالت ساده و کاربرپسند
        cash_amount = max(0, capital - allocated_amount) 
        
        print("\n" + "🌟 "*15)
        print(f"💡 پیشنهاد هوشمند (حالت ساده - تایم‌فریم {interval.upper()})")
        print("🌟 "*15)
        print(f"قیمت فعلی طلا: {current_price:,.2f} دلار")
        
        if pred_ret > 0.0005: # یک حاشیه امن کوچک برای مثبت بودن
            print("\n📈 تحلیل: هوش مصنوعی انتظار رشد قیمت طلا را دارد.")
        elif pred_ret < -0.0005:
            print("\n📉 تحلیل: هوش مصنوعی انتظار ریزش یا نوسان منفی طلا را دارد.")
        else:
            print("\n⚖️ تحلیل: بازار در حالت رنج (خنثی) قرار دارد.")
            
        print("\n💰 پیشنهاد برای تخصیص سرمایه شما:")
        print(f"🔸 سهم طلا: {allocated_amount:,.2f} دلار (حدود {allocation_percentage}%)")
        print(f"💵 سهم نقد (دلار): {cash_amount:,.2f} دلار (حدود {round(100 - allocation_percentage, 1)}%)")
        
        # ارائه توصیه کاربردی
        if weight >= 0.95:
            print("\n🎯 توصیه نهایی: شرایط برای خرید و نگهداری کامل طلا مناسب است.")
        elif weight <= 0.05:
            print("\n🚨 توصیه نهایی: ریسک بازار بالاست! پیشنهاد می‌شود کاملا نقد بمانید.")
        else:
            print(f"\n⚖️ توصیه نهایی: سبد خود را متعادل نگه دارید (بخشی طلا، بخشی دلار).")
        
        print("="*45)

if __name__ == "__main__":
    run_interactive_bot()
