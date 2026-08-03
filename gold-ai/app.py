import streamlit as st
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

# --- تنظیمات صفحه وب ---
st.set_page_config(page_title="Gold AI Bot", page_icon="🤖", layout="centered")

st.title("🤖 ربات هوشمند تحلیل طلا (Gold AI)")
st.markdown("این یک دستیار هوشمند برای تحلیل و تخصیص سرمایه در بازار طلاست.")
st.divider()

# --- 1. تنظیمات کاربری (بخش فرم ورودی) ---
col1, col2 = st.columns(2)

with col1:
    mode_choice = st.radio(
        "انتخاب حالت کاربری:",
        ("حالت ساده (Basic)", "حالت حرفه‌ای (Pro)"),
        help="حالت ساده برای خریداران فیزیکی و اسپات است. حالت حرفه‌ای برای تریدرهای فیوچرز (امکان Short و Leverage)."
    )

with col2:
    tf_choice = st.selectbox(
        "انتخاب تایم‌فریم:",
        ("1D (Daily) - کلان", "1H (Hourly) - نوسان‌گیری", "1m (Minute) - اسکالپ")
    )

is_pro = True if "Pro" in mode_choice else False

# گرفتن حداقل و حداکثر وزن در صورت انتخاب حالت حرفه ای
min_weight, max_weight = 0.0, 1.0
if is_pro:
    st.info("تنظیمات اهرم و فروش استقراضی (حالت حرفه‌ای):")
    col3, col4 = st.columns(2)
    with col3:
        min_weight = st.number_input("حداقل وزن (مثلا -0.5 برای Short)", value=0.4, step=0.1)
    with col4:
        max_weight = st.number_input("حداکثر وزن (مثلا 2.0 برای اهرم 2x)", value=1.6, step=0.1)

capital = st.number_input("موجودی کل شما به دلار ($):", min_value=10.0, value=1000.0, step=100.0)

# --- 2. دکمه اجرای تحلیل ---
if st.button("🚀 تحلیل و پیش‌بینی بازار", use_container_width=True, type="primary"):
    
    # تعیین پارامترهای تایم‌فریم
    if "1D" in tf_choice:
        interval, period, multiplier, use_macro = '1d', '2y', 120, True
    elif "1H" in tf_choice:
        interval, period, multiplier, use_macro = '1h', '1mo', 300, False
    else:
        interval, period, multiplier, use_macro = '1m', '5d', 600, False

    # یک نوار پیشرفت (Spinner) حین انجام محاسبات
    with st.spinner(f'در حال دریافت داده‌های {interval} و آموزش هوش مصنوعی... لطفا صبر کنید.'):
        
        # دریافت داده ها
        df = yf.download('GC=F', period=period, interval=interval, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.dropna(subset=['Close'], inplace=True)
        
        # محاسبه ویژگی ها
        df['RSI_14'] = calculate_rsi(df['Close'], 14)
        df['SMA_50'] = df['Close'].rolling(50).mean()
        df['Dist_SMA_50'] = df['Close'] / df['SMA_50'] - 1
        
        df['BB_middle'] = df['Close'].rolling(20).mean()
        df['BB_std'] = df['Close'].rolling(20).std()
        df['BB_upper'] = df['BB_middle'] + 2 * df['BB_std']
        df['BB_lower'] = df['BB_middle'] - 2 * df['BB_std']
        df['BB_Width'] = (df['BB_upper'] - df['BB_lower']) / df['BB_middle']
        df['Dist_BB_upper'] = df['Close'] / df['BB_upper'] - 1
        df['Volume_Change'] = df['Volume'].pct_change()
        
        features = ['RSI_14', 'Dist_SMA_50', 'BB_Width', 'Dist_BB_upper', 'Volume_Change']

        # اقتصاد کلان
        if use_macro:
            dxy = yf.download('DX-Y.NYB', period=period, interval=interval, progress=False)
            us10y = yf.download('^TNX', period=period, interval=interval, progress=False)
            if isinstance(dxy.columns, pd.MultiIndex): dxy.columns = dxy.columns.get_level_values(0)
            if isinstance(us10y.columns, pd.MultiIndex): us10y.columns = us10y.columns.get_level_values(0)
            
            df['DXY_Close'] = dxy['Close'].ffill()
            df['US10Y_Close'] = us10y['Close'].ffill()
            df['DXY_Daily_Return'] = df['DXY_Close'].pct_change()
            df['DXY_Weekly_Return'] = df['DXY_Close'].pct_change(5)
            df['US10Y_Daily_Return'] = df['US10Y_Close'].pct_change()
            df['US10Y_SMA_20'] = df['US10Y_Close'].rolling(20).mean()
            df['Dist_US10Y_SMA_20'] = df['US10Y_Close'] / df['US10Y_SMA_20'] - 1
            
            features.extend(['DXY_Daily_Return', 'DXY_Weekly_Return', 'US10Y_Daily_Return', 'Dist_US10Y_SMA_20'])

        # آموزش مدل
        df['Target_Return'] = df['Close'].shift(-5) / df['Close'] - 1
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(subset=features + ['Target_Return'], inplace=True)
        
        X = df[features]
        y = df['Target_Return']
        
        model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, random_state=42)
        model.fit(X, y)
        
        latest_features = df[features].iloc[[-1]]
        pred_ret = model.predict(latest_features)[0]
        
        # محاسبه تخصیص
        raw_weight = 1.0 + (pred_ret * multiplier)
        weight = np.clip(raw_weight, min_weight, max_weight)
        
        allocation_percentage = round(weight * 100, 1)
        allocated_amount = capital * weight
        current_price = df['Close'].iloc[-1]
        
    # --- 3. نمایش نتایج در وب ---
    st.divider()
    st.subheader("📊 نتایج تحلیل")
    
    # نمایش قیمت فعلی و پیش‌بینی با ویجت Metric
    col_res1, col_res2 = st.columns(2)
    col_res1.metric(label="قیمت فعلی طلا (انس)", value=f"${current_price:,.2f}")
    col_res2.metric(label="پیش‌بینی بازدهی (5 کندل بعد)", value=f"{pred_ret*100:.3f}%")

    if is_pro:
        signal_type = "LONG 🟢" if weight > 0 else ("SHORT 🔴" if weight < 0 else "FLAT ⚪")
        st.write(f"**نوع سیگنال:** {signal_type}")
        st.write(f"**ضریب پیشنهادی درگیری سرمایه:** {weight:.2f}x")
        st.info(f"حجم پوزیشن پیشنهادی: **${allocated_amount:,.2f}**")
    else:
        cash_amount = max(0, capital - allocated_amount) 
        if pred_ret > 0.0005:
            st.success("📈 **تحلیل:** هوش مصنوعی انتظار رشد قیمت طلا را دارد.")
        elif pred_ret < -0.0005:
            st.error("📉 **تحلیل:** هوش مصنوعی انتظار ریزش یا نوسان منفی طلا را دارد.")
        else:
            st.warning("⚖️ **تحلیل:** بازار در حالت رنج (خنثی) قرار دارد.")
            
        st.write("💰 **پیشنهاد برای تخصیص سبد شما:**")
        st.progress(int(min(allocation_percentage, 100))) # نوار گرافیکی سبد
        st.write(f"🔸 **سهم طلا:** ${allocated_amount:,.2f} (حدود {allocation_percentage}%)")
        st.write(f"💵 **سهم نقد (دلار):** ${cash_amount:,.2f} (حدود {round(100 - allocation_percentage, 1)}%)")
        
        if weight >= 0.95:
            st.info("🎯 **توصیه نهایی:** شرایط برای خرید و نگهداری کامل طلا مناسب است.")
        elif weight <= 0.05:
            st.info("🚨 **توصیه نهایی:** ریسک بازار بالاست! پیشنهاد می‌شود کاملا نقد بمانید.")
        else:
            st.info("⚖️ **توصیه نهایی:** سبد خود را متعادل نگه دارید (بخشی طلا، بخشی دلار).")
