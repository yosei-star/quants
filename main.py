import requests
import yfinance as yf
import pandas as pd
import numpy as np
import os
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.mixture import GaussianMixture
import lightgbm as lgb

# ==========================================
# ⚙️ CONFIGURATION (Settings)
# ==========================================
# Webhook URL is loaded from GitHub Secrets (Safe for Public Repo)
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

CAPITAL = 100000    # Initial Capital (JPY)
BASE_RISK = 0.05    # Base Risk per Trade (5%)
ADX_THRESHOLD = 25  # Trend Strength Threshold
AI_THRESHOLD = 0.60 # AI Confidence Threshold

# ★ Global Asset Universe (Candidates)
CANDIDATES = {
    # US Tech
    "NVIDIA":   {"ticker": "NVDA",   "name": "🇺🇸NVIDIA",   "market": "US"},
    "Tesla":    {"ticker": "TSLA",   "name": "🇺🇸Tesla",    "market": "US"},
    "Apple":    {"ticker": "AAPL",   "name": "🇺🇸Apple",    "market": "US"},
    "Microsoft":{"ticker": "MSFT",   "name": "🇺🇸Microsoft","market": "US"},
    "Palantir": {"ticker": "PLTR",   "name": "🇺🇸Palantir", "market": "US"},
    
    # Japan Leaders
    "Lasertec": {"ticker": "6920.T", "name": "🇯🇵レーザー", "market": "JP"},
    "SBG":      {"ticker": "9984.T", "name": "🇯🇵SBG",      "market": "JP"},
    "MUFG":     {"ticker": "8306.T", "name": "🇯🇵三菱UFJ",  "market": "JP"},
    "Hitachi":  {"ticker": "6501.T", "name": "🇯🇵日立",     "market": "JP"},
    "MHI":      {"ticker": "7011.T", "name": "🇯🇵三菱重工", "market": "JP"},
    
    # Global & Commodities
    "TSMC":     {"ticker": "TSM",    "name": "🇹🇼TSMC",     "market": "US"},
    "India":    {"ticker": "EPI",    "name": "🇮🇳インド株", "market": "US"},
    "Gold":     {"ticker": "1540.T", "name": "🥇純金信託", "market": "JP"},
    "Bitcoin":  {"ticker": "BTC-USD","name": "₿ ビットコイン", "market": "US"}
}

# ★ Current Holdings (Reset to 0 for Public Release)
# When you actually hold stocks, update this manually in your private environment.
HOLDINGS = {
    # Example: "NVIDIA": 1, "Gold": 5
}

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
tf.get_logger().setLevel('ERROR')
# ==========================================

# --- 1. Regime Detection (GMM) ---
def detect_market_regime():
    """Analyze S&P500 to classify market regime using GMM."""
    try:
        df = yf.download("^GSPC", period="2y", progress=False, auto_adjust=True)
        if len(df) < 100: return ("Unknown", 1.0)

        df['Return'] = df['Close'].pct_change()
        df['Vol'] = df['Close'].rolling(20).std()
        data = df[['Return', 'Vol']].dropna()

        gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
        gmm.fit(data)
        
        current_state = gmm.predict(data.iloc[[-1]])[0]
        means = gmm.means_
        ranking = np.argsort(means[:, 0])[::-1] 
        rank = np.where(ranking == current_state)[0][0]
        
        if rank == 0: return ("🟢 Stable/Bull", 1.0)
        elif rank == 1: return ("🟡 Unstable", 0.5)
        else: return ("🔴 Bear/Crash", 0.0)
            
    except:
        return ("⚪️ Error (Default)", 0.5)

# --- 2. Technical Indicators ---
def calculate_technical(df):
    df = df.copy()
    # ADX
    df['tr0'] = abs(df['High'] - df['Low'])
    df['tr1'] = abs(df['High'] - df['Close'].shift())
    df['tr2'] = abs(df['Low'] - df['Close'].shift())
    df['tr'] = df[['tr0', 'tr1', 'tr2']].max(axis=1)
    df['up'] = df['High'] - df['High'].shift()
    df['down'] = df['Low'].shift() - df['Low']
    df['plus_dm'] = np.where((df['up'] > df['down']) & (df['up'] > 0), df['up'], 0)
    df['minus_dm'] = np.where((df['down'] > df['up']) & (df['down'] > 0), df['down'], 0)
    alpha = 1 / 14
    tr_smooth = df['tr'].ewm(alpha=alpha, adjust=False).mean()
    plus_smooth = pd.Series(df['plus_dm']).ewm(alpha=alpha, adjust=False).mean()
    minus_smooth = pd.Series(df['minus_dm']).ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100 * (plus_smooth / tr_smooth)
    minus_di = 100 * (minus_smooth / tr_smooth)
    dx = 100 * abs((plus_di - minus_di) / (plus_di + minus_di))
    df['ADX'] = dx.ewm(alpha=alpha, adjust=False).mean()

    # Bollinger Bands
    df['BB_Mid'] = df['Close'].rolling(20).mean()
    df['BB_Std'] = df['Close'].rolling(20).std()
    df['BB_Width'] = ((df['BB_Mid'] + 2*df['BB_Std']) - (df['BB_Mid'] - 2*df['BB_Std'])) / df['BB_Mid']
    return df

# --- 3. AI Brains (LightGBM, LSTM, CNN) ---
def predict_lgbm(df):
    try:
        df = df.copy()
        df['Return'] = df['Close'].pct_change()
        df['Vol'] = df['Close'].rolling(5).std()
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if len(df) < 100: return 0.5
        
        features = ['Return', 'Vol', 'ADX', 'BB_Width']
        X = df[features]
        y = df['Target']
        
        train_data = lgb.Dataset(X.iloc[:-1], label=y.iloc[:-1])
        params = {'objective':'binary', 'metric':'binary_logloss', 'verbosity':-1, 'boosting_type':'gbdt', 'seed':42}
        model = lgb.train(params, train_data, num_boost_round=50)
        return model.predict(X.iloc[[-1]])[0]
    except: return 0.5

def predict_lstm(df):
    try:
        df = df.copy()
        df['Return'] = df['Close'].pct_change()
        df = df.dropna()
        if len(df) < 300: return 0.5
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(df[['Return']].values)
        target = (df['Close'].shift(-1) > df['Close']).astype(int).values[:-1]
        scaled_data = scaled_data[:-1]
        look_back = 60
        X, y = [], []
        for i in range(look_back, len(scaled_data)):
            X.append(scaled_data[i-look_back:i])
            y.append(target[i])
        X, y = np.array(X), np.array(y)
        model = Sequential()
        model.add(LSTM(50, input_shape=(look_back, 1)))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer='adam', loss='binary_crossentropy')
        model.fit(X, y, epochs=5, batch_size=32, verbose=0)
        latest = scaler.transform(df[['Return']].iloc[-look_back:].values).reshape(1, look_back, 1)
        return float(model.predict(latest, verbose=0)[0][0])
    except: return 0.5

def predict_cnn(df):
    try:
        df = df.copy()
        df['Return'] = df['Close'].pct_change()
        df = df.dropna()
        if len(df) < 300: return 0.5
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(df[['Return']].values)
        target = (df['Close'].shift(-1) > df['Close']).astype(int).values[:-1]
        scaled_data = scaled_data[:-1]
        look_back = 30
        X, y = [], []
        for i in range(look_back, len(scaled_data)):
            X.append(scaled_data[i-look_back:i])
            y.append(target[i])
        X, y = np.array(X), np.array(y)
        model = Sequential()
        model.add(Conv1D(32, 3, activation='relu', input_shape=(look_back, 1)))
        model.add(MaxPooling1D(2))
        model.add(Flatten())
        model.add(Dense(50, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer='adam', loss='binary_crossentropy')
        model.fit(X, y, epochs=5, batch_size=32, verbose=0)
        latest = scaler.transform(df[['Return']].iloc[-look_back:].values).reshape(1, look_back, 1)
        return float(model.predict(latest, verbose=0)[0][0])
    except: return 0.5

# --- 4. Portfolio Optimization (Sortino) ---
def optimize_portfolio_sortino(prices_df):
    returns = prices_df.pct_change().dropna()
    mean_returns = returns.mean()
    num_assets = len(prices_df.columns)
    
    def negative_sortino(weights):
        weights = np.array(weights)
        portfolio_return = np.sum(mean_returns * weights) * 252
        portfolio_daily_ret = returns.dot(weights)
        downside_ret = portfolio_daily_ret[portfolio_daily_ret < 0]
        downside_std = downside_ret.std() * np.sqrt(252)
        if downside_std == 0: return 0
        return -portfolio_return / downside_std

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(num_assets))
    init_guess = num_assets * [1. / num_assets,]
    
    try:
        result = minimize(negative_sortino, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        return result.x
    except: return [1.0/num_assets] * num_assets

def send_discord_notify(content):
    if not DISCORD_WEBHOOK_URL: return
    try: requests.post(DISCORD_WEBHOOK_URL, json={"content": content})
    except: pass

def main():
    print("Regime Master AI Analysis Started...")
    
    try:
        usdjpy = float(yf.download("USDJPY=X", period="5d", progress=False)['Close'].iloc[-1])
    except:
        usdjpy = 150.0

    # Regime Detection
    regime_name, risk_multiplier = detect_market_regime()
    current_risk_pct = BASE_RISK * risk_multiplier
    
    msg = f"**📅 AI Market Regime (Ver 14.0)**\n"
    msg += f"Regime: `{regime_name}`\n"
    msg += f"Risk Allowed: `{BASE_RISK*100}%` → **`{current_risk_pct*100:.1f}%`**\n"
    msg += f"Capital: `{CAPITAL:,} JPY` | USD/JPY: `{usdjpy:.1f}`\n━━━━━━━━━━━━━━\n"
    
    if risk_multiplier == 0:
        msg += "\n⚠️ **BEAR MARKET DETECTED: CASH IS KING**\n"
        msg += "System halted. No new positions.\n"
        send_discord_notify(msg)
        return

    candidates_data = []
    price_history = pd.DataFrame()
    
    print("Scanning candidates...")
    for key, params in CANDIDATES.items():
        try:
            df = yf.download(params['ticker'], period="2y", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df = df.xs(params['ticker'], axis=1, level=1, drop_level=True)
            if len(df) < 100: continue

            price_history[key] = df['Close']
            
            # Technicals
            df = calculate_technical(df)
            cur_adx = float(df['ADX'].iloc[-1])
            cur_bb = float(df['BB_Width'].iloc[-1])
            
            # Triple AI
            score_lgbm = predict_lgbm(df)
            score_lstm = predict_lstm(df)
            score_cnn  = predict_cnn(df)
            avg_ai_score = (score_lgbm + score_lstm + score_cnn) / 3
            
            total_score = avg_ai_score
            if cur_adx > ADX_THRESHOLD: total_score += 0.1
            if cur_bb < 0.1: total_score += 0.05
            
            candidates_data.append({
                "key": key,
                "params": params,
                "score": total_score,
                "ai": avg_ai_score,
                "adx": cur_adx,
                "price": float(df['Close'].iloc[-1])
            })
            print(f"{key}: AI {avg_ai_score:.2f}")
            
        except Exception as e:
            print(f"Error {key}: {e}")

    # Selection & Optimization
    top_picks = sorted(candidates_data, key=lambda x: x['score'], reverse=True)[:3]
    top_keys = [x['key'] for x in top_picks]
    
    selected_prices = price_history[top_keys]
    optimal_weights = optimize_portfolio_sortino(selected_prices)
    
    buying_power = CAPITAL

    for i, pick in enumerate(top_picks):
        key = pick['key']
        weight = optimal_weights[i]
        target_amt = (CAPITAL * weight) * risk_multiplier
        
        rate = 1.0 if pick['params']['market'] == "JP" else usdjpy
        price_yen = pick['price'] * rate
        
        if "ビットコイン" in pick['params']['name']:
            amount = target_amt / price_yen
            order_str = f"{amount:.4f} BTC"
            cost = amount * price_yen
        else:
            shares = int(target_amt / price_yen)
            cost = shares * price_yen
            if cost > buying_power:
                shares = int(buying_power / price_yen)
                cost = shares * price_yen
            order_str = f"{shares} Stocks"
        
        buying_power -= cost
        
        rank_icon = ["🥇", "🥈", "🥉"][i]
        ai_str = f"{pick['ai']*100:.0f}%"
        adx_str = f"**{pick['adx']:.0f}**🔥" if pick['adx'] > ADX_THRESHOLD else f"{pick['adx']:.0f}"
        
        msg += f"{rank_icon} **{pick['params']['name']}** (Alloc:{weight*100:.1f}%)\n"
        msg += f"🧠AI:{ai_str} | ADX:{adx_str}\n"
        
        if cost > 0:
            msg += f"```diff\n+ Order: {order_str} (approx. {int(cost):,} JPY)```\n"
        else:
            msg += f"```fix\nSkip (Insufficient Funds)```\n"

    # Sell Advice Check
    sell_list = []
    for k, v in HOLDINGS.items():
        if v > 0 and k not in top_keys:
            sell_list.append(k)
    
    if sell_list:
        msg += "\n**👋 Sell Advice (Out of Top 3)**\n"
        for s in sell_list: msg += f"❌ **{s}**\n"

    msg += "\nGood Luck! 🚀"
    send_discord_notify(msg)

if __name__ == "__main__":
    main()
