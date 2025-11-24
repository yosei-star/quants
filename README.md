# 🤖 AI-Driven Quant Trading Bot (Regime Master Ver 14.0)

世界中の資産（米国株・日本株・コモディティ・暗号資産）から「最適な投資先」をAIが選抜し、自動取引を行うPythonボットです。
GitHub Actions上で完全自動稼働し、Discordに毎朝のトレード指令を通知します。

## 🚀 特徴 (Features)

1.  **AI Regime Detection (相場環境認識)**
    * **GMM (ガウス混合モデル)** を使用し、現在の市場を「安定(Bull)」「不安定(Unstable)」「暴落(Bear)」に分類。
    * 環境に応じてリスク許容度を自動調整 (例: 危険な時はノーポジション)。

2.  **Triple AI Brains (トリプルAI予測)**
    * **LightGBM:** テクニカル指標に基づいた論理的予測。
    * **LSTM (Deep Learning):** 時系列データからの波形認識。
    * **1D-CNN:** チャートパターン認識。
    * これら3つのAIの合議制で、高精度な上昇予測を行います。

3.  **Global Universe Selection**
    * NVIDIA, Tesla, 三菱重工, ゴールド, ビットコインなど、セクターを超えた有力資産を毎朝スキャンし、「今日のベスト3」を選抜します。

4.  **Sortino Ratio Optimization**
    * ノーベル賞理論(MPT)を応用し、下落リスクを最小化する「黄金比率」でポートフォリオを配分します。

## 🛠 技術スタック (Tech Stack)

* **Python 3.9**
* **AI/ML:** TensorFlow (Keras), LightGBM, Scikit-learn, SciPy
* **Data:** yfinance (Yahoo Finance API)
* **Infra:** GitHub Actions (Cron Job)
* **Notification:** Discord Webhook

## ⚠️ 免責事項 (Disclaimer)

本プログラムは学習・研究目的で作成されたものであり、実際の投資運用における利益を保証するものではありません。投資は自己責任で行ってください。
