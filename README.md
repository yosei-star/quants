# 🌌 AI-Driven Quantitative Trading System (Ver 26.1)

![Python](https://img.shields.io/badge/Python-3.9-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**「物理学（カオス理論）」と「生成AI（Transformer）」を融合させた、自律型・自動投資システム。**

世界中の資産（米国株・日本株・コモディティ・暗号資産）を監視し、相場環境認識からポートフォリオ最適化、トレードシグナルの通知までを完全自動化しています。

---

## 🚀 プロジェクト概要 (Overview)

このプロジェクトは、**「感情を排除し、数学的優位性（エッジ）に基づいたトレード」**を実現するために開発されました。
従来のテクニカル分析に加え、**GPT-4oによるファンダメンタルズ分析**や、**物理学（カルマンフィルタ・リアプノフ指数）**を用いたノイズ除去技術を実装しています。

### 🏆 主な機能
* **多角的なAI予測:** LightGBM(論理), LSTM/Transformer(時系列), 1D-CNN(波形認識)のアンサンブル学習。
* **相場環境認識 (Regime Detection):** ガウス混合モデル(GMM)を用い、現在の相場を「安定・不安定・暴落」に分類。
* **VIXサーキットブレイカー:** 市場のパニックを検知し、自動的に全ポジションを解消・現金化する防御機能。
* **LLMセンチメント分析:** OpenAI API (GPT-4o mini) を使用し、金融ニュースの文脈を理解してスコアリング。
* **HRP最適化:** 階層的リスクパリティ (Hierarchical Risk Parity) により、相関関係に基づいた最適なポートフォリオ配分を計算。

---

## 🧠 システム・アーキテクチャ (Architecture)

本システムは、以下の5つのエンジンが連動して意思決定を行います。

### 1. Analysis Engine (分析)
* **Kalman Filter:** 株価のノイズを除去し、真のトレンドを抽出。
* **Hurst Exponent:** 時系列のハースト指数を計算し、トレンドの持続性を物理学的に判定。
* **Lyapunov Exponent:** カオス理論に基づき、相場の「予測不可能性」を測定。

### 2. AI Prediction Engine (予測)
* **Transformer Model:** Attention機構を用いた最新の時系列予測モデル。
* **Dynamic Ensemble:** 相場環境(Regime)に合わせて、各AIモデル(LGBM/LSTM/CNN)の重み付けを動的に変更。

### 3. Natural Language Processing (言語処理)
* **GPT-4o mini Integration:** 銘柄ごとの最新ニュースを取得し、市場心理（Sentiment）を-1.0〜+1.0で数値化。
* **Currency Hedge:** ドル円トレンドを判定し、為替リスクを考慮したスコアリング。

### 4. Risk Management (資金管理)
* **GMM Regime Switch:** 下落相場(Bear)と判定された場合、リスク許容度を0%にし、インバースETFへの切り替えや現金待機を指示。
* **Kelly Criterion:** AIの予測確信度に基づき、最適な賭け金比率（ベッティングサイズ）を動的に調整。

### 5. Infrastructure (インフラ)
* **GitHub Actions:** サーバーレスで定期実行（平日朝9:00 JST）。
* **Discord Webhook:** 分析結果、推奨銘柄、注文根拠、リスク指標をスマートフォンへプッシュ通知。

---

## 🛠 技術スタック (Tech Stack)

* **Language:** Python 3.9
* **Data Source:** yfinance (Yahoo! Finance API)
* **Machine Learning:**
    * TensorFlow / Keras (LSTM, CNN, Transformer)
    * LightGBM (Gradient Boosting)
    * Scikit-learn (GMM, Random Forest)
* **Mathematics & Physics:**
    * SciPy (Optimization, Clustering)
    * NumPy / Pandas
* **NLP:**
    * OpenAI API (GPT-4o mini)
    * NLTK (VADER Sentiment)

---

## 📊 運用ロジック (Strategy)

1.  **ユニバース選定:** 米国テック、日本大型株、ゴールド、ビットコインなど相関の低い資産を監視。
2.  **スクリーニング:** テクニカル指標(ADX, RSI)とAIスコア、ニュース感情スコアの総合点で「本日のTop3」を選抜。
3.  **ポートフォリオ構築:** 選ばれた3銘柄に対し、HRP(階層的リスクパリティ)またはソルティノ・レシオ最大化を用いて配分比率を決定。
4.  **執行指示:** 資金管理ルール(単元株・金額指定)に基づき、具体的な注文株数を算出・通知。

---

## ⚠️ 免責事項 (Disclaimer)

本リポジトリのコードは、金融工学および機械学習の研究・学習目的で公開されています。
実際の投資運用における利益を保証するものではありません。本システムを利用した結果生じた損失について、開発者は一切の責任を負いません。投資は自己責任で行ってください。

---

