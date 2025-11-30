# This script is used to train the LightGBM model and export it to the ONNX format.
# The exported 'model.onnx' file is then used by the MetaLabelingEA.mq5 Expert Advisor in MetaTrader 5.
# Before running, make sure you have historical data (or use the dummy data generator included).

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

# ==========================================
# 1. ユーティリティ関数: 分数階差 (FracDiff)
# ==========================================
def getWeights(d, size):
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] * (d - k + 1) / k
        w.append(w_k)
    w = np.array(w[::-1]).reshape(-1, 1)
    return w

def fracDiff_FFD(series, d=0.4, thres=1e-4):
    '''
    固定ウィンドウ法による分数階差計算
    '''
    # 重み計算
    w_len = len(series)
    w = getWeights(d, w_len)
    w_ = w[np.abs(w) > thres] # 閾値以下切り捨て
    width = len(w_)
    w = w_[:width].reshape(-1, 1)[::-1]

    # 畳み込み適用
    df = {}
    series_val = series.values
    # メモリ効率のため簡易ループ（実務では高速化推奨）
    output = []
    for i in range(width, len(series_val)):
        window = series_val[i-width : i].reshape(-1, 1)
        output.append(np.dot(w.T, window)[0][0])

    return pd.Series(output, index=series.index[width:]), width

# ==========================================
# 2. データ生成 & 前処理クラス
# ==========================================
class FinancialMLStrategy:
    def __init__(self, n_samples=10000):
        # ダミーデータ生成 (幾何ブラウン運動)
        np.random.seed(42)
        dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='5T') # 5分足想定
        returns = np.random.normal(0, 0.001, n_samples)
        price = 100 * np.exp(np.cumsum(returns))

        self.df = pd.DataFrame({
            'Close': price,
            'High': price * (1 + np.abs(np.random.normal(0, 0.0005, n_samples))),
            'Low': price * (1 - np.abs(np.random.normal(0, 0.0005, n_samples))),
        }, index=dates)

        # コスト設定 (率)
        self.cost = 0.0001 # 0.01% (スプレッド+手数料想定)

    def feature_engineering(self, d=0.4):
        print("Processing: Fractional Differentiation...")
        # 1. 目的変数作成用の「原系列」テクニカル (プライマリモデル用)
        self.df['SMA_Short'] = self.df['Close'].rolling(window=20).mean()
        self.df['SMA_Long'] = self.df['Close'].rolling(window=60).mean()

        # 2. 特徴量用の「分数階差」データ作成
        # 注意: 実際はADF検定で最適なdを探すが、ここでは0.4で固定
        self.df['Close_Frac'], width = fracDiff_FFD(self.df['Close'], d=d)

        # 分数階差データに基づく特徴量 (定常性が保たれる)
        # FracDiffデータのボラティリティなど
        self.df['Frac_Vol'] = self.df['Close_Frac'].rolling(20).std()
        self.df['Frac_Mom'] = self.df['Close_Frac'].diff(1)

        # 計算で生じたNaNを削除
        self.df.dropna(inplace=True)
        print(f"Features Created. Data shape: {self.df.shape}")

    # ==========================================
    # 3. メタラベリング (Triple Barrier Method)
    # ==========================================
    def get_primary_signal(self):
        # シンプルなゴールデンクロス/デッドクロス
        # 1 = Buy Signal, -1 = Sell Signal, 0 = None
        signal = np.where(self.df['SMA_Short'] > self.df['SMA_Long'], 1, -1)
        # クロスした瞬間だけを捉える (前日と符号が違う場所)
        signal_diff = np.diff(signal, prepend=0)
        self.df['Primary_Signal'] = np.where(signal_diff > 0, 1, np.where(signal_diff < 0, -1, 0))

    def apply_triple_barrier(self, pt=1.5, sl=1.0, horizon=24):
        '''
        pt: Profit Taking (Volatilityの倍数)
        sl: Stop Loss (Volatilityの倍数)
        horizon: Time Barrier (足の本数)
        '''
        print("Processing: Triple Barrier Labeling...")
        labels = []
        daily_vol = self.df['Close'].pct_change().rolling(50).std() # 動的なボラティリティ

        # シグナルが出た場所のみループ（計算コスト削減）
        signal_indices = self.df[self.df['Primary_Signal'] != 0].index

        for idx in signal_indices:
            idx_loc = self.df.index.get_loc(idx)
            if idx_loc + horizon >= len(self.df):
                continue

            # 今後の価格推移を取得
            path = self.df['Close'].iloc[idx_loc+1 : idx_loc+1+horizon]
            entry_price = self.df['Close'].iloc[idx_loc]
            sig = self.df['Primary_Signal'].iloc[idx_loc]

            # 動的なターゲット幅
            vol = daily_vol.loc[idx]
            if pd.isna(vol): vol = 0.001

            upper = entry_price * (1 + pt * vol)
            lower = entry_price * (1 - sl * vol)

            # 判定ロジック
            label = 0 # 失敗 (0)

            if sig == 1: # Buyの場合
                # 利確ラインを超えたか？
                hit_pt = path[path > upper].index.min()
                # 損切ラインを割ったか？
                hit_sl = path[path < lower].index.min()
            else: # Sellの場合
                hit_pt = path[path < lower].index.min() # 売りなので下がれば利確
                hit_sl = path[path > upper].index.min()

            # 先に利確に触れた場合のみ「成功(1)」とする
            if pd.notna(hit_pt):
                if pd.isna(hit_sl) or hit_pt < hit_sl:
                    label = 1

            labels.append({'index': idx, 'bin': label})

        labels_df = pd.DataFrame(labels).set_index('index')
        self.df = self.df.join(labels_df)
        self.df['bin'] = self.df['bin'].fillna(0) # シグナルなしは0扱いだが、後でフィルタする

# ==========================================
# 4. 学習と検証 (Purged K-Fold)
# ==========================================
    def run_backtest(self):
        # ML用のデータセット作成
        # シグナルが出た行だけを抽出して学習する
        X_full = self.df[self.df['Primary_Signal'] != 0].copy()

        # 特徴量カラム
        features = ['Close_Frac', 'Frac_Vol', 'Frac_Mom']
        X = X_full[features]
        y = X_full['bin'] # 0 or 1

        print(f"ML Samples: {len(X)} (Success rate: {y.mean():.2%})")

        # Purged Time Series Split
        # 通常のKFoldだと未来の情報が漏れるため、時系列に沿って分割し
        # かつTest期間の直前のTrainデータを「パージ(削除)」する
        tscv = TimeSeriesSplit(n_splits=5)

        models = []
        scores = []

        for fold, (train_index, test_index) in enumerate(tscv.split(X)):
            # パージ処理: Trainの最後(Testの直前)を少し削る (リーク防止)
            purge_gap = 24 # Time Barrierと同じ長さ推奨
            train_index = train_index[:-purge_gap]

            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            # LightGBMモデル
            model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                verbose=-1
            )
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            scores.append(acc)
            models.append(model)

            print(f"Fold {fold+1} Accuracy: {acc:.4f}")

        print(f"Mean Accuracy: {np.mean(scores):.4f}")

        # 最終的な全期間テスト (簡易シミュレーション)
        # 最後のモデルを使って全データに対して予測確率を出す
        self.df['prob'] = 0.0
        # シグナルがある場所のみ予測
        sig_idx = self.df[self.df['Primary_Signal'] != 0].index
        self.df.loc[sig_idx, 'prob'] = models[-1].predict_proba(self.df.loc[sig_idx, features])[:, 1]

        # ONNXエクスポート
        print("\nExporting the last trained model to ONNX...")
        final_model = models[-1]
        n_features = len(features)
        initial_type = [('float_input', FloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_lightgbm(final_model, initial_types=initial_type)
        with open("model.onnx", "wb") as f:
            f.write(onnx_model.SerializeToString())
        print("Model exported successfully to model.onnx")

# ==========================================
# 5. 損益計算 (コスト込み)
# ==========================================
    def calculate_pnl(self, threshold=0.6):
        print(f"\n--- Strategy Result (Threshold: {threshold}) ---")
        # 戦略: プライマリシグナルが出て、かつMLの確信度が閾値を超えたらエントリー

        # リターン計算 (簡易的に次の足のCloseでの変化率とする)
        # 注: 本来はTriple Barrierの結果を使うが、ここでは累積リターンを可視化するため簡略化
        self.df['Raw_Return'] = self.df['Close'].pct_change().shift(-1) # 翌日のリターン

        # プライマリモデルだけの場合
        primary_pos = self.df['Primary_Signal']
        primary_ret = primary_pos * self.df['Raw_Return']
        # コスト: 取引した瞬間(diff!=0)に発生
        primary_trades = primary_pos.diff().abs().fillna(0)
        primary_net = primary_ret - (primary_trades * self.cost)

        # メタラベリング戦略 (MLフィルタ)
        # シグナルがあり、かつ確率 > 閾値 の場合のみポジションを持つ
        meta_pos = np.where((self.df['Primary_Signal'] != 0) & (self.df['prob'] > threshold),
                            self.df['Primary_Signal'], 0)
        # ポジション保持期間の補完 (ここでは単発エントリー想定だが、可視化用に拡張も可能)
        # 今回は「エントリーした足のリターン」だけを見る簡易版

        meta_ret = meta_pos * self.df['Raw_Return']
        meta_trades = np.abs(np.diff(meta_pos, prepend=0))
        meta_net = meta_ret - (meta_trades * self.cost)

        # 結果表示
        print(f"Primary Strategy Total Return: {primary_net.sum():.4f}")
        print(f"Meta-Labeling  Total Return: {meta_net.sum():.4f}")
        print(f"Number of Trades (Meta): {np.sum(meta_trades > 0)}")

        # グラフ化
        plt.figure(figsize=(12, 6))
        plt.plot(np.cumsum(primary_net), label='Primary (Basic Rule)', alpha=0.5)
        plt.plot(np.cumsum(meta_net), label='Meta-Labeling (ML Filtered)', linewidth=2)
        plt.title('Cumulative Returns: Basic vs Meta-Labeling (with Costs)')
        plt.legend()
        plt.grid()
        plt.show()

# ==========================================
# 実行
# ==========================================
if __name__ == "__main__":
    strategy = FinancialMLStrategy(n_samples=20000) # データ数
    strategy.feature_engineering(d=0.4)             # 1. 分数階差
    strategy.get_primary_signal()                   # 2. 仮シグナル
    strategy.apply_triple_barrier()                 # 3. 正解ラベル付け
    strategy.run_backtest()                         # 4. ML学習 (Purged CV)
    strategy.calculate_pnl(threshold=0.55)          # 5. 最終損益