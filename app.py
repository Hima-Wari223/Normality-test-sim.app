import streamlit as st
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import japanize_matplotlib  # 日本語化ライブラリ

# ページの設定
st.set_page_config(page_title="正規性検定シミュレーター", layout="wide")

# ---------------------------------------------------------
# セッション状態の初期化 (モード管理用)
# ---------------------------------------------------------
if "mode" not in st.session_state:
    st.session_state["mode"] = "unimodal"

def main():
    st.title("📊 正規性検定の有効性シミュレーター")
    
    # モードに応じた説明文
    if st.session_state["mode"] == "unimodal":
        st.markdown("""
        **【一峰性分布モード】** t分布やカイ二乗分布など、山が一つの分布から標本を作成し、
        正規性の検定が「正規分布である」と誤判定してしまう確率を検証します。
        """)
    else:
        st.markdown("""
        **【二峰性分布モード】** 平均の異なる2つの正規分布を混ぜ合わせた「二峰性（山が2つある）分布」を作成し、
        正規性の検定がこれを正規分布と区別できるかを検証します。
        """)

    # ---------------------------------------------------------
    # サイドバー：設定とモード切替
    # ---------------------------------------------------------
    st.sidebar.header("設定パラメータ")

    # モード切替ボタン
    if st.session_state["mode"] == "unimodal":
        if st.sidebar.button("🔀 二峰性分布モードへ切り替え"):
            st.session_state["mode"] = "bimodal"
            st.rerun()
    else:
        if st.sidebar.button("↩ 一峰性分布モードに戻る"):
            st.session_state["mode"] = "unimodal"
            st.rerun()

    st.sidebar.markdown("---")

    # 共通パラメータ
    M = st.sidebar.slider("サンプルサイズ (M)", min_value=10, max_value=500, value=50)
    trials = st.sidebar.select_slider("試行回数 (Trials)", options=[100, 1000, 5000, 10000], value=1000)
    alpha = st.sidebar.number_input("有意水準 (Alpha)", value=0.05, step=0.01, format="%.2f")

    # モード別パラメータ
    params = {}
    
    if st.session_state["mode"] == "unimodal":
        dist_type = st.sidebar.selectbox(
            "分布の種類",
            ("t", "chi2", "uniform"),
            format_func=lambda x: {"t": "t分布", "chi2": "カイ二乗分布", "uniform": "一様分布"}[x]
        )
        params["dist_type"] = dist_type
        
        if dist_type == "uniform":
            st.sidebar.info("一様分布に自由度はありません")
            params["N"] = 0
        else:
            params["N"] = st.sidebar.slider("自由度 (N)", 1, 100, 5)
            
    else:
        st.sidebar.subheader("二峰性分布の構成")
        st.sidebar.info("分布1: 平均=0, 標準偏差=1 (固定)")
        mu2 = st.sidebar.slider("分布2の平均値", min_value=0.0, max_value=10.0, value=3.0, step=0.5)
        ratio = st.sidebar.slider("分布2から採取する確率 (%)", 0, 100, 50)
        params["mu2"] = mu2
        params["ratio"] = ratio / 100.0

    # 実行ボタン
    if st.sidebar.button("シミュレーション実行"):
        run_simulation(M, trials, alpha, params)


def generate_sample(M, params):
    """パラメータに基づいて標本を生成する関数"""
    mode = st.session_state["mode"]
    
    if mode == "unimodal":
        dist_type = params["dist_type"]
        N = params["N"]
        if dist_type == 't':
            return stats.t.rvs(df=N, size=M)
        elif dist_type == 'chi2':
            return stats.chi2.rvs(df=N, size=M)
        elif dist_type == 'uniform':
            return stats.uniform.rvs(loc=0, scale=1, size=M)
            
    else: # bimodal
        mu2 = params["mu2"]
        ratio = params["ratio"]
        choices = np.random.rand(M) < ratio
        samples1 = stats.norm.rvs(loc=0, scale=1, size=M)
        samples2 = stats.norm.rvs(loc=mu2, scale=1, size=M)
        return np.where(choices, samples2, samples1)


def run_simulation(M, trials, alpha, params):
    mode = st.session_state["mode"]
    
    # ---------------------------------------------------------
    # 1. 可視化パート
    # ---------------------------------------------------------
    st.subheader("1. 分布の形状とサンプリング例")
    
    sample = generate_sample(M, params)
    
    if mode == "unimodal" and params["dist_type"] == "chi2":
        x_min, x_max = 0, max(sample.max(), params["N"] + 10)
    elif mode == "unimodal" and params["dist_type"] == "uniform":
        x_min, x_max = -0.5, 1.5
    else:
        x_min = min(sample.min(), -5) - 1
        x_max = max(sample.max(), 5) + 1
        
    x = np.linspace(x_min, x_max, 1000)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- 左図: 分布比較 ---
    ax1 = axes[0]
    mu_fit, std_fit = stats.norm.fit(sample)
    y_norm_fit = stats.norm.pdf(x, loc=mu_fit, scale=std_fit)
    ax1.plot(x, y_norm_fit, label='正規分布 (fitted)', color='blue', linestyle='--')

    dist_name = ""
    if mode == "unimodal":
        dt = params["dist_type"]
        if dt == 't':
            y_target = stats.t.pdf(x, df=params["N"])
            dist_name = f"t分布 (df={params['N']})"
        elif dt == 'chi2':
            y_target = stats.chi2.pdf(x, df=params["N"])
            dist_name = f"カイ二乗分布 (df={params['N']})"
        elif dt == 'uniform':
            y_target = stats.uniform.pdf(x, loc=0, scale=1)
            dist_name = "一様分布"
    else:
        mu2 = params["mu2"]
        p = params["ratio"]
        y_target = (1 - p) * stats.norm.pdf(x, loc=0, scale=1) + \
                   p * stats.norm.pdf(x, loc=mu2, scale=1)
        dist_name = f"二峰性分布 (μ2={mu2}, 混合率={int(p*100)}%)"

    ax1.plot(x, y_target, label=dist_name, color='red', linewidth=2, alpha=0.8)
    ax1.hist(sample, bins=20, density=True, alpha=0.3, color='green', label='標本ヒストグラム')
    ax1.plot(sample, np.full_like(sample, -0.005), '|k', markeredgewidth=1.2, label='データ点')
    ax1.set_title(f'分布比較: {dist_name}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- 右図: Q-Qプロット ---
    ax2 = axes[1]
    stats.probplot(sample, dist="norm", plot=ax2)
    ax2.set_title('Q-Qプロット (正規性の確認)')
    ax2.grid(True, alpha=0.3)

    st.pyplot(fig)

    # ---------------------------------------------------------
    # 2. シミュレーション実行 (p値を記録)
    # ---------------------------------------------------------
    st.subheader(f"2. 検定シミュレーション結果 ({trials}回試行)")
    
    # p値を保存する辞書に変更
    p_records = {
        "Shapiro-Wilk": [],
        "D'Agostino's K^2": [],
        "Jarque-Bera": []
    }
    
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i in range(trials):
        if i % 100 == 0:
            progress = (i + 1) / trials
            progress_bar.progress(progress)
            status_text.text(f"計算中... {int(progress * 100)}%")

        s = generate_sample(M, params)

        # Shapiro-Wilk
        _, p_sw = stats.shapiro(s)
        p_records["Shapiro-Wilk"].append(p_sw)
        
        # D'Agostino's K^2 (M>=8のみ)
        if M >= 8:
            _, p_k2 = stats.normaltest(s)
            p_records["D'Agostino's K^2"].append(p_k2)
        
        # Jarque-Bera
        _, p_jb = stats.jarque_bera(s)
        p_records["Jarque-Bera"].append(p_jb)

    progress_bar.progress(1.0)
    status_text.text("計算完了")

    # 判定結果の計算
    results_normal_count = {}
    for name, p_list in p_records.items():
        if len(p_list) == 0:
            results_normal_count[name] = 0
            continue
        # p >= alpha の場合、「正規分布である」と判定（棄却できない）
        normal_count = sum(1 for p in p_list if p >= alpha)
        results_normal_count[name] = normal_count

    # 結果表示（正規分布判定率）
    st.write(f"##### 標本が「正規分布である」と判定された確率 (判定率)")
    st.caption(f"※有意水準 {alpha} で帰無仮説が棄却されなかった割合")
    
    col1, col2, col3 = st.columns(3)
    
    # Shapiro-Wilk
    rate_sw = (results_normal_count["Shapiro-Wilk"] / trials) * 100
    col1.metric("Shapiro-Wilk", f"{int(rate_sw)}%")
    
    # K^2
    if M >= 8:
        rate_k2 = (results_normal_count["D'Agostino's K^2"] / trials) * 100
        col2.metric("D'Agostino's K^2", f"{int(rate_k2)}%")
    else:
        col2.metric("D'Agostino's K^2", "N/A", "サンプル不足")

    # Jarque-Bera
    rate_jb = (results_normal_count["Jarque-Bera"] / trials) * 100
    col3.metric("Jarque-Bera", f"{int(rate_jb)}%")

    # 評価コメント
    if rate_sw > 80:
        st.warning("⚠️ **注意**: 「正規分布である」と判定される確率が高いです。検定で違いを見抜くのが困難です。")
    elif rate_sw < 20:
        st.success("✅ **成功**: 「正規分布である」と判定される確率は低く、正しく非正規とみなされています。")

    # ---------------------------------------------------------
    # 3. p値の詳細分析 (平均と分布)
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("3. p値の詳細分析")
    st.markdown("各試行で算出された **p値の平均** と **分布（ヒストグラム）** です。<br>p値が **0に近いほど正規分布ではない** ことを強く示唆しています。逆に、グラフ全体に均等に広がっている場合は、正規分布と区別がついていないことを示します。", unsafe_allow_html=True)

    # 3つの検定を列ごとに表示
    cols = st.columns(3)
    test_names = ["Shapiro-Wilk", "D'Agostino's K^2", "Jarque-Bera"]

    for i, name in enumerate(test_names):
        with cols[i]:
            p_list = p_records[name]
            
            if len(p_list) == 0:
                st.write(f"**{name}**")
                st.write("(データなし)")
                continue

            # 平均値の表示
            p_mean = np.mean(p_list)
            st.metric(f"{name} の平均p値", f"{p_mean:.3f}")

            # ヒストグラムの作成
            fig_hist, ax_hist = plt.subplots(figsize=(4, 3))
            # 0.0 ~ 1.0 を20分割
            ax_hist.hist(p_list, bins=20, range=(0, 1), color='skyblue', edgecolor='black', alpha=0.7)
            ax_hist.set_title(f"{name} p値分布")
            ax_hist.set_xlabel("p値")
            ax_hist.set_ylabel("度数")
            ax_hist.set_xlim(0, 1)
            ax_hist.grid(axis='y', alpha=0.3)
            
            # 有意水準のライン
            ax_hist.axvline(x=alpha, color='red', linestyle='--', linewidth=1, label=f'α={alpha}')
            ax_hist.legend(fontsize='small')
            
            st.pyplot(fig_hist)

if __name__ == "__main__":
    main()