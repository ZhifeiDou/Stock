"""
A股矿业量化教学机器人 🤖
紫金矿业(601899) & 洛阳钼业(603993)
基本面 · 技术面 · 消息面 三维分析

启动方式: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from fundamental import get_financial_data, compute_fundamental_scores
from fundamental import get_teaching_summary as fund_teach
from technical import get_kline_data, generate_signals, create_kline_chart
from technical import get_teaching_summary as tech_teach
from news import (
    get_stock_news, get_capital_flow, get_institution_research,
    analyze_news_sentiment, get_commodity_prices,
    get_sector_fund_flow, get_market_sentiment, get_north_flow_recent,
    format_news_data_for_llm, llm_analyze_news, LLM_MODELS,
)
from news import get_teaching_summary as news_teach


# ==================== 缓存数据（10分钟刷新一次） ====================

@st.cache_data(ttl=600, show_spinner=False)
def _load_fundamental(stock_name: str):
    return get_financial_data(stock_name)

@st.cache_data(ttl=600, show_spinner=False)
def _load_kline(stock_name: str, days: int):
    return get_kline_data(stock_name, days=days)

@st.cache_data(ttl=600, show_spinner=False)
def _load_news(stock_name: str):
    news_df = get_stock_news(stock_name)
    sentiment = analyze_news_sentiment(news_df)
    capital_flow = get_capital_flow(stock_name)
    institution_df = get_institution_research(stock_name)
    commodity = get_commodity_prices()
    return news_df, sentiment, capital_flow, institution_df, commodity

@st.cache_data(ttl=600, show_spinner=False)
def _load_sector_flow():
    return get_sector_fund_flow()

@st.cache_data(ttl=600, show_spinner=False)
def _load_market_sentiment():
    return get_market_sentiment()

@st.cache_data(ttl=600, show_spinner=False)
def _load_north_flow():
    return get_north_flow_recent()


st.set_page_config(
    page_title="A股矿业量化教学机器人",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 侧边栏 ====================
with st.sidebar:
    st.title("⛏️ 矿业量化教学")
    st.markdown("---")

    stock_name = st.selectbox(
        "选择股票",
        ["紫金矿业", "洛阳钼业"],
        help="紫金矿业(601899) | 洛阳钼业(603993)",
    )

    kline_days = st.slider("K线天数", 60, 500, 250, step=10)

    st.markdown("---")
    if st.button("🔄 刷新数据", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("数据自动缓存10分钟，点击上方按钮可手动刷新")
    st.markdown("---")
    st.markdown("### AI大模型 (OpenRouter)")
    st.caption("配置后「消息面」自动进行AI深度分析")

    llm_api_key = st.text_input(
        "OpenRouter API密钥",
        type="password",
        placeholder="sk-or-v1-...",
        help="注册 openrouter.ai 获取密钥，新用户有免费额度",
    )

    model_names = list(LLM_MODELS.keys())
    llm_model_name = st.selectbox(
        "选择模型",
        model_names,
        help="基于金融Benchmark排名精选",
    )
    llm_model_id = LLM_MODELS[llm_model_name]["id"]

    with st.expander("模型详情", expanded=False):
        info = LLM_MODELS[llm_model_name]
        st.markdown(f"**模型ID**: `{info['id']}`")
        st.markdown(f"**价格**: {info['price']}")
        st.markdown(f"**说明**: {info['desc']}")

    if not llm_api_key:
        st.caption("去 openrouter.ai 注册 → Keys 页面创建密钥 → 粘贴到上方")

    st.markdown("---")
    st.markdown(
        """
        ### 使用说明
        1. 选择要分析的股票
        2. 浏览各个分析标签页
        3. 每个标签页包含 **实时数据** + **教学解读**
        4. 消息面支持 **AI大模型** 深度分析
        5. 综合评分页汇总三维信号

        ### 数据来源
        - 行情数据: 东方财富
        - 财务数据: 同花顺/东方财富
        - 通过 akshare 开源库获取
        - AI分析: DeepSeek / 通义千问等
        """
    )

st.title(f"📊 {stock_name} 三维量化分析")
st.caption("基本面 · 技术面 · 消息面 | 教学型量化分析机器人")

# ==================== Tab 布局 ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 基本面分析", "📉 技术面分析", "📰 消息面分析",
    "🎯 综合评分", "📖 知识课堂",
])

# ==================== Tab 1: 基本面 ====================
with tab1:
    st.header("基本面分析")
    st.info("💡 基本面分析关注公司的'内在价值'——通过财务数据判断公司是否值得投资。")

    with st.spinner("正在加载基本面数据（首次较慢，之后秒开）..."):
        fund_data = _load_fundamental(stock_name)

    # --- 估值指标卡片 ---
    st.subheader("核心估值指标")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("当前价格", f"¥{fund_data.get('当前价格', 'N/A')}")
    col2.metric("市盈率(动)", fund_data.get("市盈率(动)", "N/A"))
    col3.metric("市净率(PB)", fund_data.get("市净率", "N/A"))
    col4.metric("总市值(亿)", f"¥{fund_data.get('总市值(亿)', 'N/A')}")

    col5, col6 = st.columns(2)
    col5.metric("60日涨跌幅", f"{fund_data.get('60日涨跌幅', 'N/A')}%")
    col6.metric("年初至今涨跌幅", f"{fund_data.get('年初至今涨跌幅', 'N/A')}%")

    # --- 估值评分 ---
    st.subheader("估值评分与教学解读")
    scores = compute_fundamental_scores(fund_data)
    for name, value, score, comment in scores:
        with st.expander(f"{'🟢' if score and score >= 60 else '🔴' if score and score < 40 else '🟡'} {name}: {value}" + (f" (评分: {score}/100)" if score else ""), expanded=True):
            st.write(comment)
            if score is not None:
                st.progress(score / 100)

    # --- 财务报表 ---
    st.subheader("财务数据（最近报告期）")

    if "财务摘要" in fund_data and fund_data["财务摘要"] is not None:
        st.markdown("**财务摘要**")
        st.dataframe(fund_data["财务摘要"].astype(str), use_container_width=True)

    fin_tabs = st.tabs(["利润表", "资产负债表", "现金流量表"])
    with fin_tabs[0]:
        if "利润表" in fund_data and fund_data["利润表"] is not None:
            st.dataframe(fund_data["利润表"].astype(str), use_container_width=True)
            st.caption("📖 利润表展示公司赚了多少钱。关注营业收入增长率和归母净利润增长率。")
        else:
            st.warning("利润表数据暂未获取到")

    with fin_tabs[1]:
        if "资产负债表" in fund_data and fund_data["资产负债表"] is not None:
            st.dataframe(fund_data["资产负债表"].astype(str), use_container_width=True)
            st.caption("📖 资产负债表展示公司有什么（资产）和欠什么（负债）。负债率=总负债/总资产。")
        else:
            st.warning("资产负债表数据暂未获取到")

    with fin_tabs[2]:
        if "现金流量表" in fund_data and fund_data["现金流量表"] is not None:
            st.dataframe(fund_data["现金流量表"].astype(str), use_container_width=True)
            st.caption("📖 现金流量表展示真金白银的流入流出。经营现金流>净利润说明利润质量高。")
        else:
            st.warning("现金流量表数据暂未获取到")


# ==================== Tab 2: 技术面 ====================
with tab2:
    st.header("技术面分析")
    st.info(
        "💡 **技术面分析是什么？** 简单说就是——看图炒股。\n\n"
        "通过股价的历史走势图（K线图）和各种计算出来的指标，来判断接下来股价可能涨还是跌。\n\n"
        "打个比方：就像看天气预报一样，虽然不是100%准，但能给你一个大概的方向感。"
    )

    with st.spinner("正在加载K线数据（首次较慢，之后秒开）..."):
        kline_df = _load_kline(stock_name, kline_days)

    # ============== K线图 + 人话讲解 ==============
    st.subheader("K线图（也叫蜡烛图）")
    st.markdown(
        """
        > **小白必读：怎么看这张图？**
        >
        > 这张图从上到下分成 **4个区域**，每个区域告诉你不同的信息：
        >
        > **第1层 — K线 + 均线 + 布林带（最大的那块）**
        > - 🔴 **红色蜡烛** = 这天涨了（收盘价 > 开盘价）
        > - 🟢 **绿色蜡烛** = 这天跌了（收盘价 < 开盘价）
        > - 彩色曲线是 **均线**（MA），就是过去N天收盘价的平均值，用来看趋势方向
        > - 灰色虚线是 **布林带**，股价一般在这个通道里运行，碰到上边=涨多了，碰到下边=跌多了
        >
        > **第2层 — MACD（红绿柱子 + 两条线）**
        > - 红柱子 = 上涨动力强；绿柱子 = 下跌动力强
        > - 两条线交叉就是买卖信号（后面会详细讲）
        >
        > **第3层 — RSI 和 KDJ（几条在0-100之间波动的线）**
        > - 线跑到很高（>80）= 涨太猛了，可能要回调
        > - 线跑到很低（<20）= 跌太惨了，可能要反弹
        >
        > **第4层 — 成交量（柱状图）**
        > - 柱子越高 = 当天交易越活跃，越多人在买卖
        """
    )
    fig = create_kline_chart(kline_df, stock_name)
    st.plotly_chart(fig, use_container_width=True)

    # ============== 最新数据 + 人话 ==============
    st.subheader("最新交易日关键数据")
    if not kline_df.empty:
        last = kline_df.iloc[-1]
        cols = st.columns(3)
        cols[0].metric("收盘价", f"¥{last['close']:.2f}")
        cols[1].metric("涨跌幅", f"{last.get('pct_change', 0):.2f}%")
        cols[2].metric("成交量", f"{last['volume']:,.0f}")

        st.markdown("---")
        st.markdown("#### 各项指标一句话解读")

        # --- MA均线 ---
        ma5 = last.get("MA5")
        ma20 = last.get("MA20")
        ma60 = last.get("MA60")
        close = last["close"]

        st.markdown("##### 📏 均线（MA）— 用来看趋势方向")
        st.caption("均线就是过去N天收盘价的平均值。好比\"最近N天买入的人，平均花了多少钱\"。股价在均线上方=大部分人赚钱=趋势偏好；反之偏差。")
        ma_items = []
        if pd.notna(ma5):
            status = "✅ 股价在上方（短线偏强）" if close > ma5 else "⚠️ 股价在下方（短线偏弱）"
            ma_items.append(f"- **MA5（5日均线/周线）**: ¥{ma5:.2f} → {status}")
        if pd.notna(ma20):
            status = "✅ 股价在上方（中线偏强）" if close > ma20 else "⚠️ 股价在下方（中线偏弱）"
            ma_items.append(f"- **MA20（20日均线/月线）**: ¥{ma20:.2f} → {status}")
        if pd.notna(ma60):
            status = "✅ 站上牛熊线（中期看好）" if close > ma60 else "⚠️ 跌破牛熊线（中期偏弱）"
            ma_items.append(f"- **MA60（60日均线/季线）**: ¥{ma60:.2f} → {status}")
            ma_items.append("  - 💬 *60日线被很多老股民叫\"生命线\"，股价站在它上面就是牛市状态，跌破就要小心*")
        if ma_items:
            st.markdown("\n".join(ma_items))

        # --- MACD ---
        st.markdown("---")
        st.markdown("##### 📊 MACD — 用来判断买卖时机")
        st.caption("MACD由三部分组成：DIF线（快线）、DEA线（慢线）、红绿柱子。你可以把它想象成\"涨跌的力量对比\"。")
        dif = last.get("DIF")
        dea = last.get("DEA")
        macd_val = last.get("MACD")
        if pd.notna(dif) and pd.notna(dea):
            macd_lines = []
            if dif > 0 and dea > 0:
                macd_lines.append("- 📍 DIF和DEA都在零轴**上方** → 整体处于**多头市场**（偏强）")
            elif dif < 0 and dea < 0:
                macd_lines.append("- 📍 DIF和DEA都在零轴**下方** → 整体处于**空头市场**（偏弱）")
            else:
                macd_lines.append("- 📍 DIF和DEA一上一下 → 处于**转换期**，方向不明")

            if dif > dea:
                macd_lines.append("- 📍 DIF在DEA上方 → **多头占优**，如果刚刚上穿就叫\"金叉\"（买入信号）")
            else:
                macd_lines.append("- 📍 DIF在DEA下方 → **空头占优**，如果刚刚下穿就叫\"死叉\"（卖出信号）")

            if pd.notna(macd_val):
                if macd_val > 0:
                    macd_lines.append(f"- 📍 MACD柱={macd_val:.4f}（**红柱**）→ 上涨动力在增强")
                else:
                    macd_lines.append(f"- 📍 MACD柱={macd_val:.4f}（**绿柱**）→ 下跌动力在增强")

            macd_lines.append("- 💬 *最经典的用法：零轴上方出现金叉=强烈买入；零轴下方出现死叉=强烈卖出*")
            st.markdown("\n".join(macd_lines))

        # --- RSI ---
        st.markdown("---")
        st.markdown("##### 🌡️ RSI（相对强弱指数）— 用来看涨跌是否过头")
        st.caption("RSI就像股价的\"体温计\"，数值在0-100之间。太高了=发烧了（涨过头），太低了=体温过低（跌过头）。")
        rsi = last.get("RSI")
        if pd.notna(rsi):
            if rsi > 80:
                rsi_text = f"- 🔴 **RSI = {rsi:.1f}**（>80 超买区）→ 涨太猛了！就像短跑冲刺后需要喘口气，短期有回调风险"
            elif rsi > 60:
                rsi_text = f"- 🟢 **RSI = {rsi:.1f}**（60-80 偏强区）→ 上涨趋势中，动力还算充沛，不用太担心"
            elif rsi > 40:
                rsi_text = f"- 🟡 **RSI = {rsi:.1f}**（40-60 中性区）→ 多空平衡，方向不明，先观望"
            elif rsi > 20:
                rsi_text = f"- 🔴 **RSI = {rsi:.1f}**（20-40 偏弱区）→ 下跌动力较强，还没到抄底的时候"
            else:
                rsi_text = f"- 🟢 **RSI = {rsi:.1f}**（<20 超卖区）→ 跌惨了！物极必反，可能要反弹了"
            st.markdown(rsi_text)
            st.markdown("- 💬 *记住口诀：80以上\"发烧\"要降温，20以下\"冻僵\"要回暖*")

        # --- KDJ ---
        st.markdown("---")
        st.markdown("##### ⚡ KDJ（随机指标）— 短线买卖点神器")
        st.caption("KDJ和RSI类似，但更灵敏，适合做短线（几天内的操作）。有K、D、J三条线，其中J线最灵敏。")
        k_val = last.get("K")
        d_val = last.get("D")
        j_val = last.get("J")
        if pd.notna(k_val) and pd.notna(d_val) and pd.notna(j_val):
            kdj_lines = [f"- 📍 K={k_val:.1f}  D={d_val:.1f}  J={j_val:.1f}"]
            if j_val > 100:
                kdj_lines.append("- 🔴 **J值>100：极度超买！** → 就像弹簧被拉到极限，随时可能弹回来（短线见顶概率大）")
            elif j_val < 0:
                kdj_lines.append("- 🟢 **J值<0：极度超卖！** → 弹簧被压到极限，随时可能反弹（短线见底概率大）")
            elif k_val > d_val:
                kdj_lines.append("- 🟢 K在D上方 → 短线偏多，如果是刚上穿=金叉买入信号")
            else:
                kdj_lines.append("- 🔴 K在D下方 → 短线偏空，如果是刚下穿=死叉卖出信号")
            kdj_lines.append("- 💬 *KDJ特别灵敏，信号很多但假信号也多，不要只看它一个就做决定*")
            st.markdown("\n".join(kdj_lines))

        # --- 布林带 ---
        st.markdown("---")
        st.markdown("##### 🎯 布林带（BOLL）— 股价的\"安全通道\"")
        st.caption("布林带有上中下三条线，形成一个通道。股价90%以上的时间都在这个通道里运行。碰到上边界=到顶了，碰到下边界=到底了。")
        boll_up = last.get("BOLL_UP")
        boll_mid = last.get("BOLL_MID")
        boll_dn = last.get("BOLL_DN")
        if pd.notna(boll_up) and pd.notna(boll_dn) and pd.notna(boll_mid):
            boll_lines = [
                f"- 📍 上轨 ¥{boll_up:.2f} | 中轨 ¥{boll_mid:.2f} | 下轨 ¥{boll_dn:.2f} | 当前 ¥{close:.2f}"
            ]
            if close > boll_up:
                boll_lines.append("- 🔴 **股价突破上轨！** → 已经冲出通道，涨过头了，注意回落风险")
            elif close < boll_dn:
                boll_lines.append("- 🟢 **股价跌破下轨！** → 跌出通道了，跌过头了，可能要反弹")
            elif close > boll_mid:
                boll_lines.append("- 🟢 股价在中轨上方 → 偏强运行，中轨是支撑位")
            else:
                boll_lines.append("- 🔴 股价在中轨下方 → 偏弱运行，中轨是阻力位")

            # 通道宽度
            boll_width = (boll_up - boll_dn) / boll_mid * 100
            if boll_width < 5:
                boll_lines.append(f"- ⚡ 通道很窄（宽度{boll_width:.1f}%）→ **变盘信号！** 股价即将选择方向，大涨或大跌")
            elif boll_width > 15:
                boll_lines.append(f"- 📍 通道很宽（宽度{boll_width:.1f}%）→ 趋势已经确立，跟着趋势走就行")
            boll_lines.append("- 💬 *布林带缩口（三条线靠很近）是最值得关注的信号，意味着\"暴风雨前的平静\"*")
            st.markdown("\n".join(boll_lines))

        # --- 成交量 ---
        st.markdown("---")
        st.markdown("##### 📦 成交量 — 市场的\"人气指标\"")
        st.caption("成交量就是当天有多少股票被买卖。量大=很多人在交易=关注度高；量小=没人交易=市场冷淡。")
        vol = last.get("volume")
        vol_ma5 = last.get("VOL_MA5")
        if pd.notna(vol) and pd.notna(vol_ma5) and vol_ma5 > 0:
            vol_ratio = vol / vol_ma5
            vol_lines = [f"- 📍 今日成交量是近5天平均的 **{vol_ratio:.1f}倍**"]
            if vol_ratio > 2:
                vol_lines.append("- ⚡ **放量！** 交易特别活跃。如果配合上涨=大资金在抢筹（好事）；配合下跌=大资金在出逃（坏事）")
            elif vol_ratio > 1.3:
                vol_lines.append("- 📍 温和放量 → 交易比平时活跃一些，关注股价方向")
            elif vol_ratio < 0.5:
                vol_lines.append("- 📍 **严重缩量** → 没什么人交易，市场观望情绪浓。如果在下跌中缩量，可能快见底了")
            else:
                vol_lines.append("- 📍 成交量正常，没什么特别信号")
            vol_lines.append("- 💬 *记住：\"量为价先\"——成交量的变化往往领先于股价变化。突然放量一定要重视！*")
            st.markdown("\n".join(vol_lines))

    # ============== 综合技术信号 ==============
    st.markdown("---")
    st.subheader("🚦 综合信号红绿灯")
    st.markdown(
        "> 下面把所有技术指标的结论汇总在一起。\n"
        "> 🟢 = 这个指标觉得会涨（看多） | 🔴 = 觉得会跌（看空） | 🟡 = 说不准（中性）\n"
        "> **当大部分灯都是绿色时，技术面偏好；大部分红色时，技术面偏差。**"
    )

    signals = generate_signals(kline_df)

    bullish = sum(1 for _, d, _, _ in signals if d == "看多")
    bearish = sum(1 for _, d, _, _ in signals if d == "看空")
    neutral = sum(1 for _, d, _, _ in signals if d == "中性")
    total_sig = len(signals)

    sig_cols = st.columns(3)
    sig_cols[0].metric("🟢 看多信号", f"{bullish} 个")
    sig_cols[1].metric("🔴 看空信号", f"{bearish} 个")
    sig_cols[2].metric("🟡 中性信号", f"{neutral} 个")

    if total_sig > 0:
        if bullish > bearish + neutral:
            st.success(f"📣 **技术面总结：偏多！** {bullish}/{total_sig} 个指标看涨，技术面给出的信号整体偏积极。但记住，技术分析不是算命，一定要设好止损。")
        elif bearish > bullish + neutral:
            st.error(f"📣 **技术面总结：偏空！** {bearish}/{total_sig} 个指标看跌，短期内技术面不太乐观。如果持有建议注意风险，空仓的别急着抄底。")
        elif bullish > bearish:
            st.info(f"📣 **技术面总结：中性偏多。** 看多信号({bullish}个)略多于看空({bearish}个)，方向还不够明确，可以小仓位关注。")
        elif bearish > bullish:
            st.warning(f"📣 **技术面总结：中性偏空。** 看空信号({bearish}个)略多于看多({bullish}个)，建议再观望观望。")
        else:
            st.warning(f"📣 **技术面总结：多空拉锯！** 看多和看空信号差不多，市场还在犹豫，最好等方向明确再动手。")

    for name, direction, score, comment in signals:
        icon = "🟢" if direction == "看多" else "🔴" if direction == "看空" else "🟡"
        with st.expander(f"{icon} {name} — {direction} (评分: {score}/100)", expanded=False):
            st.write(comment)
            st.progress(score / 100)

    # --- 原始数据 ---
    with st.expander("🔍 查看原始K线数据（给想深入研究的同学）"):
        st.caption("这是最近20天的原始数据，包含了所有技术指标的数值。刚入门的话看不懂很正常，慢慢来。")
        st.dataframe(
            kline_df.tail(20)[["date", "open", "high", "low", "close",
                               "volume", "pct_change", "MA5", "MA20",
                               "RSI", "K", "D", "J", "DIF", "DEA", "MACD"]],
            use_container_width=True,
        )


# ==================== Tab 3: 消息面 ====================
with tab3:
    st.header("消息面分析")
    st.info(
        "消息面分析 = 看新闻 + 看资金 + 看商品价格 + 看机构观点，综合判断市场情绪。\n\n"
        "**支持AI大模型深度分析！** 在左侧边栏配置API密钥后，点击下方按钮即可获得专业级分析报告。"
    )

    with st.spinner("正在加载消息面数据（首次较慢，之后秒开）..."):
        news_df, sentiment, capital_flow, institution_df, commodity = _load_news(stock_name)
        sector_flow = _load_sector_flow()
        market_sent = _load_market_sentiment()
        north_flow = _load_north_flow()

    # ============================
    # Section 0: AI 大模型深度分析（自动执行）
    # ============================
    st.subheader("AI大模型深度分析")

    if llm_api_key:
        # 缓存key：股票名+模型，换股票或换模型自动重跑
        cache_key = f"llm_result_{stock_name}_{llm_model_id}"

        # 自动运行：如果还没有分析结果，自动调用大模型
        if cache_key not in st.session_state:
            with st.spinner(
                f"AI ({llm_model_name.split('—')[0].strip()}) 正在自动分析 {stock_name} 的消息面，"
                "首次需要30-90秒，请稍候..."
            ):
                data_text = format_news_data_for_llm(
                    stock_name, news_df, sentiment, capital_flow,
                    institution_df, commodity,
                    sector_flow=sector_flow,
                    market_sent=market_sent,
                    north_flow=north_flow,
                )
                analysis = llm_analyze_news(
                    stock_name, data_text, llm_api_key, llm_model_id,
                )
                st.session_state[cache_key] = analysis

        # 显示分析结果
        st.markdown(st.session_state[cache_key])
        st.markdown("---")

        # 重新分析按钮
        if st.button("重新分析", key="re_analyze"):
            del st.session_state[cache_key]
            st.rerun()
        st.caption(f"模型: {llm_model_id} | 切换股票或模型自动重新分析")
    else:
        st.warning(
            "**在左侧边栏填入 OpenRouter API 密钥即可自动开始AI分析。**\n\n"
            "**3步搞定：**\n"
            "1. 打开 openrouter.ai 注册账号（新用户有免费额度）\n"
            "2. 进入 Keys 页面，点击 Create Key\n"
            "3. 复制密钥，粘贴到左侧「OpenRouter API密钥」输入框\n\n"
            "配置好后，AI会自动帮你逐条分析每条新闻对股价的影响，全程大白话。"
        )

    # ============================
    # Section 1: 消息面快览
    # ============================
    st.subheader("消息面快览")
    overview_cols = st.columns(4)
    overview_cols[0].metric("情绪评分", f"{sentiment['score']}/100")
    overview_cols[1].metric("正面消息", f"{sentiment['positive']}条")
    overview_cols[2].metric("负面消息", f"{sentiment['negative']}条")
    overview_cols[3].metric("中性消息", f"{sentiment['neutral']}条")

    if sentiment["score"] >= 70:
        st.success(
            "近期新闻情绪偏正面！\n\n"
            "**人话**: 好消息比坏消息多，市场对这只股票的看法比较乐观。"
        )
    elif sentiment["score"] <= 30:
        st.error(
            "近期新闻情绪偏负面！\n\n"
            "**人话**: 坏消息比好消息多，市场有点担忧，需要注意风险。"
        )
    else:
        st.warning(
            "近期新闻情绪中性。\n\n"
            "**人话**: 好消息和坏消息差不多，市场还在观望，方向不明确。"
        )

    # ============================
    # Section 2: 商品价格
    # ============================
    st.subheader("核心商品价格（矿业股的命根子）")
    st.caption(
        "人话解释：矿业公司靠卖铜和金赚钱。铜价/金价涨了公司就赚得多，"
        "跌了就赚得少。所以商品价格是影响矿业股利润最重要的因素！"
    )
    if commodity:
        com_cols = st.columns(len(commodity))
        for i, (name, info) in enumerate(commodity.items()):
            price = info.get("最新价", "N/A")
            chg = info.get("涨跌幅", "")
            com_cols[i].metric(name, price, delta=chg if chg else None)
    else:
        st.warning("暂未获取到商品价格数据")

    # 大盘参考
    if market_sent:
        st.markdown("**大盘参考**")
        ms_cols = st.columns(len(market_sent))
        for i, (idx_name, idx_info) in enumerate(market_sent.items()):
            ms_cols[i].metric(
                idx_name,
                idx_info.get("收盘价", "N/A"),
                delta=idx_info.get("涨跌幅", None),
            )
        st.caption("人话解释：大盘涨，大部分股票跟着涨；大盘跌，大部分股票跟着跌。矿业股也不例外。")

    # ============================
    # Section 3: 新闻列表（带情绪标签）
    # ============================
    st.subheader("最新新闻")
    st.caption(
        "人话解释：看最近的新闻标题，感受市场在讨论什么。"
        "带 [正面] 标签的是好消息，[负面] 是坏消息。"
    )
    if not news_df.empty:
        title_col = None
        for c in ["新闻标题", "标题", "title"]:
            if c in news_df.columns:
                title_col = c
                break
        time_col = None
        for c in ["发布时间", "时间", "datetime", "新闻发布时间"]:
            if c in news_df.columns:
                time_col = c
                break
        url_col = None
        for c in ["新闻链接", "链接", "url"]:
            if c in news_df.columns:
                url_col = c
                break

        sent_details = sentiment.get("details", [])
        for idx, (_, row) in enumerate(news_df.head(20).iterrows()):
            title = row[title_col] if title_col else "无标题"
            time_str = row[time_col] if time_col else ""
            url = row[url_col] if url_col else None

            # 情绪标签
            tag = ""
            if idx < len(sent_details):
                d = sent_details[idx]
                if d["label"] == "positive":
                    tag = " `正面`"
                elif d["label"] == "negative":
                    tag = " `负面`"

            if url:
                st.markdown(f"- **{time_str}** [{title}]({url}){tag}")
            else:
                st.markdown(f"- **{time_str}** {title}{tag}")
    else:
        st.warning("暂未获取到新闻数据")

    # ============================
    # Section 4: 资金流向
    # ============================
    st.subheader("资金流向（大资金在买还是在卖？）")
    st.caption(
        "人话解释：'主力'就是大资金（基金、机构等）。他们买入=看好这只股票，卖出=不看好。"
        "虽然不是100%准，但大资金的方向比散户的方向参考价值大得多。"
    )

    if "今日主力净流入" in capital_flow:
        st.markdown("**今日主力资金**")
        flow_info = {k: str(v) for k, v in capital_flow["今日主力净流入"].items()}
        st.json(flow_info)

    if "日度资金流向" in capital_flow:
        st.markdown("**近10日资金流向**")
        st.dataframe(capital_flow["日度资金流向"].astype(str), use_container_width=True)
        st.caption(
            "看最右边几列的「净流入」数值。连续多日净流入=大资金在持续买入（好信号）；"
            "连续多日净流出=大资金在持续卖出（坏信号）。偶尔一天不用太在意。"
        )

    if not capital_flow:
        st.warning("暂未获取到资金流向数据")

    # ============================
    # Section 5: 行业板块资金流
    # ============================
    if sector_flow is not None and not sector_flow.empty:
        st.subheader("有色金属/矿业板块资金流向")
        st.caption(
            "人话解释：不光看个股，还要看整个行业。如果整个有色金属板块都被资金追捧，"
            "那矿业股也会水涨船高（'板块效应'）。反过来，如果整个板块都被抛弃，个股也难独善其身。"
        )
        st.dataframe(sector_flow.astype(str), use_container_width=True)

    # ============================
    # Section 6: 北向资金
    # ============================
    if north_flow is not None and not north_flow.empty:
        st.subheader("北向资金（外资动向）")
        st.caption(
            "人话解释：'北向资金'就是外国投资者通过沪/深股通买A股的钱。"
            "外资通常被认为是'聪明钱'，他们持续买入一般是个好信号。"
            "矿业是外资偏爱的板块之一。"
        )
        st.dataframe(north_flow.astype(str), use_container_width=True)

    # ============================
    # Section 7: 机构研报
    # ============================
    st.subheader("机构盈利预测（券商怎么看？）")
    st.caption(
        "人话解释：券商分析师会预测公司未来能赚多少钱。"
        "如果多家券商都看好并且上调预测=市场一致看好；"
        "预测下调=市场预期变差。参考就好，券商预测也经常不准。"
    )
    if not institution_df.empty:
        st.dataframe(institution_df.astype(str), use_container_width=True)
    else:
        st.warning("暂未获取到机构研报数据")


# ==================== Tab 4: 综合评分 ====================
with tab4:
    st.header("🎯 综合评分")
    st.info("💡 综合三个维度的分析结果，给出量化评分和操作建议。注意：此评分仅供学习参考，不构成投资建议！")

    # 计算各维度分数
    # 基本面
    fund_scores = [s for _, _, s, _ in scores if s is not None]
    fund_avg = int(np.mean(fund_scores)) if fund_scores else 50

    # 技术面
    tech_scores = [s for _, _, s, _ in signals if s is not None]
    tech_avg = int(np.mean(tech_scores)) if tech_scores else 50

    # 消息面
    news_score = sentiment["score"]

    # 综合（基本面30% + 技术面40% + 消息面30%）
    overall = int(fund_avg * 0.3 + tech_avg * 0.4 + news_score * 0.3)

    st.subheader("各维度评分")
    score_cols = st.columns(4)

    def _score_color(s):
        if s >= 70:
            return "🟢"
        elif s >= 40:
            return "🟡"
        else:
            return "🔴"

    score_cols[0].metric(f"{_score_color(fund_avg)} 基本面", f"{fund_avg}/100")
    score_cols[1].metric(f"{_score_color(tech_avg)} 技术面", f"{tech_avg}/100")
    score_cols[2].metric(f"{_score_color(news_score)} 消息面", f"{news_score}/100")
    score_cols[3].metric(f"{_score_color(overall)} 综合评分", f"{overall}/100")

    # 进度条
    st.markdown("**基本面评分**")
    st.progress(fund_avg / 100)
    st.markdown("**技术面评分**")
    st.progress(tech_avg / 100)
    st.markdown("**消息面评分**")
    st.progress(news_score / 100)
    st.markdown("**━━━ 综合评分 ━━━**")
    st.progress(overall / 100)

    # 操作建议
    st.subheader("量化信号解读")
    if overall >= 75:
        st.success(f"""
        **综合评分: {overall}/100 — 偏多**

        三个维度综合显示该股目前处于较好状态：
        - 基本面估值合理或偏低
        - 技术面多数指标看多
        - 消息面情绪偏正面

        📖 教学提示: 高分不代表"现在就该买"，还需要考虑仓位管理和止损策略。
        建议结合自身风险承受能力做决定。
        """)
    elif overall >= 50:
        st.warning(f"""
        **综合评分: {overall}/100 — 中性偏多**

        信号不够统一，多空有分歧：
        - 部分指标看多，部分指标看空
        - 可能处于方向选择期

        📖 教学提示: 中性评分时最好的策略是"观望等待"，等信号更加明确再行动。
        或者采用小仓位试探。
        """)
    elif overall >= 30:
        st.warning(f"""
        **综合评分: {overall}/100 — 中性偏空**

        多数指标偏弱：
        - 基本面可能存在估值压力
        - 技术面偏空头信号
        - 消息面可能有负面因素

        📖 教学提示: 偏空时应以防守为主，已持有的考虑减仓，空仓的不宜追入。
        """)
    else:
        st.error(f"""
        **综合评分: {overall}/100 — 偏空**

        三个维度综合偏负面：
        - 估值可能偏高或基本面转弱
        - 技术面空头信号明显
        - 消息面情绪偏悲观

        📖 教学提示: 低分时需要耐心等待底部信号出现。
        "别人恐惧时贪婪"的前提是基本面没有实质性恶化。
        """)

    # 三维雷达图
    st.subheader("三维分析雷达图")
    import plotly.graph_objects as go_radar
    fig_radar = go_radar.Figure(data=go_radar.Scatterpolar(
        r=[fund_avg, tech_avg, news_score, fund_avg],
        theta=["基本面", "技术面", "消息面", "基本面"],
        fill="toself",
        fillcolor="rgba(99, 110, 250, 0.2)",
        line=dict(color="rgb(99, 110, 250)"),
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=400,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")
    st.caption("""
    ⚠️ **免责声明**: 本工具仅供学习交流使用，不构成任何投资建议。
    评分基于公开数据的量化计算，存在滞后性和局限性。投资有风险，入市需谨慎。
    """)


# ==================== Tab 5: 知识课堂 ====================
with tab5:
    st.header("📖 量化投资知识课堂")
    st.markdown("系统学习基本面、技术面、消息面的分析方法，专注矿业股特色。")

    teach_tab1, teach_tab2, teach_tab3, teach_tab4 = st.tabs([
        "基本面教学", "技术面教学", "消息面教学", "综合分析方法论"
    ])

    with teach_tab1:
        st.markdown(fund_teach())

    with teach_tab2:
        st.markdown(tech_teach())

    with teach_tab3:
        st.markdown(news_teach())

    with teach_tab4:
        st.markdown("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📖 三维综合分析方法论
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【为什么需要三维分析？】
单一维度分析都有局限性：
- 只看基本面：好公司也会因为情绪或技术面原因大跌
- 只看技术面：技术指标可能被基本面突变打破
- 只看消息面：消息可能已被价格反映（"买预期卖事实"）

三维综合分析 = 基本面选股 + 技术面择时 + 消息面催化

【分析框架】

第一步：基本面定方向（值不值得买？）
├── 估值是否合理？（PE/PB与历史和行业对比）
├── 盈利能力如何？（ROE趋势、利润增长率）
├── 财务是否健康？（负债率、现金流）
└── 结论：该股是否有投资价值？

第二步：技术面定时机（什么时候买？）
├── 趋势方向？（均线排列、MACD位置）
├── 当前位置？（RSI/KDJ超买超卖）
├── 支撑阻力？（布林带、关键均线）
└── 结论：当前是否是好的入场/出场时机？

第三步：消息面定催化（有没有催化剂？）
├── 近期有无重大利好/利空？
├── 商品价格趋势如何？
├── 资金流向如何？（主力在买还是在卖？）
└── 结论：是否有催化剂推动股价？

【本工具评分权重】
- 基本面: 30% — 矿业股周期性强，基本面会随商品价格大幅波动
- 技术面: 40% — 技术面反映最新的市场博弈结果
- 消息面: 30% — 矿业股受商品和政策消息影响大

【矿业股投资的特殊考量】
1. 周期性: 矿业是强周期行业，牛熊切换剧烈
2. 商品价格: 铜/金/钼等商品价格是利润核心变量
3. 产量增长: 新矿投产可以对冲价格下跌
4. 成本曲线: 低成本矿山在行业下行时更抗跌
5. 地缘风险: 海外矿山面临政治、政策风险
6. 汇率影响: 海外收入受人民币汇率影响

【投资纪律】
1. 设定止损线（如-8%），严格执行
2. 不要All-in，合理分散和控制仓位
3. 长线看基本面，短线看技术面
4. 不追涨杀跌，逆向思维
5. 持续学习，记录投资日志
        """)

    st.markdown("---")
    st.caption("📚 本知识内容仅供学习参考，建议结合更多权威教材深入学习。")
