"""
技术面分析模块 - 紫金矿业(601899) & 洛阳钼业(603993)
教学型量化分析：MA/MACD/RSI/KDJ/BOLL/成交量
"""

import akshare as ak
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STOCK_MAP = {
    "紫金矿业": "601899",
    "洛阳钼业": "603993",
}


def get_kline_data(stock_name: str, period: str = "daily",
                   days: int = 250) -> pd.DataFrame:
    """获取K线数据并计算技术指标"""
    code = STOCK_MAP[stock_name]

    df = ak.stock_zh_a_hist(
        symbol=code, period=period, adjust="qfq"
    )

    # 统一列名
    df = df.rename(columns={
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "振幅": "amplitude",
        "涨跌幅": "pct_change", "涨跌额": "change",
        "换手率": "turnover",
    })
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 只取最近N天
    df = df.tail(days).reset_index(drop=True)

    # ---- 计算技术指标 ----
    _calc_ma(df)
    _calc_macd(df)
    _calc_rsi(df)
    _calc_kdj(df)
    _calc_boll(df)
    _calc_volume_ma(df)

    return df


# ===================== 指标计算 =====================

def _calc_ma(df: pd.DataFrame):
    for n in [5, 10, 20, 60, 120]:
        df[f"MA{n}"] = df["close"].rolling(n).mean()


def _calc_macd(df: pd.DataFrame, fast=12, slow=26, signal=9):
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["DIF"] = ema_fast - ema_slow
    df["DEA"] = df["DIF"].ewm(span=signal, adjust=False).mean()
    df["MACD"] = 2 * (df["DIF"] - df["DEA"])


def _calc_rsi(df: pd.DataFrame, period=14):
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))


def _calc_kdj(df: pd.DataFrame, n=9, m1=3, m2=3):
    low_n = df["low"].rolling(n).min()
    high_n = df["high"].rolling(n).max()
    rsv = (df["close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    df["K"] = rsv.ewm(com=m1 - 1, adjust=False).mean()
    df["D"] = df["K"].ewm(com=m2 - 1, adjust=False).mean()
    df["J"] = 3 * df["K"] - 2 * df["D"]


def _calc_boll(df: pd.DataFrame, n=20, k=2):
    df["BOLL_MID"] = df["close"].rolling(n).mean()
    std = df["close"].rolling(n).std()
    df["BOLL_UP"] = df["BOLL_MID"] + k * std
    df["BOLL_DN"] = df["BOLL_MID"] - k * std


def _calc_volume_ma(df: pd.DataFrame):
    df["VOL_MA5"] = df["volume"].rolling(5).mean()
    df["VOL_MA10"] = df["volume"].rolling(10).mean()


# ===================== 信号判断 =====================

def generate_signals(df: pd.DataFrame) -> list:
    """
    生成技术信号列表，每条包含：(指标名, 信号方向, 评分, 教学解读)
    信号方向: "看多" / "看空" / "中性"
    """
    if df.empty:
        return []

    signals = []
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last

    # ----- MA 均线系统 -----
    ma5, ma10, ma20, ma60 = last.get("MA5"), last.get("MA10"), last.get("MA20"), last.get("MA60")
    close = last["close"]

    if ma5 is not None and ma20 is not None:
        if ma5 > ma10 > ma20:
            signals.append(("均线排列", "看多", 80,
                "MA5>MA10>MA20 多头排列，短中期趋势向上。均线多头排列是最基本的趋势确认信号。"))
        elif ma5 < ma10 < ma20:
            signals.append(("均线排列", "看空", 25,
                "MA5<MA10<MA20 空头排列，短中期趋势向下。均线空头排列说明短期下跌趋势明确。"))
        else:
            signals.append(("均线排列", "中性", 50,
                "均线交织，趋势不明朗，等待方向选择。"))

    if ma60 is not None:
        if close > ma60:
            signals.append(("60日均线", "看多", 70,
                f"股价({close:.2f})站上60日均线({ma60:.2f})，中期趋势偏强。60日线被视为'生命线'。"))
        else:
            signals.append(("60日均线", "看空", 35,
                f"股价({close:.2f})跌破60日均线({ma60:.2f})，中期趋势偏弱。"))

    # ----- MACD -----
    dif, dea, macd = last.get("DIF"), last.get("DEA"), last.get("MACD")
    prev_macd = prev.get("MACD")
    if dif is not None and dea is not None:
        if dif > dea and prev.get("DIF", 0) <= prev.get("DEA", 0):
            signals.append(("MACD金叉", "看多", 85,
                "DIF上穿DEA形成金叉，买入信号。MACD金叉是最经典的买入指标之一，尤其在零轴上方更强。"))
        elif dif < dea and prev.get("DIF", 0) >= prev.get("DEA", 0):
            signals.append(("MACD死叉", "看空", 20,
                "DIF下穿DEA形成死叉，卖出信号。零轴下方的死叉尤其危险。"))
        elif dif > 0 and dea > 0:
            signals.append(("MACD", "看多", 65,
                f"DIF({dif:.3f})和DEA({dea:.3f})均在零轴上方，整体偏多。"))
        elif dif < 0 and dea < 0:
            signals.append(("MACD", "看空", 35,
                f"DIF({dif:.3f})和DEA({dea:.3f})均在零轴下方，整体偏空。"))
        else:
            signals.append(("MACD", "中性", 50, "MACD处于过渡状态，观望为宜。"))

    # ----- RSI -----
    rsi = last.get("RSI")
    if rsi is not None:
        if rsi > 80:
            signals.append(("RSI", "看空", 20,
                f"RSI={rsi:.1f} 超买区间(>80)。RSI衡量涨跌动能，超买意味着短期涨幅过大，有回调压力。"))
        elif rsi > 60:
            signals.append(("RSI", "看多", 70,
                f"RSI={rsi:.1f} 偏强区间(60-80)。上涨动能充沛但未过热。"))
        elif rsi > 40:
            signals.append(("RSI", "中性", 50,
                f"RSI={rsi:.1f} 中性区间(40-60)。多空力量均衡。"))
        elif rsi > 20:
            signals.append(("RSI", "看空", 35,
                f"RSI={rsi:.1f} 偏弱区间(20-40)。下跌动能较强。"))
        else:
            signals.append(("RSI", "看多", 75,
                f"RSI={rsi:.1f} 超卖区间(<20)。短期跌幅过大，可能迎来反弹。"))

    # ----- KDJ -----
    k, d, j = last.get("K"), last.get("D"), last.get("J")
    if k is not None and d is not None:
        if j is not None and j > 100:
            signals.append(("KDJ", "看空", 25,
                f"J={j:.1f} 超买。KDJ中J值>100为极度超买，短线回调概率大。"))
        elif j is not None and j < 0:
            signals.append(("KDJ", "看多", 80,
                f"J={j:.1f} 超卖。J值<0为极度超卖，短线反弹概率大。"))
        elif k > d and prev.get("K", 0) <= prev.get("D", 0):
            signals.append(("KDJ金叉", "看多", 75,
                "K线上穿D线，短线买入信号。KDJ是超短线指标，灵敏度高。"))
        elif k < d and prev.get("K", 0) >= prev.get("D", 0):
            signals.append(("KDJ死叉", "看空", 30,
                "K线下穿D线，短线卖出信号。"))
        else:
            signals.append(("KDJ", "中性", 50,
                f"K={k:.1f} D={d:.1f} J={f'{j:.1f}' if j is not None else 'N/A'}，暂无明确信号。"))

    # ----- BOLL -----
    boll_up = last.get("BOLL_UP")
    boll_dn = last.get("BOLL_DN")
    boll_mid = last.get("BOLL_MID")
    if boll_up is not None and boll_dn is not None:
        if close > boll_up:
            signals.append(("布林带", "看空", 25,
                f"股价突破布林上轨({boll_up:.2f})，短期超买，注意回落风险。"))
        elif close < boll_dn:
            signals.append(("布林带", "看多", 75,
                f"股价跌破布林下轨({boll_dn:.2f})，短期超卖，可能迎来反弹。"))
        elif close > boll_mid:
            signals.append(("布林带", "看多", 60,
                f"股价在布林中轨({boll_mid:.2f})上方运行，偏强。"))
        else:
            signals.append(("布林带", "看空", 40,
                f"股价在布林中轨({boll_mid:.2f})下方运行，偏弱。"))

    # ----- 成交量 -----
    vol = last.get("volume")
    vol_ma5 = last.get("VOL_MA5")
    if vol is not None and vol_ma5 is not None and vol_ma5 > 0:
        vol_ratio = vol / vol_ma5
        if vol_ratio > 2:
            signals.append(("成交量", "中性", 50,
                f"今日成交量是5日均量的{vol_ratio:.1f}倍，放量明显。放量上涨=强势；放量下跌=恐慌。"))
        elif vol_ratio > 1.3:
            signals.append(("成交量", "中性", 55,
                f"成交量温和放大({vol_ratio:.1f}倍于5日均量)，关注量价配合。"))
        elif vol_ratio < 0.6:
            signals.append(("成交量", "中性", 45,
                f"成交量萎缩({vol_ratio:.1f}倍于5日均量)，缩量表示市场观望情绪浓。"))
        else:
            signals.append(("成交量", "中性", 50, "成交量正常。"))

    return signals


# ===================== Plotly 图表 =====================

def create_kline_chart(df: pd.DataFrame, stock_name: str) -> go.Figure:
    """创建带技术指标的K线图"""
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=[
            f"{stock_name} K线图 + 均线 + 布林带",
            "MACD", "RSI / KDJ", "成交量"
        ],
    )

    # --- Row 1: K线 + MA + BOLL ---
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"], name="K线",
        increasing_line_color="#ef5350",   # 红涨
        decreasing_line_color="#26a69a",   # 绿跌
    ), row=1, col=1)

    colors = {"MA5": "#ff9800", "MA10": "#2196f3", "MA20": "#9c27b0", "MA60": "#4caf50"}
    for ma, color in colors.items():
        if ma in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df[ma], name=ma,
                line=dict(width=1, color=color),
            ), row=1, col=1)

    if "BOLL_UP" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["BOLL_UP"], name="BOLL上轨",
            line=dict(width=1, dash="dot", color="gray"), opacity=0.5,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["BOLL_DN"], name="BOLL下轨",
            line=dict(width=1, dash="dot", color="gray"), opacity=0.5,
            fill="tonexty", fillcolor="rgba(200,200,200,0.1)",
        ), row=1, col=1)

    # --- Row 2: MACD ---
    bar_colors = ["#ef5350" if v >= 0 else "#26a69a" for v in df["MACD"].fillna(0)]
    fig.add_trace(go.Bar(
        x=df["date"], y=df["MACD"], name="MACD柱", marker_color=bar_colors,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["DIF"], name="DIF",
        line=dict(width=1, color="#ff9800"),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["DEA"], name="DEA",
        line=dict(width=1, color="#2196f3"),
    ), row=2, col=1)

    # --- Row 3: RSI + KDJ ---
    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["RSI"], name="RSI",
            line=dict(width=1, color="#e91e63"),
        ), row=3, col=1)
    for line_name, color in [("K", "#ff9800"), ("D", "#2196f3"), ("J", "#9c27b0")]:
        if line_name in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df[line_name], name=line_name,
                line=dict(width=1, color=color),
            ), row=3, col=1)

    # RSI 超买超卖线
    fig.add_hline(y=80, line_dash="dash", line_color="red", opacity=0.3, row=3, col=1)
    fig.add_hline(y=20, line_dash="dash", line_color="green", opacity=0.3, row=3, col=1)

    # --- Row 4: 成交量 ---
    vol_colors = ["#ef5350" if df["close"].iloc[i] >= df["open"].iloc[i]
                  else "#26a69a" for i in range(len(df))]
    fig.add_trace(go.Bar(
        x=df["date"], y=df["volume"], name="成交量", marker_color=vol_colors,
    ), row=4, col=1)
    if "VOL_MA5" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["VOL_MA5"], name="VOL_MA5",
            line=dict(width=1, color="#ff9800"),
        ), row=4, col=1)

    fig.update_layout(
        height=900,
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(type="category", row=1, col=1)

    return fig


def get_teaching_summary() -> str:
    """返回技术面分析教学知识总结"""
    return """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📖 技术面分析教学要点
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【什么是技术面分析？】
技术面分析是通过研究价格走势、成交量等"市场行为"来预判
未来走势的方法。核心理念：历史会重演，价格反映一切。

【六大核心指标详解】

1️⃣ 均线系统 (MA)
   · MA5/10/20/60 分别代表一周/两周/一月/一季度的平均成本
   · 多头排列(短>中>长): 上升趋势 → 持股
   · 空头排列(短<中<长): 下降趋势 → 观望
   · 金叉(短上穿长): 买入信号
   · 死叉(短下穿长): 卖出信号
   · MA60(60日线): "牛熊分界线"，站上看多，跌破看空

2️⃣ MACD (指数平滑异同移动平均线)
   · DIF = 快速EMA - 慢速EMA (反映短期与长期趋势差异)
   · DEA = DIF的移动平均 (DIF的平滑线)
   · MACD柱 = 2×(DIF-DEA) (红柱看多，绿柱看空)
   · 零轴上方金叉: 强买入信号
   · 零轴下方死叉: 强卖出信号
   · 底背离(股价新低但MACD不新低): 反转买入信号
   · 顶背离(股价新高但MACD不新高): 反转卖出信号

3️⃣ RSI (相对强弱指数)
   · 衡量一段时间内涨跌的相对强度
   · >80 超买 (涨太多了，可能回调)
   · <20 超卖 (跌太多了，可能反弹)
   · 40-60 中性区间
   · 配合趋势使用：上升趋势中RSI可长期在50以上

4️⃣ KDJ (随机指标)
   · 比RSI更灵敏的超短线指标
   · K线、D线、J线三条线
   · J>100: 极度超买，短线见顶概率大
   · J<0: 极度超卖，短线见底概率大
   · K上穿D: 金叉买入；K下穿D: 死叉卖出
   · 注意：KDJ在震荡市中频繁金叉死叉，容易产生假信号

5️⃣ 布林带 (BOLL)
   · 上中下三轨，中轨=20日均线，上下轨=中轨±2倍标准差
   · 股价触上轨: 短期偏强/超买
   · 股价触下轨: 短期偏弱/超卖
   · 带宽收窄(缩口): 变盘信号，即将选择方向
   · 带宽扩大(开口): 趋势确立，顺势操作

6️⃣ 成交量
   · "量为价先"——成交量领先于价格变化
   · 放量上涨: 上涨趋势确认，买方强势
   · 缩量上涨: 上涨乏力，注意回调
   · 放量下跌: 恐慌抛售，可能加速下跌
   · 缩量下跌: 抛压减轻，可能接近底部
   · 地量地价: 极度缩量往往是底部信号

【技术分析使用建议】
· 不要依赖单一指标，多指标共振更可靠
· 趋势指标(MA/MACD)判方向，震荡指标(RSI/KDJ)判买卖点
· 一定要结合基本面和消息面综合判断
· 矿业股受商品价格影响大，技术指标要配合铜/金价格走势看
"""
