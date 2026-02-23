"""
基本面分析模块 - 紫金矿业(601899) & 洛阳钼业(603993)
教学型量化分析：PE/PB/PS、ROE/ROA、营收利润增长、负债率、现金流
"""

import akshare as ak
import pandas as pd
import numpy as np

# 股票代码映射
STOCK_MAP = {
    "紫金矿业": "601899",
    "洛阳钼业": "603993",
}


def get_financial_data(stock_name: str) -> dict:
    """获取个股基本面财务数据"""
    code = STOCK_MAP[stock_name]
    result = {}

    # ---------- 1. 实时行情中的估值指标 ----------
    try:
        spot_df = ak.stock_zh_a_spot_em()
        row = spot_df[spot_df["代码"] == code]
        if not row.empty:
            row = row.iloc[0]
            result["当前价格"] = _safe_float(row.get("最新价"))
            result["市盈率(动)"] = _safe_float(row.get("市盈率-动态"))
            result["市净率"] = _safe_float(row.get("市净率"))
            result["总市值(亿)"] = round(_safe_float(row.get("总市值", 0)) / 1e8, 2)
            result["流通市值(亿)"] = round(_safe_float(row.get("流通市值", 0)) / 1e8, 2)
            result["60日涨跌幅"] = _safe_float(row.get("60日涨跌幅"))
            result["年初至今涨跌幅"] = _safe_float(row.get("年初至今涨跌幅"))
    except Exception as e:
        result["估值数据获取错误"] = str(e)

    # ---------- 2. 主要财务指标（最近几个报告期） ----------
    try:
        fin_df = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
        if fin_df is not None and not fin_df.empty:
            result["财务摘要"] = fin_df.head(6)
    except Exception:
        pass

    # ---------- 3. 利润表核心数据 ----------
    try:
        profit_df = ak.stock_profit_sheet_by_report_em(symbol=code)
        if profit_df is not None and not profit_df.empty:
            cols_keep = []
            for c in ["REPORT_DATE_NAME", "OPERATE_INCOME", "OPERATE_PROFIT",
                       "TOTAL_PROFIT", "NETPROFIT", "PARENT_NETPROFIT"]:
                if c in profit_df.columns:
                    cols_keep.append(c)
            if cols_keep:
                result["利润表"] = profit_df[cols_keep].head(8)
    except Exception:
        pass

    # ---------- 4. 资产负债表核心数据 ----------
    try:
        balance_df = ak.stock_balance_sheet_by_report_em(symbol=code)
        if balance_df is not None and not balance_df.empty:
            cols_keep = []
            for c in ["REPORT_DATE_NAME", "TOTAL_ASSETS", "TOTAL_LIABILITIES",
                       "TOTAL_EQUITY", "ACCOUNTS_RECE", "INVENTORY"]:
                if c in balance_df.columns:
                    cols_keep.append(c)
            if cols_keep:
                result["资产负债表"] = balance_df[cols_keep].head(8)
    except Exception:
        pass

    # ---------- 5. 现金流量表 ----------
    try:
        cash_df = ak.stock_cash_flow_sheet_by_report_em(symbol=code)
        if cash_df is not None and not cash_df.empty:
            cols_keep = []
            for c in ["REPORT_DATE_NAME", "NETCASH_OPERATE", "NETCASH_INVEST",
                       "NETCASH_FINANCE", "CCE_ADD"]:
                if c in cash_df.columns:
                    cols_keep.append(c)
            if cols_keep:
                result["现金流量表"] = cash_df[cols_keep].head(8)
    except Exception:
        pass

    return result


def compute_fundamental_scores(data: dict) -> list:
    """
    根据基本面数据计算评分与教学解读。
    返回 [(指标名, 值, 评分0-100, 教学解读), ...]
    """
    scores = []

    # --- PE ---
    pe = data.get("市盈率(动)")
    if pe is not None:
        if pe < 0:
            s, comment = 10, "市盈率为负表示公司当前亏损，基本面承压。"
        elif pe < 10:
            s, comment = 90, "PE<10 属于低估值区间，矿业股在行业景气周期中常见此值，值得关注。"
        elif pe < 20:
            s, comment = 75, "PE 10-20 处于合理区间，需结合行业周期判断是否有上升空间。"
        elif pe < 40:
            s, comment = 50, "PE 20-40 偏高，可能市场对未来盈利增长有较高预期，也可能阶段性高估。"
        else:
            s, comment = 25, "PE>40 估值偏高，需警惕估值回调风险。"
        scores.append(("市盈率(动态PE)", pe, s, comment))

    # --- PB ---
    pb = data.get("市净率")
    if pb is not None:
        if pb < 1:
            s, comment = 85, "PB<1 意味着股价低于每股净资产，可能被低估（也可能反映资产质量隐忧）。"
        elif pb < 2:
            s, comment = 75, "PB 1-2 属于矿业股合理区间，资源型企业净资产通常较厚。"
        elif pb < 4:
            s, comment = 55, "PB 2-4 估值中等偏高，需要较好的ROE来支撑。"
        else:
            s, comment = 30, "PB>4 对矿业股而言偏高，注意是否有资产重估或泡沫风险。"
        scores.append(("市净率(PB)", pb, s, comment))

    # --- 总市值 ---
    mcap = data.get("总市值(亿)")
    if mcap is not None:
        if mcap > 2000:
            label = "超大盘股，流动性好，机构持仓多，波动相对较小。"
        elif mcap > 500:
            label = "大盘股，市场关注度高。"
        else:
            label = "中盘股，弹性较大。"
        scores.append(("总市值(亿)", mcap, None, label))

    return scores


def get_teaching_summary() -> str:
    """返回基本面分析教学知识总结"""
    return """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📖 基本面分析教学要点（矿业股专题）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【什么是基本面分析？】
基本面分析是通过研究公司的财务数据、行业地位、管理层质量等
"内在价值"因素来判断股票是否值得投资的方法。

【矿业股核心关注指标】

1️⃣ 市盈率 (PE = 股价 / 每股收益)
   · 衡量"花多少钱买1块钱利润"
   · 矿业股PE波动大：商品价格高时利润暴涨→PE低；价格低时利润缩→PE高
   · 陷阱：矿业股PE最低时往往是周期顶部！（利润最高点）
   · 建议：结合铜/金/钼价格周期来判断

2️⃣ 市净率 (PB = 股价 / 每股净资产)
   · 矿业公司拥有大量矿产资源，净资产中包含矿权价值
   · PB<1 可能意味着"打折买矿"，但要注意资产减值风险
   · 紫金矿业：全球化布局，矿权价值可能被低估
   · 洛阳钼业：刚果(金)铜钴矿贡献主要资产

3️⃣ ROE (净利润 / 股东权益)
   · 衡量"股东的钱赚了多少回报"
   · ROE>15% 优秀，>20% 卓越
   · 持续高ROE的矿业公司说明管理效率高、矿山品位好

4️⃣ 营收与利润增长率
   · 矿业公司收入 = 产量 × 商品价格
   · 关注：产量是否在增长（新矿投产）、成本是否可控
   · 紫金矿业：近年通过并购扩产实现快速增长
   · 洛阳钼业：TFM铜钴矿扩产是增长核心

5️⃣ 负债率 (总负债 / 总资产)
   · 矿业是资本密集型行业，适度负债正常（40-60%）
   · >70% 需警惕，尤其在商品价格下行周期
   · 关注：有息负债率（剔除经营性负债）

6️⃣ 经营现金流
   · "真金白银"比利润更重要
   · 经营现金流 > 净利润 = 利润质量好
   · 经营现金流持续为正 = 公司有"造血"能力
   · 矿业公司折旧摊销大，现金流通常好于利润

【紫金矿业 vs 洛阳钼业 对比要点】
┌──────────┬──────────────────┬──────────────────┐
│          │    紫金矿业       │    洛阳钼业       │
├──────────┼──────────────────┼──────────────────┤
│ 核心矿种 │ 铜、金            │ 铜、钴、钼        │
│ 全球化   │ 全球多点布局       │ 集中刚果(金)      │
│ 增长逻辑 │ 并购+内生增长      │ TFM扩产驱动       │
│ 风险点   │ 地缘政治风险       │ 刚果(金)政策风险   │
└──────────┴──────────────────┴──────────────────┘
"""


def _safe_float(val) -> float | None:
    """安全转换为浮点数"""
    if val is None or val == "" or val == "--":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
