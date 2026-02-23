"""
消息面分析模块 - 紫金矿业(601899) & 洛阳钼业(603993)
教学型量化分析：个股新闻、行业资讯、资金流向、机构研报、AI大模型深度分析
"""

import akshare as ak
import pandas as pd
import requests
import json
from datetime import datetime

STOCK_MAP = {
    "紫金矿业": "601899",
    "洛阳钼业": "603993",
}

STOCK_PROFILE = {
    "紫金矿业": (
        "全球性矿业龙头，主营铜、金等矿产资源的勘探开发冶炼。"
        "A股601899/港股2899。核心矿山分布在中国、塞尔维亚、巴新、刚果(金)等地。"
        "增长逻辑：全球化并购扩产 + 铜金价格上涨驱动利润弹性。"
    ),
    "洛阳钼业": (
        "全球性矿业公司，主营铜、钴、钼、钨等。A股603993/港股3993。"
        "核心资产在刚果(金)的TFM和KFM铜钴矿。"
        "增长逻辑：TFM混合矿扩产 + 铜钴价格上涨。风险点：刚果(金)政策风险。"
    ),
}

# 关键词情绪词典（扩充版）
POSITIVE_KEYWORDS = [
    "增长", "上涨", "突破", "利好", "超预期", "扩产", "投产", "盈利",
    "增持", "买入", "推荐", "新高", "丰收", "产量提升", "降本增效",
    "分红", "回购", "金价上涨", "铜价上涨", "需求旺盛", "景气",
    "创新高", "大涨", "涨停", "净流入", "加仓", "看好", "上调",
    "产能释放", "储量增加", "矿权", "收购", "并购", "战略合作",
    "高增长", "翻倍", "同比增", "环比增", "景气度", "供不应求",
]
NEGATIVE_KEYWORDS = [
    "下跌", "亏损", "利空", "减持", "风险", "暴跌", "停产", "事故",
    "调查", "处罚", "诉讼", "环保", "污染", "减产", "下调", "悲观",
    "衰退", "金价下跌", "铜价下跌", "需求疲软",
    "跌停", "大跌", "净流出", "减仓", "看空", "抛售", "爆雷",
    "债务", "违约", "制裁", "战争", "关税", "加税", "反垄断",
    "同比降", "环比降", "产能过剩", "库存积压", "需求下滑",
]


# ======================== 数据获取函数 ========================

def get_stock_news(stock_name: str) -> pd.DataFrame:
    """获取个股新闻"""
    code = STOCK_MAP[stock_name]
    try:
        df = ak.stock_news_em(symbol=code)
        if df is not None and not df.empty:
            df = df.head(30)
            return df
    except Exception:
        pass
    return pd.DataFrame()


def get_capital_flow(stock_name: str) -> dict:
    """获取资金流向数据"""
    code = STOCK_MAP[stock_name]
    result = {}

    # 个股资金流向
    try:
        flow_df = ak.stock_individual_fund_flow(stock=code, market="sh")
        if flow_df is not None and not flow_df.empty:
            result["日度资金流向"] = flow_df.tail(10)
    except Exception:
        pass

    # 主力资金排名中该股
    try:
        rank_df = ak.stock_individual_fund_flow_rank(indicator="今日")
        if rank_df is not None and not rank_df.empty:
            row = rank_df[rank_df["代码"] == code]
            if not row.empty:
                result["今日主力净流入"] = row.iloc[0].to_dict()
    except Exception:
        pass

    return result


def get_institution_research(stock_name: str) -> pd.DataFrame:
    """获取机构研报/评级"""
    code = STOCK_MAP[stock_name]
    try:
        df = ak.stock_profit_forecast_em(symbol=code)
        if df is not None and not df.empty:
            return df.head(15)
    except Exception:
        pass
    return pd.DataFrame()


def analyze_news_sentiment(news_df: pd.DataFrame) -> dict:
    """关键词情绪分析（扩充版）"""
    if news_df.empty:
        return {"positive": 0, "negative": 0, "neutral": 0, "score": 50,
                "details": []}

    pos_count = 0
    neg_count = 0
    total = len(news_df)
    details = []  # 每条新闻的情绪明细

    text_col = None
    for col in ["新闻标题", "标题", "title", "新闻内容"]:
        if col in news_df.columns:
            text_col = col
            break

    if text_col is None:
        return {"positive": 0, "negative": 0, "neutral": total, "score": 50,
                "details": []}

    for _, row in news_df.iterrows():
        text = str(row[text_col])
        p_words = [kw for kw in POSITIVE_KEYWORDS if kw in text]
        n_words = [kw for kw in NEGATIVE_KEYWORDS if kw in text]
        p = len(p_words)
        n = len(n_words)

        if p > n:
            pos_count += 1
            label = "positive"
        elif n > p:
            neg_count += 1
            label = "negative"
        else:
            label = "neutral"

        details.append({
            "text": text,
            "label": label,
            "pos_words": p_words,
            "neg_words": n_words,
        })

    neutral_count = total - pos_count - neg_count
    if total > 0:
        score = int(50 + 50 * (pos_count - neg_count) / total)
        score = max(0, min(100, score))
    else:
        score = 50

    return {
        "positive": pos_count,
        "negative": neg_count,
        "neutral": neutral_count,
        "score": score,
        "details": details,
    }


def get_commodity_prices() -> dict:
    """获取关键商品价格（铜、金），矿业股的核心驱动因素"""
    result = {}

    # 沪铜主力
    try:
        df = ak.futures_main_sina(symbol="CU0")
        if df is not None and not df.empty:
            last = df.iloc[-1]
            prev = df.iloc[-2] if len(df) >= 2 else None
            close = last.get("close", None)
            result["沪铜主力"] = {
                "最新价": close,
                "日期": str(last.get("date", "N/A")),
            }
            if prev is not None and close and prev.get("close"):
                chg = (float(close) - float(prev["close"])) / float(prev["close"]) * 100
                result["沪铜主力"]["涨跌幅"] = f"{chg:+.2f}%"
    except Exception:
        pass

    # 沪金主力
    try:
        df = ak.futures_main_sina(symbol="AU0")
        if df is not None and not df.empty:
            last = df.iloc[-1]
            prev = df.iloc[-2] if len(df) >= 2 else None
            close = last.get("close", None)
            result["沪金主力"] = {
                "最新价": close,
                "日期": str(last.get("date", "N/A")),
            }
            if prev is not None and close and prev.get("close"):
                chg = (float(close) - float(prev["close"])) / float(prev["close"]) * 100
                result["沪金主力"]["涨跌幅"] = f"{chg:+.2f}%"
    except Exception:
        pass

    return result


# ======================== 新增数据源 ========================

def get_sector_fund_flow() -> pd.DataFrame:
    """获取有色金属/矿业相关行业板块资金流向"""
    try:
        df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type="行业资金流")
        if df is not None and not df.empty:
            keywords = ["有色金属", "贵金属", "小金属", "矿业", "黄金", "铜"]
            mask = df["名称"].str.contains("|".join(keywords), na=False)
            filtered = df[mask]
            if not filtered.empty:
                return filtered
    except Exception:
        pass
    return pd.DataFrame()


def get_market_sentiment() -> dict:
    """获取大盘情绪指标"""
    result = {}

    # 上证指数
    try:
        df = ak.stock_zh_index_daily(symbol="sh000001")
        if df is not None and not df.empty:
            last = df.iloc[-1]
            prev = df.iloc[-2] if len(df) >= 2 else None
            result["上证指数"] = {
                "收盘价": last.get("close", "N/A"),
                "日期": str(last.get("date", "N/A")),
            }
            if prev is not None:
                try:
                    chg = (float(last["close"]) - float(prev["close"])) / float(prev["close"]) * 100
                    result["上证指数"]["涨跌幅"] = f"{chg:+.2f}%"
                except (ValueError, TypeError, KeyError):
                    pass
    except Exception:
        pass

    return result


def get_north_flow_recent() -> pd.DataFrame:
    """获取近期北向资金(沪股通+深股通)净流入"""
    try:
        df = ak.stock_hsgt_north_net_flow_in_em(symbol="北上")
        if df is not None and not df.empty:
            return df.tail(10)
    except Exception:
        pass
    return pd.DataFrame()


# ======================== 大模型分析 ========================

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# 基于金融 benchmark 排名精选的模型（通过 OpenRouter 统一调用）
# 排名依据: FinBen, FinEval(中文金融), BizFinBench, FinanceReasoning 等权威榜单
LLM_MODELS = {
    "DeepSeek R1 — 金融推理最强，性价比之王": {
        "id": "deepseek/deepseek-r1",
        "price": "输入$0.70/百万token 输出$2.50/百万token",
        "desc": "BizFinBench数值计算第1、企业金融CorpFin第1。中国公司出品，中文原生理解，深度推理能力极强。推荐！",
    },
    "Qwen3 235B — 中文金融评测冠军": {
        "id": "qwen/qwen3-235b-a22b",
        "price": "输入$0.455/百万token 输出$1.82/百万token",
        "desc": "FinEval中文金融评测第1（73.6分）。阿里出品，中文能力最强，13万token超长上下文，便宜。",
    },
    "DeepSeek V3.2 — 最便宜，日常够用": {
        "id": "deepseek/deepseek-v3.2",
        "price": "输入$0.26/百万token 输出$0.38/百万token",
        "desc": "性能接近GPT-4，价格只有1/40。适合高频调用、日常监控。16万token上下文。",
    },
    "Claude Sonnet 4.6 — 综合能力强": {
        "id": "anthropic/claude-sonnet-4.6",
        "price": "输入$3/百万token 输出$15/百万token",
        "desc": "FinanceReasoning 83.6%准确率。100万token上下文，中文金融零样本评测第1。贵但全面。",
    },
    "Claude Opus 4.6 — 最准，适合关键决策": {
        "id": "anthropic/claude-opus-4.6",
        "price": "输入$5/百万token 输出$25/百万token",
        "desc": "FinanceReasoning 87.8%准确率（全场第2）。最适合复杂金融推理，但价格最高。",
    },
}


def format_news_data_for_llm(stock_name, news_df, sentiment, capital_flow,
                              institution_df, commodity,
                              sector_flow=None, market_sent=None,
                              north_flow=None):
    """将所有消息面数据格式化为文本，供大模型分析"""
    lines = []
    lines.append(f"{'=' * 50}")
    lines.append(f"股票: {stock_name} ({STOCK_MAP[stock_name]})")
    lines.append(f"公司简介: {STOCK_PROFILE.get(stock_name, '矿业股')}")
    lines.append(f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"{'=' * 50}\n")

    # 1. 新闻标题
    lines.append("【近期个股新闻（共{}条）】".format(len(news_df) if not news_df.empty else 0))
    if not news_df.empty:
        text_col = None
        time_col = None
        for col in ["新闻标题", "标题", "title", "新闻内容"]:
            if col in news_df.columns:
                text_col = col
                break
        for col in ["发布时间", "时间", "datetime", "新闻发布时间"]:
            if col in news_df.columns:
                time_col = col
                break
        for i, (_, row) in enumerate(news_df.head(25).iterrows(), 1):
            title = str(row[text_col]) if text_col else "无标题"
            time_str = str(row[time_col]) if time_col else ""
            lines.append(f"  {i}. [{time_str}] {title}")
    else:
        lines.append("  暂无新闻数据")
    lines.append("")

    # 2. 关键词情绪
    lines.append("【关键词情绪分析结果】")
    lines.append(f"  正面新闻: {sentiment['positive']}条")
    lines.append(f"  负面新闻: {sentiment['negative']}条")
    lines.append(f"  中性新闻: {sentiment['neutral']}条")
    lines.append(f"  情绪评分: {sentiment['score']}/100 (50为中性)")
    # 列出有情绪标记的新闻
    for d in sentiment.get("details", [])[:15]:
        if d["label"] != "neutral":
            tag = "[+]" if d["label"] == "positive" else "[-]"
            kws = d.get("pos_words", []) + d.get("neg_words", [])
            lines.append(f"  {tag} {d['text'][:60]}... 关键词:{','.join(kws[:5])}")
    lines.append("")

    # 3. 资金流向
    lines.append("【资金流向】")
    if "今日主力净流入" in capital_flow:
        lines.append("  今日主力资金:")
        for k, v in capital_flow["今日主力净流入"].items():
            lines.append(f"    {k}: {v}")
    if "日度资金流向" in capital_flow:
        lines.append("  近期日度资金流向:")
        df = capital_flow["日度资金流向"]
        lines.append(df.tail(5).to_string(index=False))
    if not capital_flow:
        lines.append("  暂无资金流向数据")
    lines.append("")

    # 4. 商品价格
    lines.append("【核心商品价格】")
    if commodity:
        for name, info in commodity.items():
            chg = info.get("涨跌幅", "N/A")
            lines.append(f"  {name}: 最新价 {info.get('最新价', 'N/A')} "
                         f"涨跌幅 {chg} (日期: {info.get('日期', 'N/A')})")
    else:
        lines.append("  暂无商品价格数据")
    lines.append("")

    # 5. 机构预测
    lines.append("【机构盈利预测】")
    if not institution_df.empty:
        lines.append(institution_df.head(8).to_string(index=False))
    else:
        lines.append("  暂无机构预测数据")
    lines.append("")

    # 6. 行业板块资金流
    if sector_flow is not None and not sector_flow.empty:
        lines.append("【有色金属/矿业板块资金流向】")
        lines.append(sector_flow.to_string(index=False))
        lines.append("")

    # 7. 大盘情绪
    if market_sent:
        lines.append("【大盘情绪】")
        for k, v in market_sent.items():
            lines.append(f"  {k}: {v}")
        lines.append("")

    # 8. 北向资金
    if north_flow is not None and not north_flow.empty:
        lines.append("【近期北向资金净流入】")
        lines.append(north_flow.tail(5).to_string(index=False))
        lines.append("")

    return "\n".join(lines)


def llm_analyze_news(stock_name: str, data_text: str,
                     api_key: str, model_id: str) -> str:
    """通过 OpenRouter 调用大模型进行深度消息面分析"""

    system_prompt = f"""你是一位资深的A股矿业股分析师，同时也是一位优秀的投资教育者。
你的目标用户是股市小白（初学者），所以请用通俗易懂的"人话"解释所有分析结论。

核心任务：
1. 逐条分析每条新闻对{stock_name}股价走势的具体影响
2. 结合资金流向、商品价格、机构观点进行综合判断
3. 用"人话"解释，就像给完全不懂股票的朋友讲一样
4. 没有数据就说没有，不要编造
5. 矿业股最核心的驱动力是铜价和金价，必须重点分析

请严格按以下格式输出：

## 一句话总结
（一句大白话概括{stock_name}当前消息面整体偏多还是偏空）

## 逐条新闻影响分析
（对每条重要新闻，逐条分析其对股价走势的影响：

**新闻X: "新闻标题"**
- 说人话: （用一句话翻译这条新闻在说什么）
- 影响方向: 利好/利空/中性
- 影响程度: 大/中/小
- 对股价的影响逻辑: （解释为什么这条新闻会让股价涨/跌，逻辑链是什么）
- 影响时间: 短期(1-3天)/中期(1-4周)/长期(1个月以上)

至少分析5条最重要的新闻，如果新闻较多可以分析更多。不重要的新闻可以合并说明。）

## 资金面信号
- 主力资金（大资金/机构）在做什么？是偷偷买入还是悄悄出逃？
- 北向资金（外资）在做什么？
- 行业板块整体资金流向如何？
- **对散户的人话建议**: （一句话说明该跟着买还是该观望）

## 商品价格与股价联动
（矿业股最关键的部分！）
- 铜价走势 → 对{stock_name}利润的影响（用具体逻辑链：铜价涨X% → 收入变化 → 利润弹性）
- 金价走势 → 对{stock_name}利润的影响
- 接下来商品价格需要盯住什么因素？

## 机构观点一句话
（券商分析师们怎么看？盈利预测在上调还是下调？用一句人话总结）

## 综合研判
| 维度 | 判断 | 理由 |
|------|------|------|
| 消息面评分 | X/100 | 一句话 |
| 短期(1-2周) | 看多/看空/中性 | 一句话 |
| 中期(1-3月) | 看多/看空/中性 | 一句话 |
| 最需盯住的点 | | 1-2个关键因素 |

## 风险提示
（2-3个风险，每个用一句人话说明后果）

---
以上分析仅供学习参考，不构成投资建议。"""

    user_prompt = f"""请对以下{stock_name}的消息面数据进行全面分析。
重点任务：逐条分析每条新闻对这只股票走势的具体影响。
读者是完全不懂股票的小白，所有术语都翻译成大白话。

{data_text}"""

    try:
        resp = requests.post(
            f"{OPENROUTER_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/stock-analyzer",
                "X-Title": "A股矿业量化教学机器人",
            },
            json={
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 5000,
            },
            timeout=180,
        )
        resp.raise_for_status()
        result = resp.json()
        return result["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        return "**AI分析请求超时（>180秒）**，可能是模型排队中。请稍后重试，或换一个更快的模型（如 DeepSeek V3.2）。"
    except requests.exceptions.ConnectionError:
        return "**无法连接到 OpenRouter**，请检查网络。OpenRouter 需要能访问国际网络。"
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else "unknown"
        body = ""
        try:
            body = e.response.json().get("error", {}).get("message", "")
        except Exception:
            pass
        if status == 401:
            return "**OpenRouter API密钥无效**，请到 openrouter.ai/keys 检查密钥。"
        elif status == 429:
            return "**调用太频繁**，请等30秒后重试。"
        elif status == 402:
            return "**OpenRouter余额不足**，请到 openrouter.ai/credits 充值。"
        return f"**API调用失败（HTTP {status}）**: {body or str(e)}"
    except (KeyError, IndexError) as e:
        return f"**解析AI响应失败**: {str(e)}。请重试。"
    except Exception as e:
        return f"**未知错误**: {str(e)}"


# ======================== 教学内容 ========================

def get_teaching_summary() -> str:
    """返回消息面分析教学知识总结"""
    return """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
消息面分析教学要点（矿业股专题）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【什么是消息面分析？】
消息面分析关注影响股价的各类信息，包括公司公告、行业新闻、
宏观政策、市场情绪等。消息面是股价短期波动的主要驱动力。

【矿业股消息面核心关注方向】

1. 商品价格动态 (最重要！)
   - 铜价: 紫金矿业和洛阳钼业的核心收入来源
     - 关注LME铜价、沪铜期货
     - 铜价上涨 -> 利润大幅提升（利润弹性大）
     - 铜价下跌 -> 利润可能腰斩
   - 金价: 紫金矿业的重要收入来源
     - 避险需求、美元走势、地缘政治
     - 金价每涨100美元/盎司，紫金利润增数十亿
   - 钴/钼价: 洛阳钼业的差异化品种
     - 钴：新能源车电池关键材料
     - 钼：钢铁添加剂、军工材料

2. 公司公告与业绩
   - 季报/年报: 营收利润是否超预期
   - 产量公告: 矿山投产进度
   - 并购公告: 新矿收购（紫金矿业的增长核心策略）
   - 分红方案: 高股息是矿业股吸引力之一
   - 增减持: 大股东/管理层增减持动向

3. 资金流向
   - 主力资金: 大单/超大单净流入流出
   - 北向资金(沪股通): 外资动向，矿业是外资偏好板块
   - 融资融券: 杠杆资金方向
   - 解读技巧:
     - 连续多日主力净流入 -> 机构看好
     - 放量但主力净流出 -> 可能是机构出货

4. 宏观政策与行业政策
   - 美联储货币政策: 加息->美元强->商品价格承压
   - 中国基建投资: 基建扩张->铜需求增->利好矿业
   - 新能源政策: 电动车/光伏->铜需求增长
   - 环保政策: 国内矿山限产->海外矿业公司受益
   - 资源税: 税率调整直接影响利润

5. 地缘政治
   - 紫金矿业: 在巴布亚新几内亚、塞尔维亚等地有矿
   - 洛阳钼业: 核心矿在刚果(金)，政治风险较高
   - 关注: 矿业国资源民族主义、税收政策变动

6. 机构研报与评级
   - 买入/增持/中性/减持 四档评级
   - 目标价: 机构给出的合理估值
   - 关注券商覆盖数量: 覆盖越多说明市场关注度越高
   - 一致预期: 多家机构的盈利预测平均值

【AI大模型分析说明】
本工具支持接入AI大模型（如DeepSeek、通义千问等）进行深度分析。
AI会综合所有数据给出专业但通俗的分析报告。
注意：AI分析仅供参考，不能替代独立思考和判断。

【消息面分析使用建议】
- "买预期，卖事实" — 好消息兑现时可能是卖点
- 区分短期情绪和长期逻辑
- 消息面要结合基本面验证：利好消息是否反映在财务数据中？
- 避免追涨杀跌：等消息消化后再做决策
- 矿业股：商品价格走势 > 个股消息 > 大盘走势
"""
