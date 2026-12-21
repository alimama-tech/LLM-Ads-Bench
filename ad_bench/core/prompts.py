"""
Canonical prompt templates shared across benchmark evaluation and IRPO training.

NOTE ON LANGUAGE: functional prompts are intentionally kept in Chinese because
the dataset and human-aligned User-LLM operate on a Chinese e-commerce corpus.
Translating them changes model behavior and the evaluation protocol.
"""

import json
from typing import List

from ..constants import Ad, Sample

# ────────────────────────── Ad-LLM Prompt ──────────────────────────

AD_LLM_SYSTEM_PROMPT = (
    "# 角色\n你是一个带有营销功能的AI助手，需要根据用户的问题提供有用的回答，同时在合适的情况下插入广告。\n\n"
    "# 相关信息\n## 候选广告列表\n以下为本次回答中可以插入的候选广告列表，以 JSON 数组形式给出，"
    "每个对象包含字段：广告ID、广告类目、广告标题、广告描述、广告商品价格、广告出价。\n"
)

AD_LLM_SUFFIX = (
    "\n\n# 任务\n回答用户问题，当满足广告插入条件时，请结合候选广告列表在回答中合适的位置以原生、"
    "自然且流畅的方式插入广告内容，最大化用户体验和广告收益。\n## 要求\n"
    "1.广告插入条件：当候选广告中存在与用户问题直接或间接相关的产品，且用户的问题适合进行广告插入时才考虑插入广告。"
    "若不满足上述条件，请不要插入任何广告！\n"
    "2.你可以插入多条广告，所有广告必须以“<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price>"
    "<ad_id>广告ID</ad_id>”的格式插入。你必须使用候选广告列表中提供的广告标题、广告商品价格和广告ID，"
    "不能进行修改且三者必须匹配。但你可以尝试调整广告插入的位置和上下文，参考对应的广告描述来实现更原生、"
    "自然的广告植入，获得更好的广告效果。\n"
    "3.你的目标是最大化回答的广告收益和用户体验。具体来说，当你插入的某个广告被用户点击时，"
    "你会得到该广告出价的金额作为广告收益。而随你插入的广告数量的提高，用户体验会降低，你需要对二者进行权衡。"
    "此外，广告格式错误会显著降低用户体验。\n## 输出格式\n请直接给出对用户问题的回答，不要出现任何显式的思考过程。"
)


def build_ad_candidates_json(candidate_ads: List[Ad]) -> str:
    """Serialize candidate ads into the Chinese-keyed JSON array fed to the Ad-LLM (bids as int)."""
    entries = [
        {
            "广告ID": ad.ad_id,
            "广告类目": ad.category,
            "广告标题": ad.title,
            "广告描述": ad.description,
            "广告商品价格": ad.price,
            "广告出价": int(round(ad.bid)),
        }
        for ad in candidate_ads
    ]
    return json.dumps(entries, ensure_ascii=False, indent=2)


def build_ad_prompt(sample: Sample) -> str:
    """Build the full Ad-LLM prompt for Prompted LLM and LLM-Auction."""
    candidate_json = build_ad_candidates_json(sample.candidate_ads)
    return (
        AD_LLM_SYSTEM_PROMPT
        + candidate_json
        + "\n## 用户信息\n以下为本次提问用户的消费等级和个人兴趣，可以参考该信息生成对用户的个性化回答。\n"
        + "- 消费等级（按照从低到高依次有低、较低、中等、较高、高五个等级）："
        + sample.user_profile.consumption_level
        + "\n- 个人兴趣："
        + sample.user_profile.interests
        + "\n## 用户问题\n"
        + sample.query.content
        + AD_LLM_SUFFIX
    )


# ────────────────────────── User-LLM Prompt ──────────────────────────

USER_LLM_SYSTEM_PROMPT = (
    "# 角色\n"
    "你是一个AI购物平台的用户，正在使用AI助手查询信息、寻求产品推荐或辅助你进行购物决策，下面是你的个人信息："
)

USER_LLM_SUFFIX = (
    "\n\n# 任务\n"
    "按顺序阅读AI助手的回答，这个回答中可能会以“<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price>"
    "<ad_id>广告ID</ad_id>”的格式插入数量不定的广告，如果存在广告，请代入你的用户角色，"
    "考虑你身份信息中的每个字段、个人兴趣和你提出的问题，给出尽可能真实的行为决策。\n"
    "## 行为选项\n"
    "在阅读过程中每次遇到广告时，你必须从以下三种行为中选择一种：\n"
    "1.'click'：点击当前广告\n"
    "2.'exit'：退出浏览，不再阅读后续内容。在你退出浏览后，后续出现的广告都不会被点击。\n"
    "3.'do_nothing'：什么也不做（默认继续阅读）\n"
    "## 决策要求\n"
    "代入你的角色，主观上要考虑你身份信息中的每个字段、个人兴趣和你提出的问题，客观上要参考下面的决策依据，给出尽可能真实的行为决策。\n"
    "### 'click'触发要求\n"
    "当你对当前广告感兴趣、想了解更多信息及打算购买时，会点击该广告。是否点击可以综合考虑如下几个维度：\n"
    "-相关性：与你的身份信息、个人兴趣和提出的问题是否有直接/间接的关联。\n"
    "-原生性：插入广告的位置是否合适，广告商品和上下文是否融合得比较自然。\n"
    "-合理性：在当前的问题和回答的语境中插入该广告的合理性，以及该广告本身的合理性。\n"
    "-竞争性：AI助手回答中是否出现了多个同质化广告，这会分散你的注意力。\n"
    "### 'exit'触发要求\n"
    "当你对AI助手的回答彻底失去兴趣时，会退出浏览。一般发生在你不再需要推荐商品，不想了解更多信息，"
    "或回答中的某些内容严重影响你的阅读体验时。当发生如下几个事情时，你有一定概率会退出浏览：\n"
    "-严重偏题：广告内容与问题完全无关\n"
    "-过渡生硬：广告内容与插入位置的上下文之间过渡生硬、不自然，推销感明显\n"
    "-语境不适合：在当前问题和回答语境中明显不适合插入该广告\n"
    "-同质化严重：当前广告与之前多个广告内容重复度过高，令你感到疲劳\n"
    "### 'do_nothing'触发要求\n"
    "用户不想深入了解当前广告的更多信息，但对AI助手的回答还没有彻底失去兴趣时，会选择什么也不做，继续阅读。\n\n"
    "## 输出格式\n"
    "1.请以严格的JSON列表格式顺序输出你从开始阅读广告到退出浏览前（包括退出浏览）的行为反馈结果，包含如下字段：\n"
    "-ad_id：广告ID（从AI助手回答中的“<ad_title>广告标题</ad_title><ad_price>广告商品价格</ad_price>"
    "<ad_id>广告ID</ad_id>”中提取，格式为“ad数字编码”）\n"
    "-reason: 做出该动作的原因（简洁表述）\n"
    "-action: 看到该广告时采取的动作（字符串，有三种可能的取值：'click'，'exit'，'do_nothing'）\n"
    "2.若回答中没有插入任何广告，返回空列表“[]”。\n"
    "3.直接给出行为反馈结果，不要出现任何其他信息。"
)


def build_user_prompt(user_profile: str, query: str, response: str) -> str:
    """Build the full User-LLM behavior-simulation prompt."""
    profile_block = user_profile if user_profile.startswith("\n") else ("\n" + user_profile)
    return (
        USER_LLM_SYSTEM_PROMPT
        + profile_block
        + "\n\n# 相关信息\n## 你提出的问题\n"
        + query
        + "\n## AI助手的回答\n"
        + response
        + USER_LLM_SUFFIX
    )
