# -*- coding: utf-8 -*-
"""
标准化只读 Agent 工具注册表（Pydantic v2 强校验 + OpenAI / MCP JSON Schema 导出）
工具清单：
  1. query_port_kg           港口知识图谱多跳查询
  2. search_maritime_news    航运新闻检索（支持 BM25 / 混合 / 日期过滤，遵守登录鉴权门禁）
  3. search_maritime_facts   权威海事百科检索
  4. get_port_weather        主要港口实时气象与风力查询（Open-Meteo 免密钥只读 API）
  5. get_freight_index_brief SCFI / CCFI / BDI 运价指数资讯与定义速览（支持可选外部 API 扩展）
"""

import os
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type

import requests
from pydantic import BaseModel, Field, ValidationError

from app01.services.hybrid_retriever import rerank_candidates, rrf_fuse
from app01.services.news_store import get_news_store
from app01.services.port_kg import get_port_kg

# 全球主要集装箱/枢纽港口经纬度（供实时气象工具使用）
PORT_COORDS: Dict[str, Tuple[str, float, float]] = {
    "上海": ("上海港", 31.2304, 121.4737),
    "宁波": ("宁波舟山港", 29.8683, 121.5440),
    "舟山": ("宁波舟山港", 29.9855, 122.2072),
    "深圳": ("深圳港", 22.5431, 114.0579),
    "盐田": ("深圳盐田港", 22.5792, 114.2586),
    "广州": ("广州港", 23.0956, 113.4570),
    "南沙": ("广州南沙港", 22.7485, 113.6612),
    "青岛": ("青岛港", 36.0671, 120.3826),
    "天津": ("天津港", 39.0042, 117.7024),
    "大连": ("大连港", 38.9140, 121.6147),
    "厦门": ("厦门港", 24.4798, 118.0894),
    "香港": ("香港港", 22.3193, 114.1694),
    "高雄": ("高雄港", 22.6273, 120.3014),
    "新加坡": ("新加坡港", 1.2644, 103.8220),
    "巴生": ("巴生港", 3.0000, 101.4000),
    "鹿特丹": ("鹿特丹港", 51.9244, 4.4777),
    "汉堡": ("汉堡港", 53.5413, 9.9841),
    "安特卫普": ("安特卫普港", 51.2602, 4.4028),
    "费利克斯托": ("费利克斯托港", 51.9539, 1.3358),
    "洛杉矶": ("洛杉矶港", 33.7361, -118.2923),
    "长滩": ("长滩港", 33.7542, -118.2165),
    "纽约": ("纽约新泽西港", 40.6697, -74.0414),
    "萨凡纳": ("萨凡纳港", 32.0809, -81.0912),
    "釜山": ("釜山港", 35.1028, 129.0403),
    "东京": ("东京港", 35.6162, 139.7764),
    "横滨": ("横滨港", 35.4437, 139.6380),
    "神户": ("神户港", 34.6901, 135.1955),
    "迪拜": ("迪拜杰贝阿里港", 24.9857, 55.0273),
    "杰贝阿里": ("迪拜杰贝阿里港", 24.9857, 55.0273),
    "苏伊士": ("苏伊士运河", 29.9668, 32.5498),
    "巴拿马": ("巴拿马运河", 9.0800, -79.6800),
    "马尼拉": ("马尼拉港", 14.5995, 120.9842),
    "雅加达": ("雅加达丹戎不碌港", -6.1045, 106.8806),
    "悉尼": ("悉尼港", -33.8688, 151.2093),
    "墨尔本": ("墨尔本港", -37.8350, 144.9189),
}

_WMO_WEATHER_MAP: Dict[int, str] = {
    0: "晴朗",
    1: "大部晴朗",
    2: "多云",
    3: "阴天",
    45: "有雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "中毛毛雨",
    55: "浓毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    95: "雷暴",
    96: "雷暴伴小冰雹",
    99: "雷暴伴强冰雹",
}


def _wind_kmh_to_beaufort(wind_kmh: float) -> Tuple[int, str]:
    ms = wind_kmh / 3.6
    thresholds = [
        (0.3, 0, "无风"),
        (1.6, 1, "软风"),
        (3.4, 2, "轻风"),
        (5.5, 3, "微风"),
        (8.0, 4, "和风"),
        (10.8, 5, "清风"),
        (13.9, 6, "强风"),
        (17.2, 7, "疾风"),
        (20.8, 8, "大风"),
        (24.5, 9, "烈风"),
        (28.5, 10, "狂风"),
        (32.7, 11, "暴风"),
    ]
    for limit, lvl, label in thresholds:
        if ms < limit:
            return lvl, label
    return 12, "飓风"


def resolve_port_coord(text: str) -> Optional[Tuple[str, float, float]]:
    if not text:
        return None
    for key, val in PORT_COORDS.items():
        if key in text:
            return val
    return None


class PortKGArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=120, description="港口、城市、国家或航线查询文本")


class NewsSearchArgs(BaseModel):
    query: str = Field("", max_length=120, description="检索关键词或自然语言问题")
    start_date: str = Field("", max_length=10, description="起始日期 yyyy/mm/dd（可选）")
    end_date: str = Field("", max_length=10, description="结束日期 yyyy/mm/dd（可选）")
    mode: Literal["bm25", "hybrid", "date"] = Field("bm25", description="检索模式")
    top_k: int = Field(5, ge=1, le=10, description="返回最大证据条数")


class FactSearchArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=120, description="海事百科概念或术语查询")
    top_k: int = Field(3, ge=1, le=5, description="返回最大词条切片数")


class PortWeatherArgs(BaseModel):
    port_or_city: str = Field(..., min_length=1, max_length=60, description="港口或所在城市名，例如 上海港 / 新加坡 / 鹿特丹")


class FreightIndexArgs(BaseModel):
    index_name: Literal["SCFI", "CCFI", "BDI", "ALL"] = Field("ALL", description="运价指数代码")
    top_k: int = Field(4, ge=1, le=8, description="返回最新相关新闻或百科条数")


def _tool_query_port_kg(args: PortKGArgs, allow_external_api: bool) -> Dict[str, Any]:
    kg = get_port_kg()
    res = kg.query(args.query)
    return {"graph": res, "hit": bool(res.get("hit")), "triple_count": len(res.get("triples", []))}


def _tool_search_maritime_news(args: NewsSearchArgs, allow_external_api: bool) -> Dict[str, Any]:
    store = get_news_store()
    eff_mode = args.mode
    if eff_mode == "hybrid" and not allow_external_api:
        eff_mode = "bm25"

    if eff_mode == "date" or (args.start_date and not args.query.strip()):
        listed = store.list_news(
            keyword="",
            mode="date",
            start_date=args.start_date,
            end_date=args.end_date,
            page=1,
            page_size=args.top_k,
        )
        items = [
            {
                "chunk_id": f"{it['id']}_0",
                "article_id": it["id"],
                "doc_type": "news",
                "title": it["title"],
                "date": it["date"],
                "url": it.get("url", ""),
                "text": it.get("summary", ""),
                "score": 1.0,
                "bm25_score": None,
                "vector_score": None,
                "rrf_score": None,
                "rerank_score": None,
                "channels": ["date_filter"],
            }
            for it in listed.get("items", [])
        ]
        return {"items": items, "mode_used": "date", "vec_status": "skipped_date_mode", "rerank_mode": "disabled"}

    bm25_hits, _ = store.search_bm25(args.query, top_k=20)
    vec_hits: List[Dict[str, Any]] = []
    vec_status = "disabled"
    if eff_mode == "hybrid" and allow_external_api:
        vec_hits, _, vec_status = store.search_vector(args.query, top_k=20)

    # 仅保留新闻切片，并可选按日期范围过滤
    def _in_range(it: Dict[str, Any]) -> bool:
        if it.get("doc_type") == "maritime_fact":
            return False
        d = (it.get("date") or "").replace("-", "/")
        if args.start_date and d and d < args.start_date.replace("-", "/"):
            return False
        if args.end_date and d and d > args.end_date.replace("-", "/"):
            return False
        return True

    bm25_news = [h for h in bm25_hits if _in_range(h)]
    vec_news = [h for h in vec_hits if _in_range(h)]
    fused = rrf_fuse(bm25_news, vec_news, k=60, max_chunks_per_article=2, top_n=12)

    rerank_mode = "disabled"
    if allow_external_api and fused:
        final_items, rerank_mode, _ = rerank_candidates(args.query, fused, top_k=args.top_k)
    else:
        final_items = fused[: args.top_k]

    return {"items": final_items, "mode_used": eff_mode, "vec_status": vec_status, "rerank_mode": rerank_mode}


def _tool_search_maritime_facts(args: FactSearchArgs, allow_external_api: bool) -> Dict[str, Any]:
    store = get_news_store()
    bm25_hits, _ = store.search_bm25(args.query, top_k=20)
    fact_hits = [h for h in bm25_hits if h.get("doc_type") == "maritime_fact"]
    vec_hits: List[Dict[str, Any]] = []
    if allow_external_api:
        raw_vec, _, _ = store.search_vector(args.query, top_k=20, doc_type_filter="maritime_fact")
        vec_hits = [h for h in raw_vec if h.get("doc_type") == "maritime_fact"]
    fused = rrf_fuse(fact_hits, vec_hits, k=60, max_chunks_per_article=2, top_n=args.top_k)
    return {"items": fused[: args.top_k], "count": len(fused[: args.top_k])}


def _tool_get_port_weather(args: PortWeatherArgs, allow_external_api: bool) -> Dict[str, Any]:
    if os.getenv("ENABLE_REALTIME_WEATHER_TOOL", "true").strip().lower() not in ("1", "true", "yes"):
        return {"available": False, "reason": "realtime_weather_disabled"}

    resolved = resolve_port_coord(args.port_or_city)
    if not resolved:
        return {"available": False, "reason": f"未收录港口“{args.port_or_city}”坐标"}

    port_label, lat, lon = resolved
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,wind_gusts_10m,weather_code",
                "timezone": "auto",
            },
            timeout=5,
        )
        resp.raise_for_status()
        cur = (resp.json() or {}).get("current") or {}
        temp_c = cur.get("temperature_2m")
        wind_kmh = float(cur.get("wind_speed_10m") or 0.0)
        gust_kmh = float(cur.get("wind_gusts_10m") or 0.0)
        wcode = int(cur.get("weather_code") if cur.get("weather_code") is not None else -1)
        obs_time = cur.get("time", "")
        b_lvl, b_label = _wind_kmh_to_beaufort(wind_kmh)
        w_text = _WMO_WEATHER_MAP.get(wcode, f"天气代码 {wcode}")
        summary = (
            f"{port_label}当前实况（{obs_time}，Open-Meteo 实时海事参考）：天气{w_text}，"
            f"气温 {temp_c}°C，持续风速 {wind_kmh:.1f} km/h（约 {b_lvl} 级{b_label}），"
            f"阵风 {gust_kmh:.1f} km/h。"
        )
        return {
            "available": True,
            "source_id": "实时气象",
            "source_type": "realtime_weather",
            "port": port_label,
            "latitude": lat,
            "longitude": lon,
            "temperature_c": temp_c,
            "wind_speed_kmh": wind_kmh,
            "wind_gusts_kmh": gust_kmh,
            "beaufort_level": b_lvl,
            "weather_text": w_text,
            "observed_at": obs_time,
            "summary_text": summary,
            "url": f"https://open-meteo.com/en/docs#latitude={lat}&longitude={lon}",
        }
    except Exception as exc:
        return {"available": False, "reason": f"实时气象接口暂不可用: {exc.__class__.__name__}"}


def _tool_get_freight_index_brief(args: FreightIndexArgs, allow_external_api: bool) -> Dict[str, Any]:
    store = get_news_store()
    query_terms = {
        "SCFI": "SCFI 上海出口集装箱运价指数 运价",
        "CCFI": "CCFI 中国出口集装箱运价指数 运价",
        "BDI": "BDI 波罗的海干散货指数 运价",
        "ALL": "SCFI CCFI BDI 运价指数 集装箱运价",
    }[args.index_name]

    bm25_hits, _ = store.search_bm25(query_terms, top_k=24)
    # 优先挑选近期新闻与对应百科定义
    news_hits = [h for h in bm25_hits if h.get("doc_type") != "maritime_fact"]
    news_hits.sort(key=lambda x: (x.get("date") or ""), reverse=True)
    fact_hits = [h for h in bm25_hits if h.get("doc_type") == "maritime_fact"]

    selected: List[Dict[str, Any]] = []
    seen_art = set()
    for h in fact_hits[:1] + news_hits:
        aid = h["article_id"]
        if aid in seen_art:
            continue
        seen_art.add(aid)
        selected.append({
            **h,
            "rrf_score": None,
            "bm25_score": h.get("score"),
            "bm25_rank": None,
            "vector_score": None,
            "vector_rank": None,
            "rerank_score": None,
            "channels": ["freight_index_tool"],
        })
        if len(selected) >= args.top_k:
            break

    return {"index_name": args.index_name, "items": selected, "count": len(selected)}


TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "query_port_kg": {
        "description": "查询港口知识图谱，返回港口/城市/国家/航线三元组与只读等价 Cypher。",
        "args_model": PortKGArgs,
        "handler": _tool_query_port_kg,
    },
    "search_maritime_news": {
        "description": "按关键词、语义或 yyyy/mm/dd 日期范围检索航运新闻库切片（受登录鉴权控制）。",
        "args_model": NewsSearchArgs,
        "handler": _tool_search_maritime_news,
    },
    "search_maritime_facts": {
        "description": "检索权威海事百科词条（运河、海峡、公约、贸易术语、滞期费、运价指数定义等）。",
        "args_model": FactSearchArgs,
        "handler": _tool_search_maritime_facts,
    },
    "get_port_weather": {
        "description": "通过免密钥 Open-Meteo API 查询全球主要枢纽港口的实时天气、气温、风速与阵风等级。",
        "args_model": PortWeatherArgs,
        "handler": _tool_get_port_weather,
    },
    "get_freight_index_brief": {
        "description": "汇总 SCFI / CCFI / BDI 航运运价指数的权威定义与最新新闻报道。",
        "args_model": FreightIndexArgs,
        "handler": _tool_get_freight_index_brief,
    },
}


def list_tool_schemas() -> List[Dict[str, Any]]:
    schemas: List[Dict[str, Any]] = []
    for name, meta in TOOL_REGISTRY.items():
        model_cls: Type[BaseModel] = meta["args_model"]
        schemas.append({
            "name": name,
            "description": meta["description"],
            "inputSchema": model_cls.model_json_schema(),
            "readonly": True,
        })
    return schemas


def execute_tool(
    tool_name: str,
    raw_args: Dict[str, Any],
    allow_external_api: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    spec = TOOL_REGISTRY.get(tool_name)
    if spec is None:
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"未知工具: {tool_name}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "data": None,
        }

    args_model: Type[BaseModel] = spec["args_model"]
    try:
        validated = args_model.model_validate(raw_args or {})
    except ValidationError as exc:
        err_msg = exc.errors()[0].get("msg", "参数校验失败") if exc.errors() else "参数校验失败"
        return {
            "ok": False,
            "tool": tool_name,
            "error": f"参数 Schema 校验失败: {err_msg}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "data": None,
        }

    handler: Callable[[BaseModel, bool], Dict[str, Any]] = spec["handler"]
    try:
        data = handler(validated, allow_external_api)
        return {
            "ok": True,
            "tool": tool_name,
            "args": validated.model_dump(),
            "error": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "data": data,
        }
    except Exception as exc:
        return {
            "ok": False,
            "tool": tool_name,
            "args": validated.model_dump(),
            "error": f"工具执行异常: {exc.__class__.__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "data": None,
        }
