# -*- coding: utf-8 -*-
"""
路 1：零依赖内存港口知识图谱 + 可选只读 Neo4j 检索服务
数据源：system/data/port_data.json（支持 港口 / 城市 / 国家 / 地区 / 航线 5 类实体与 4 类关系）
"""

import json
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_PORT_DATA_PATH = DATA_DIR / "port_data.json"

_WRITE_CYPHER_PATTERN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|CALL\s+dbms|LOAD\s+CSV)\b",
    re.IGNORECASE,
)


def is_readonly_cypher(cypher: str) -> bool:
    """只读 Cypher 白名单校验，防止任何写入或删改注入。"""
    if not cypher:
        return False
    stripped = cypher.strip()
    if not re.match(r"^(MATCH|OPTIONAL\s+MATCH)\b", stripped, re.IGNORECASE):
        return False
    if _WRITE_CYPHER_PATTERN.search(stripped):
        return False
    return "RETURN" in stripped.upper()


class PortKnowledgeGraph:
    def __init__(self, data_path: Path = DEFAULT_PORT_DATA_PATH):
        self.data_path = data_path
        self.records: List[Dict[str, str]] = []
        self.port_records: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        self.city_to_ports: Dict[str, Set[str]] = defaultdict(set)
        self.city_to_countries: Dict[str, Set[str]] = defaultdict(set)
        self.country_to_cities: Dict[str, Set[str]] = defaultdict(set)
        self.country_to_ports: Dict[str, Set[str]] = defaultdict(set)
        self.region_to_ports: Dict[str, Set[str]] = defaultdict(set)
        self.region_to_countries: Dict[str, Set[str]] = defaultdict(set)
        self.route_to_ports: Dict[str, Set[str]] = defaultdict(set)
        self.route_to_countries: Dict[str, Set[str]] = defaultdict(set)
        self.code_to_port: Dict[str, str] = {}

        # alias -> List[(entity_type, canonical_name)]
        self.alias_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.sorted_aliases: List[str] = []

        self.entity_counts: Dict[str, int] = {}
        self.relation_count: int = 0
        self._neo4j_graph = None
        self._load()

    def _add_alias(self, alias: str, etype: str, canonical: str) -> None:
        alias_clean = (alias or "").strip()
        if not alias_clean:
            return
        # 过滤单字符或纯英文短缩写以免误匹配
        is_ascii = all(ord(c) < 128 for c in alias_clean)
        if (is_ascii and len(alias_clean) < 3) or (not is_ascii and len(alias_clean) < 2):
            return
        key = alias_clean.lower()
        pair = (etype, canonical)
        if pair not in self.alias_map[key]:
            self.alias_map[key].append(pair)

    def _load(self) -> None:
        if not self.data_path.exists():
            return
        self.records = json.loads(self.data_path.read_text(encoding="utf-8"))

        ports: Set[str] = set()
        cities: Set[str] = set()
        countries: Set[str] = set()
        regions: Set[str] = set()
        routes: Set[str] = set()
        rel_set: Set[Tuple[str, str, str]] = set()

        for rec in self.records:
            port = (rec.get("港口中文") or "").strip()
            port_en = (rec.get("港口英文") or "").strip()
            port_code = (rec.get("港口代码") or "").strip()
            city = (rec.get("城市中文") or "").strip()
            city_en = (rec.get("城市英文") or "").strip()
            country = (rec.get("国家中文") or "").strip()
            country_en = (rec.get("国家英文") or "").strip()
            region = (rec.get("地区") or "").strip()
            route = (rec.get("航线中文") or "").strip()
            route_en = (rec.get("航线英文") or "").strip()

            if port:
                ports.add(port)
                self.port_records[port].append(rec)
                self._add_alias(port, "港口", port)
                if not port.endswith("港"):
                    self._add_alias(f"{port}港", "港口", port)
                self._add_alias(port_en, "港口", port)
                if port_code:
                    self.code_to_port[port_code.upper()] = port
                    self._add_alias(port_code, "港口", port)

            if city:
                cities.add(city)
                self._add_alias(city, "城市", city)
                if city.endswith("市") and len(city) > 2:
                    self._add_alias(city[:-1], "城市", city)
                self._add_alias(city_en, "城市", city)

            if country:
                countries.add(country)
                self._add_alias(country, "国家", country)
                self._add_alias(country_en, "国家", country)

            if region:
                regions.add(region)
                self._add_alias(region, "地区", region)

            if route:
                routes.add(route)
                self._add_alias(route, "航线", route)
                if not route.endswith("航线") and not route.endswith("线"):
                    self._add_alias(f"{route}航线", "航线", route)
                self._add_alias(route_en, "航线", route)

            if port and city:
                self.city_to_ports[city].add(port)
                rel_set.add((port, "located_in", city))
            if city and country:
                self.city_to_countries[city].add(country)
                self.country_to_cities[country].add(city)
                rel_set.add((city, "belongs_to", country))
            if port and country:
                self.country_to_ports[country].add(port)
            if port and region:
                self.region_to_ports[region].add(port)
                rel_set.add((port, "in_region", region))
            if country and region:
                self.region_to_countries[region].add(country)
            if port and route:
                self.route_to_ports[route].add(port)
                rel_set.add((port, "on_route", route))
            if country and route:
                self.route_to_countries[route].add(country)

        # 常见别名补充
        for alias, target in [("中国台湾", "中国台湾"), ("台湾", "中国台湾"), ("中美", "美国")]:
            if target in countries:
                self._add_alias(alias, "国家", target)

        self.entity_counts = {
            "港口": len(ports),
            "城市": len(cities),
            "国家": len(countries),
            "地区": len(regions),
            "航线": len(routes),
        }
        self.relation_count = len(rel_set)
        self.sorted_aliases = sorted(self.alias_map.keys(), key=len, reverse=True)

        # 可选连接 Neo4j（失败时不影响内存图谱运行）
        neo4j_uri = os.getenv("NEO4J_URI", "").strip()
        neo4j_user = os.getenv("NEO4J_USER", "").strip()
        neo4j_pwd = os.getenv("NEO4J_PASSWORD", "").strip()
        if neo4j_uri and neo4j_user and neo4j_pwd:
            try:
                from py2neo import Graph

                self._neo4j_graph = Graph(neo4j_uri, auth=(neo4j_user, neo4j_pwd))
            except Exception:
                self._neo4j_graph = None

    def extract_entities(self, query: str) -> List[Tuple[str, str]]:
        """基于最长优先匹配从问句中识别图谱实体。"""
        q_lower = (query or "").lower()
        found: List[Tuple[str, str]] = []
        matched_spans: List[Tuple[int, int]] = []

        for alias in self.sorted_aliases:
            idx = q_lower.find(alias)
            if idx == -1:
                continue
            span = (idx, idx + len(alias))
            # 英文单词边界检查，避免子串误伤
            if all(ord(c) < 128 for c in alias):
                before_ok = idx == 0 or not q_lower[idx - 1].isalnum()
                after_ok = span[1] == len(q_lower) or not q_lower[span[1]].isalnum()
                if not (before_ok and after_ok):
                    continue
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in matched_spans):
                continue
            matched_spans.append(span)
            for pair in self.alias_map[alias]:
                if pair not in found:
                    found.append(pair)
            if len(found) >= 8:
                break
        return found

    def _query_port_detail(self, port_name: str) -> Tuple[List[Dict[str, str]], str]:
        recs = self.port_records.get(port_name, [])[:3]
        triples: List[Dict[str, str]] = []
        for rec in recs:
            city = rec.get("城市中文", "")
            country = rec.get("国家中文", "")
            region = rec.get("地区", "")
            route = rec.get("航线中文", "")
            code = rec.get("港口代码", "")
            port_en = rec.get("港口英文", "")
            if city:
                triples.append({"subject": port_name, "predicate": "located_in", "object": city, "meta": f"代码:{code} {port_en}".strip()})
            if city and country:
                triples.append({"subject": city, "predicate": "belongs_to", "object": country, "meta": ""})
            if region:
                triples.append({"subject": port_name, "predicate": "in_region", "object": region, "meta": ""})
            if route:
                triples.append({"subject": port_name, "predicate": "on_route", "object": route, "meta": ""})
        cypher = (
            f"MATCH (p:港口 {{name: '{port_name}'}})-[:located_in]->(c:城市)-[:belongs_to]->(co:国家) "
            f"OPTIONAL MATCH (p)-[:in_region]->(r:地区) "
            f"OPTIONAL MATCH (p)-[:on_route]->(rt:航线) "
            f"RETURN p.name, c.name, co.name, r.name, rt.name LIMIT 10"
        )
        return triples, cypher

    def query(self, question: str, max_triples: int = 24) -> Dict[str, Any]:
        """执行图谱实体识别与多跳关系检索，返回命中三元组、等价 Cypher 与耗时。"""
        t0 = time.perf_counter()
        entities = self.extract_entities(question)
        triples: List[Dict[str, str]] = []
        cyphers: List[str] = []
        matched_entity_labels: List[str] = []

        # 判断问句偏好，决定优先展开哪类实体关系
        prefers_country = any(k in question for k in ("国家", "哪些港口", "什么港口", "港口有"))
        prefers_route = any(k in question for k in ("航线", "经过", "沿线", "地区"))

        seen_triple_keys: Set[Tuple[str, str, str]] = set()

        def add_triple(item: Dict[str, str]) -> None:
            key = (item["subject"], item["predicate"], item["object"])
            if key not in seen_triple_keys and len(triples) < max_triples:
                seen_triple_keys.add(key)
                triples.append(item)

        for etype, cname in entities:
            label = f"{etype}:{cname}"
            if label not in matched_entity_labels:
                matched_entity_labels.append(label)

            if etype == "港口":
                p_triples, p_cypher = self._query_port_detail(cname)
                for t in p_triples:
                    add_triple(t)
                cyphers.append(p_cypher)

            elif etype == "城市":
                ports = sorted(self.city_to_ports.get(cname, set()))[:12]
                countries = sorted(self.city_to_countries.get(cname, set()))
                for co in countries:
                    add_triple({"subject": cname, "predicate": "belongs_to", "object": co, "meta": ""})
                for p in ports:
                    add_triple({"subject": p, "predicate": "located_in", "object": cname, "meta": ""})
                cyphers.append(
                    f"MATCH (p:港口)-[:located_in]->(c:城市 {{name: '{cname}'}})-[:belongs_to]->(co:国家) "
                    f"RETURN p.name, c.name, co.name LIMIT 20"
                )

            elif etype == "国家":
                ports = sorted(self.country_to_ports.get(cname, set()))
                total_ports = len(ports)
                for p in ports[:12]:
                    cities = [r.get("城市中文", "") for r in self.port_records.get(p, [])[:1]]
                    city_info = f"城市:{cities[0]}" if cities and cities[0] else ""
                    add_triple({"subject": p, "predicate": "belongs_to_country", "object": cname, "meta": f"{city_info} (共{total_ports}个港口)".strip()})
                cyphers.append(
                    f"MATCH (p:港口)-[:located_in]->(:城市)-[:belongs_to]->(co:国家 {{name: '{cname}'}}) "
                    f"RETURN p.name LIMIT 20"
                )

            elif etype == "航线" and (prefers_route or not prefers_country):
                ports = sorted(self.route_to_ports.get(cname, set()))
                total_ports = len(ports)
                for p in ports[:12]:
                    add_triple({"subject": p, "predicate": "on_route", "object": cname, "meta": f"(航线收录{total_ports}个港口)"})
                cyphers.append(
                    f"MATCH (p:港口)-[:on_route]->(rt:航线 {{name: '{cname}'}}) RETURN p.name LIMIT 20"
                )

            elif etype == "地区":
                ports = sorted(self.region_to_ports.get(cname, set()))[:10]
                for p in ports:
                    add_triple({"subject": p, "predicate": "in_region", "object": cname, "meta": ""})
                cyphers.append(
                    f"MATCH (p:港口)-[:in_region]->(r:地区 {{name: '{cname}'}}) RETURN p.name LIMIT 20"
                )

        # 如配置了在线 Neo4j 且存在合法只读 Cypher，尝试校验连通性（结果仍统一走标准化输出）
        backend_mode = "in_memory_kg"
        if self._neo4j_graph and cyphers and is_readonly_cypher(cyphers[0]):
            try:
                _ = self._neo4j_graph.run(cyphers[0]).data()
                backend_mode = "neo4j_live"
            except Exception:
                backend_mode = "in_memory_kg_fallback"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        summary_lines = [
            f"- {t['subject']} --[{t['predicate']}]--> {t['object']}"
            + (f" ({t['meta']})" if t.get("meta") else "")
            for t in triples
        ]

        return {
            "hit": len(triples) > 0,
            "backend_mode": backend_mode,
            "entities": matched_entity_labels,
            "entity_names": [cname for _, cname in entities],
            "cypher": cyphers[0] if cyphers else "",
            "triples": triples,
            "summary_text": "\n".join(summary_lines),
            "elapsed_ms": elapsed_ms,
        }


_KG_INSTANCE: Optional[PortKnowledgeGraph] = None
_KG_LOCK = threading.Lock()


def get_port_kg() -> PortKnowledgeGraph:
    global _KG_INSTANCE
    if _KG_INSTANCE is None:
        with _KG_LOCK:
            if _KG_INSTANCE is None:
                _KG_INSTANCE = PortKnowledgeGraph()
    return _KG_INSTANCE
