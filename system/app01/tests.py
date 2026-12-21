# -*- coding: utf-8 -*-
import json
import os
import re
from unittest.mock import patch
from django.test import Client, TestCase

from app01.services.news_store import get_news_store
from app01.services.rate_limit import SlidingWindowRateLimiter


class LightweightMultiRecallTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_health_and_workspace(self):
        r_health = self.client.get("/healthz")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        html = r_home.content.decode("utf-8")
        self.assertIn("航运知识图谱与多路召回 RAG 问答系统", html)
        self.assertIn('placeholder="yyyy/mm/dd"', html)
        self.assertIn("仅按日期检索", html)
        self.assertIn("向量语义复杂召回", html)

    def test_system_status_no_secrets(self):
        resp = self.client.get("/api/system/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["kg"]["ready"])
        self.assertGreater(data["kg"]["records"], 3000)
        self.assertGreaterEqual(data["news"]["articles"], 250)
        self.assertTrue(data["news"]["bm25_ready"])
        self.assertRegex(data["news"]["date_range"]["min"], r"^\d{4}/\d{2}/\d{2}$")
        self.assertRegex(data["news"]["date_range"]["max"], r"^\d{4}/\d{2}/\d{2}$")
        self.assertGreaterEqual(data["facts"]["articles"], 60)
        self.assertGreater(len(data["facts"]["categories"]), 0)
        raw = json.dumps(data, ensure_ascii=False)
        self.assertNotIn("API_KEY", raw)

    def test_news_and_fact_endpoints(self):
        resp_kw = self.client.get("/api/news/hot-keywords")
        self.assertEqual(resp_kw.status_code, 200)
        self.assertGreater(len(resp_kw.json()["data"]), 0)

        resp_list = self.client.get("/api/news/list", {"keyword": "集装箱", "mode": "bm25", "page_size": 5})
        self.assertEqual(resp_list.status_code, 200)
        items = resp_list.json()["data"]["items"]
        self.assertGreater(len(items), 0)
        self.assertRegex(items[0]["date"], r"^\d{4}/\d{2}/\d{2}$")
        self.assertFalse(any(it["id"].startswith("fact_") for it in items))

        aid = items[0]["id"]
        resp_detail = self.client.get(f"/api/news/{aid}")
        self.assertEqual(resp_detail.status_code, 200)
        self.assertEqual(resp_detail.json()["data"]["id"], aid)

        # 仅按日期检索模式（应忽略 keyword，且兼容 yyyy/mm/dd）
        resp_date = self.client.get(
            "/api/news/list",
            {
                "keyword": "这个关键词肯定不存在于新闻里XYZ",
                "mode": "date",
                "start_date": "2026/12/10",
                "end_date": "2026/12/11",
                "page_size": 10,
            },
        )
        self.assertEqual(resp_date.status_code, 200)
        date_items = resp_date.json()["data"]["items"]
        self.assertGreater(len(date_items), 0)
        for it in date_items:
            self.assertIn(it["date"], ("2026/12/10", "2026/12/11"))

        # 航运权威百科详情接口
        store = get_news_store()
        self.assertGreaterEqual(len(store.facts), 60)
        fid = store.facts[0]["id"]
        r_fact = self.client.get(f"/api/facts/{fid}")
        self.assertEqual(r_fact.status_code, 200)
        self.assertEqual(r_fact.json()["data"]["id"], fid)
        self.assertEqual(self.client.get("/api/facts/fact_not_exists").status_code, 404)

    def test_qa_scenarios_and_validation(self):
      with patch.dict(os.environ, {"QA_AUTH_REQUIRED": "false"}):
        # 1. 空输入校验
        r_empty = self.client.post("/api/qa/ask", data=json.dumps({"question": ""}), content_type="application/json")
        self.assertEqual(r_empty.status_code, 400)

        # 2. 图谱多跳查询
        r_kg = self.client.post(
            "/api/qa/ask",
            data=json.dumps({"question": "上海港位于哪个城市和国家，在哪些航线上？"}),
            content_type="application/json",
        )
        self.assertEqual(r_kg.status_code, 200)
        d_kg = r_kg.json()["data"]
        self.assertFalse(d_kg["structured"]["refusal"])
        self.assertTrue(d_kg["validation"]["schema_valid"])
        self.assertTrue(any(c["source_id"] == "图谱" for c in d_kg["structured"]["citations"]))

        # 3. 航运新闻检索
        r_news = self.client.post(
            "/api/qa/ask",
            data=json.dumps({"question": "近期航运市场在运价和集装箱方面有哪些动态？"}),
            content_type="application/json",
        )
        self.assertEqual(r_news.status_code, 200)
        d_news = r_news.json()["data"]
        self.assertFalse(d_news["structured"]["refusal"])
        self.assertTrue(any(c["source_type"] == "news" for c in d_news["structured"]["citations"]))

        # 4. 图谱 + 新闻跨源复合
        r_hybrid = self.client.post(
            "/api/qa/ask",
            data=json.dumps({"question": "美国的港口有哪些？结合近期新闻看看北美航线动态。"}),
            content_type="application/json",
        )
        self.assertEqual(r_hybrid.status_code, 200)
        d_hyb = r_hybrid.json()["data"]
        self.assertFalse(d_hyb["structured"]["refusal"])
        source_types = {c["source_type"] for c in d_hyb["structured"]["citations"]}
        self.assertIn("knowledge_graph", source_types)
        self.assertIn("news", source_types)

        # 5. 航运权威事实百科召回
        r_fact_qa = self.client.post(
            "/api/qa/ask",
            data=json.dumps({"question": "什么是滞期费？"}),
            content_type="application/json",
        )
        self.assertEqual(r_fact_qa.status_code, 200)
        d_fact = r_fact_qa.json()["data"]
        self.assertFalse(d_fact["structured"]["refusal"])
        self.assertTrue(any(c["source_type"] == "maritime_fact" for c in d_fact["structured"]["citations"]))

        # 6. 向量语义复杂查询（无字面关键词命中，依赖 BGE-M3 向量检索）
        r_vec = self.client.post(
            "/api/qa/ask",
            data=json.dumps({
                "question": "海运企业电脑网络遭遇恶意加密软件索要赎金，以及船员夜间值守疏忽打瞌睡引发船体触底事故，近期有相关报道吗？"
            }),
            content_type="application/json",
        )
        self.assertEqual(r_vec.status_code, 200)
        d_vec = r_vec.json()["data"]
        self.assertFalse(d_vec["structured"]["refusal"])
        self.assertTrue(d_vec["validation"]["schema_valid"])
        self.assertEqual(d_vec["trace"]["vector_status"], "ok")
        self.assertGreaterEqual(d_vec["trace"]["top_scores"]["max_vector"], 0.65)
        self.assertGreater(len(d_vec["structured"]["citations"]), 0)
        vec_doc_ids = {c.get("ref_id") for c in d_vec["structured"]["citations"]}
        self.assertTrue(bool(vec_doc_ids & {"news_83947b06f8", "news_503e1964eb"}))

        # 7. 越界拒答边界
        r_ref = self.client.post(
            "/api/qa/ask",
            data=json.dumps({"question": "请帮我写一首关于西湖春天的七言绝句，并告诉我明天杭州温度。"}),
            content_type="application/json",
        )
        self.assertEqual(r_ref.status_code, 200)
        d_ref = r_ref.json()["data"]
        self.assertTrue(d_ref["structured"]["refusal"])
        self.assertEqual(d_ref["structured"]["confidence"], "low")
        self.assertEqual(d_ref["structured"]["citations"], [])

    def test_rate_limiter(self):
        limiter = SlidingWindowRateLimiter(max_per_hour=2, max_per_day=5)
        ok1, _ = limiter.check_and_record("10.0.0.1")
        ok2, _ = limiter.check_and_record("10.0.0.1")
        ok3, msg3 = limiter.check_and_record("10.0.0.1")
        self.assertTrue(ok1 and ok2)
        self.assertFalse(ok3)
        self.assertIn("每小时上限", msg3)


class ApiKeyAuthGateTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_auth_gate_and_single_account_flow(self):
        env_cfg = {
            "QA_AUTH_REQUIRED": "true",
            "QA_AUTH_USERNAME": "demo_admin",
            "QA_AUTH_PASSWORD": "test_pass_123",
            "OPENAI_API_KEY": "dummy",
            "OPENAI_MODEL": "deepseek-chat",
            "EMBEDDING_API_KEY": "dummy",
            "RERANK_API_KEY": "dummy",
        }
        with patch.dict(os.environ, env_cfg):
            # 1. 未登录状态：只读可用，但外部 API 能力全部锁定
            r_status = self.client.get("/api/system/status")
            self.assertEqual(r_status.status_code, 200)
            s = r_status.json()
            self.assertFalse(s["auth"]["authenticated"])
            self.assertTrue(s["auth"]["required_for_api"])
            self.assertFalse(s["auth"]["registration_enabled"])
            self.assertFalse(s["pipeline"]["llm_enabled"])
            self.assertFalse(s["pipeline"]["vector_query_enabled"])
            self.assertFalse(s["pipeline"]["rerank_enabled"])
            self.assertEqual(s["pipeline"]["llm_model"], "login_required_demo")

            # 2. 未登录问答：不调用外部 API，降级为只读检索模式
            r_qa = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？"}),
                content_type="application/json",
            )
            self.assertEqual(r_qa.status_code, 200)
            qa_data = r_qa.json()["data"]
            self.assertEqual(qa_data["validation"]["mode"], "retrieval_only_login_required")
            self.assertTrue(qa_data["validation"]["requires_login"])
            self.assertEqual(qa_data["trace"]["vector_status"], "disabled")
            self.assertEqual(qa_data["trace"]["rerank_mode"], "disabled")

            # 3. 未登录混合/向量新闻检索：自动降级为 BM25
            r_news = self.client.get("/api/news/list", {"keyword": "集装箱", "mode": "hybrid"})
            self.assertEqual(r_news.status_code, 200)
            nd = r_news.json()["data"]
            self.assertEqual(nd["mode"], "bm25")
            self.assertEqual(nd["downgraded_reason"], "login_required")

            # 4. 禁用注册端点返回 403
            self.assertEqual(self.client.post("/api/auth/register").status_code, 403)
            self.assertEqual(self.client.get("/register/").status_code, 403)

            # 5. 错误密码返回 401
            r_bad = self.client.post(
                "/api/auth/login",
                data=json.dumps({"username": "demo_admin", "password": "wrong"}),
                content_type="application/json",
            )
            self.assertEqual(r_bad.status_code, 401)

            # 6. 正确单账号登录解锁外部 API 状态
            r_ok = self.client.post(
                "/api/auth/login",
                data=json.dumps({"username": "demo_admin", "password": "test_pass_123"}),
                content_type="application/json",
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertTrue(r_ok.json()["data"]["authenticated"])

            s2 = self.client.get("/api/system/status").json()
            self.assertTrue(s2["auth"]["authenticated"])
            self.assertTrue(s2["pipeline"]["llm_enabled"])
            self.assertTrue(s2["pipeline"]["vector_query_enabled"])
            self.assertTrue(s2["pipeline"]["rerank_enabled"])

            # 7. 退出后恢复未登录锁定
            r_out = self.client.post("/api/auth/logout")
            self.assertEqual(r_out.status_code, 200)
            s3 = self.client.get("/api/system/status").json()
            self.assertFalse(s3["auth"]["authenticated"])
            self.assertFalse(s3["pipeline"]["llm_enabled"])
