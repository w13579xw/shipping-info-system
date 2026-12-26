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


class AgentP2CapabilitiesTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_tool_registry_and_validation(self):
        from app01.services.agent_tools import execute_tool

        r_tools = self.client.get("/api/agent/tools")
        self.assertEqual(r_tools.status_code, 200)
        payload = r_tools.json()["data"]
        self.assertEqual(payload["count"], 5)
        names = {t["name"] for t in payload["tools"]}
        self.assertEqual(
            names,
            {"query_port_kg", "search_maritime_news", "search_maritime_facts", "get_port_weather", "get_freight_index_brief"},
        )

        # 未知工具与非法参数拦截
        bad_tool = execute_tool("non_existent_tool", {})
        self.assertFalse(bad_tool["ok"])
        bad_args = execute_tool("search_maritime_news", {"top_k": 999})
        self.assertFalse(bad_args["ok"])
        self.assertIn("校验失败", bad_args["error"])

    def test_multi_turn_memory_rewrite_and_reset(self):
        sid = "test_mem_sess_01"
        with patch.dict(os.environ, {"QA_AUTH_REQUIRED": "false", "OPENAI_API_KEY": ""}):
            r1 = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？", "session_id": sid}),
                content_type="application/json",
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()["data"]
            self.assertFalse(d1["trace"]["agent"]["memory"]["rewritten"])

            # 指代追问：“它有哪些航线？” -> 应自动改写为包含“上海”或“上海港”
            r2 = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "它有哪些航线？", "session_id": sid}),
                content_type="application/json",
            )
            self.assertEqual(r2.status_code, 200)
            mem2 = r2.json()["data"]["trace"]["agent"]["memory"]
            self.assertTrue(mem2["rewritten"])
            self.assertIn("上海", mem2["rewritten_question"])

            # 清空会话记忆后不再改写
            r_rst = self.client.post(
                "/api/qa/session/reset",
                data=json.dumps({"session_id": sid}),
                content_type="application/json",
            )
            self.assertEqual(r_rst.status_code, 200)
            self.assertTrue(r_rst.json()["data"]["cleared"])

            r3 = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "它有哪些航线？", "session_id": sid}),
                content_type="application/json",
            )
            self.assertFalse(r3.json()["data"]["trace"]["agent"]["memory"]["rewritten"])

    def test_controlled_planning_weather_and_refusal_boundary(self):
        from unittest.mock import MagicMock

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "current": {
                "time": "2026-12-24T16:00",
                "temperature_2m": 11.2,
                "wind_speed_10m": 18.5,
                "wind_gusts_10m": 26.0,
                "weather_code": 2,
            }
        }
        with patch.dict(os.environ, {"QA_AUTH_REQUIRED": "false", "OPENAI_API_KEY": ""}), patch(
            "app01.services.agent_tools.requests.get", return_value=mock_resp
        ):
            r_w = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港现在的风力和天气怎么样？顺便查下它属于哪条航线。"}),
                content_type="application/json",
            )
            self.assertEqual(r_w.status_code, 200)
            dw = r_w.json()["data"]
            self.assertEqual(dw["trace"]["agent"]["route"], "agent_planned")
            self.assertLessEqual(dw["trace"]["agent"]["steps_executed"], 3)
            self.assertTrue(dw["validation"]["schema_valid"])
            sids = {c["source_id"] for c in dw["structured"]["citations"]}
            self.assertIn("图谱", sids)
            self.assertIn("实时气象", sids)

            # 非港口天气问题仍应走 fast_rag 并正常拒答
            r_ref = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "请帮我写一首关于西湖春天的七言绝句，并告诉我明天杭州温度。"}),
                content_type="application/json",
            )
            d_ref = r_ref.json()["data"]
            self.assertEqual(d_ref["trace"]["agent"]["route"], "fast_rag")
            self.assertTrue(d_ref["structured"]["refusal"])

    def test_agent_planned_respects_auth_gate(self):
        env_cfg = {
            "QA_AUTH_REQUIRED": "true",
            "QA_AUTH_USERNAME": "demo_admin",
            "QA_AUTH_PASSWORD": "test_pass_123",
            "OPENAI_API_KEY": "dummy",
            "EMBEDDING_API_KEY": "dummy",
            "RERANK_API_KEY": "dummy",
        }
        with patch.dict(os.environ, env_cfg):
            r = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "汇总近期 SCFI / CCFI 运价指数动态，并说明上海港所在航线。"}),
                content_type="application/json",
            )
            self.assertEqual(r.status_code, 200)
            d = r.json()["data"]
            self.assertEqual(d["trace"]["agent"]["route"], "agent_planned")
            self.assertEqual(d["validation"]["mode"], "retrieval_only_login_required")
            self.assertTrue(d["validation"]["requires_login"])


class ModelRouterFailoverTests(TestCase):
    def setUp(self):
        from app01.services.model_router import clear_model_cache, get_cooldown_tracker

        self.client = Client()
        get_cooldown_tracker().reset_all()
        clear_model_cache()

    def tearDown(self):
        from app01.services.model_router import clear_model_cache, get_cooldown_tracker

        get_cooldown_tracker().reset_all()
        clear_model_cache()

    def test_resolve_llm_model_sends_bearer_header(self):
        from unittest.mock import MagicMock
        from app01.services.model_router import resolve_llm_model

        captured = {}

        def fake_urlopen(req, timeout=2.5):
            captured["auth"] = req.get_header("Authorization")
            captured["url"] = req.full_url
            m = MagicMock()
            m.__enter__.return_value = m
            m.read.return_value = json.dumps({"data": [{"id": "shipping-agent-qwen3-8b"}]}).encode("utf-8")
            return m

        with patch("app01.services.model_router.urllib.request.urlopen", side_effect=fake_urlopen):
            model_id = resolve_llm_model("https://gpu.example.com/v1", "auto", api_key="secret_tok_99")
        self.assertEqual(model_id, "shipping-agent-qwen3-8b")
        self.assertEqual(captured["auth"], "Bearer secret_tok_99")
        self.assertEqual(captured["url"], "https://gpu.example.com/v1/models")

    def test_primary_llm_healthy_uses_primary_only(self):
        from unittest.mock import MagicMock

        valid_json = json.dumps(
            {
                "answer": "上海港位于中国上海 [图谱]。",
                "citations": [{"source_id": "图谱", "source_type": "knowledge_graph", "title": "港口知识图谱", "ref_id": ""}],
                "entities": ["上海"],
                "confidence": "high",
                "refusal": False,
                "refusal_reason": "",
            },
            ensure_ascii=False,
        )
        created_clients = []

        class FakeOpenAI:
            def __init__(self, api_key, base_url, max_retries=0, default_headers=None):
                created_clients.append((api_key, base_url))
                self.chat = MagicMock()
                msg = MagicMock()
                msg.content = valid_json
                choice = MagicMock()
                choice.message = msg
                resp = MagicMock()
                resp.choices = [choice]
                self.chat.completions.create.return_value = resp

        env_cfg = {
            "QA_AUTH_REQUIRED": "false",
            "PRIMARY_OPENAI_BASE_URL": "https://gpu.example.com/v1",
            "PRIMARY_OPENAI_API_KEY": "primary_secret",
            "PRIMARY_OPENAI_MODEL": "auto",
            "OPENAI_BASE_URL": "https://api.deepseek.com",
            "OPENAI_API_KEY": "cloud_deepseek_secret",
            "OPENAI_MODEL": "deepseek-chat",
            "EMBEDDING_API_KEY": "",
            "RERANK_API_KEY": "",
        }
        with patch.dict(os.environ, env_cfg), patch(
            "app01.services.model_router._probe_models_endpoint",
            return_value=(True, "shipping-agent-qwen3-8b", ""),
        ), patch("openai.OpenAI", FakeOpenAI):
            r = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？"}),
                content_type="application/json",
            )
        self.assertEqual(r.status_code, 200)
        d = r.json()["data"]
        self.assertEqual(d["validation"]["mode"], "llm:shipping-agent-qwen3-8b")
        self.assertEqual(d["trace"]["llm_routing"]["selected_tier"], "primary")
        self.assertFalse(d["trace"]["llm_routing"]["fallback_triggered"])
        self.assertEqual(created_clients, [("primary_secret", "https://gpu.example.com/v1")])

    def test_primary_llm_failure_falls_back_and_enters_cooldown(self):
        from unittest.mock import MagicMock

        valid_json = json.dumps(
            {
                "answer": "上海港位于中国上海 [图谱]。",
                "citations": [{"source_id": "图谱", "source_type": "knowledge_graph", "title": "港口知识图谱", "ref_id": ""}],
                "entities": ["上海"],
                "confidence": "high",
                "refusal": False,
                "refusal_reason": "",
            },
            ensure_ascii=False,
        )
        probe_calls = []
        created_clients = []

        def fake_probe(base_url, api_key="", timeout_sec=2.5):
            probe_calls.append(base_url)
            return False, "", "ConnectionError: tunnel offline"

        class FakeOpenAI:
            def __init__(self, api_key, base_url, max_retries=0, default_headers=None):
                created_clients.append((api_key, base_url))
                self.chat = MagicMock()
                msg = MagicMock()
                msg.content = valid_json
                choice = MagicMock()
                choice.message = msg
                resp = MagicMock()
                resp.choices = [choice]
                self.chat.completions.create.return_value = resp

        env_cfg = {
            "QA_AUTH_REQUIRED": "false",
            "PRIMARY_OPENAI_BASE_URL": "https://gpu.example.com/v1",
            "PRIMARY_OPENAI_API_KEY": "primary_secret",
            "PRIMARY_OPENAI_MODEL": "auto",
            "PRIMARY_COOLDOWN_SECONDS": "60",
            "OPENAI_BASE_URL": "https://api.deepseek.com",
            "OPENAI_API_KEY": "cloud_deepseek_secret",
            "OPENAI_MODEL": "deepseek-chat",
            "EMBEDDING_API_KEY": "",
            "RERANK_API_KEY": "",
        }
        with patch.dict(os.environ, env_cfg), patch(
            "app01.services.model_router._probe_models_endpoint",
            side_effect=fake_probe,
        ), patch("openai.OpenAI", FakeOpenAI):
            r1 = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？"}),
                content_type="application/json",
            )
            r2 = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？"}),
                content_type="application/json",
            )

        d1 = r1.json()["data"]
        d2 = r2.json()["data"]
        self.assertEqual(d1["validation"]["mode"], "llm:deepseek-chat(fallback)")
        self.assertEqual(d1["trace"]["llm_routing"]["selected_tier"], "fallback")
        self.assertTrue(d1["trace"]["llm_routing"]["fallback_triggered"])
        self.assertIn("primary_unreachable", d1["trace"]["llm_routing"]["fallback_reason"])
        # 第二次请求命中熔断冷却期，不再探测离线主节点
        self.assertEqual(len(probe_calls), 1)
        self.assertIn("primary_in_cooldown", d2["trace"]["llm_routing"]["fallback_reason"])
        # 确保云端 DeepSeek 密钥只发送到 DeepSeek 地址
        self.assertTrue(all(url == "https://api.deepseek.com" for _, url in created_clients))

    def test_primary_embedding_and_rerank_fallback(self):
        from unittest.mock import MagicMock
        from app01.services.hybrid_retriever import rerank_candidates
        from app01.services.news_store import get_news_store

        store = get_news_store()
        emb_calls = []

        class FakeEmbOpenAI:
            def __init__(self, api_key, base_url, max_retries=0, default_headers=None):
                self.base_url = base_url
                self.embeddings = MagicMock()

                def fake_create(model, input, timeout=12):
                    emb_calls.append((api_key, base_url))
                    if "gpu.example.com" in base_url:
                        raise RuntimeError("primary offline")
                    m = MagicMock()
                    d0 = MagicMock()
                    d0.embedding = [1.0] * 1024
                    m.data = [d0]
                    return m

                self.embeddings.create.side_effect = fake_create

        rr_calls = []

        def fake_post(url, headers, json, timeout):
            rr_calls.append((headers.get("Authorization"), url))
            if "gpu.example.com" in url:
                raise RuntimeError("primary rerank offline")
            m = MagicMock()
            m.raise_for_status.return_value = None
            m.json.return_value = {"results": [{"index": 0, "relevance_score": 0.91}]}
            return m

        env_cfg = {
            "PRIMARY_EMBEDDING_BASE_URL": "https://gpu.example.com/v1",
            "PRIMARY_EMBEDDING_API_KEY": "p_emb",
            "EMBEDDING_BASE_URL": "https://api.siliconflow.cn/v1",
            "EMBEDDING_API_KEY": "sf_emb",
            "PRIMARY_RERANK_BASE_URL": "https://gpu.example.com/v1",
            "PRIMARY_RERANK_API_KEY": "p_rr",
            "RERANK_BASE_URL": "https://api.siliconflow.cn/v1",
            "RERANK_API_KEY": "sf_rr",
            "ENABLE_RERANK": "true",
        }
        with patch.dict(os.environ, env_cfg), patch("openai.OpenAI", FakeEmbOpenAI), patch(
            "app01.services.hybrid_retriever.requests.post", side_effect=fake_post
        ):
            vec, status = store.encode_query("上海港运价")
            cands = [{"title": "标题", "text": "正文", "chunk_id": "c1", "article_id": "a1"}]
            ranked, rr_mode, _ = rerank_candidates("上海港运价", cands, top_k=1)

        self.assertIsNotNone(vec)
        self.assertEqual(status, "ok")
        self.assertEqual(emb_calls, [("p_emb", "https://gpu.example.com/v1"), ("sf_emb", "https://api.siliconflow.cn/v1")])
        self.assertEqual(len(ranked), 1)
        self.assertEqual(rr_mode, "rerank:BAAI/bge-reranker-v2-m3(fallback)")
        self.assertEqual(
            rr_calls,
            [("Bearer p_rr", "https://gpu.example.com/v1/rerank"), ("Bearer sf_rr", "https://api.siliconflow.cn/v1/rerank")],
        )

    def test_system_status_reports_routing_mode_without_secrets(self):
        env_cfg = {
            "QA_AUTH_REQUIRED": "false",
            "PRIMARY_OPENAI_BASE_URL": "https://secret-gpu.example.com/v1",
            "PRIMARY_OPENAI_API_KEY": "top_secret_primary",
            "PRIMARY_OPENAI_MODEL": "auto",
            "OPENAI_API_KEY": "top_secret_cloud",
            "OPENAI_MODEL": "deepseek-chat",
        }
        with patch.dict(os.environ, env_cfg), patch(
            "app01.services.model_router._probe_models_endpoint",
            return_value=(True, "shipping-agent-qwen3-8b", ""),
        ):
            resp = self.client.get("/api/system/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        raw = json.dumps(body, ensure_ascii=False)
        self.assertNotIn("top_secret_primary", raw)
        self.assertNotIn("top_secret_cloud", raw)
        self.assertNotIn("secret-gpu.example.com", raw)
        self.assertEqual(body["pipeline"]["llm_routing_mode"], "primary_with_fallback")
        self.assertTrue(body["pipeline"]["primary_llm_configured"])
        self.assertTrue(body["pipeline"]["fallback_llm_configured"])
        self.assertEqual(body["pipeline"]["llm_model"], "shipping-agent-qwen3-8b")

    def test_unauthenticated_never_calls_3090_primary_endpoints(self):
        env_cfg = {
            "QA_AUTH_REQUIRED": "true",
            "QA_AUTH_USERNAME": "demo_admin",
            "QA_AUTH_PASSWORD": "test_pass_123",
            "PRIMARY_OPENAI_BASE_URL": "https://gpu-llm.example.com/v1",
            "PRIMARY_OPENAI_API_KEY": "p_llm",
            "PRIMARY_OPENAI_MODEL": "auto",
            "PRIMARY_EMBEDDING_BASE_URL": "https://gpu-bge.example.com/v1",
            "PRIMARY_EMBEDDING_API_KEY": "p_emb",
            "PRIMARY_RERANK_BASE_URL": "https://gpu-bge.example.com/v1",
            "PRIMARY_RERANK_API_KEY": "p_rr",
            "OPENAI_API_KEY": "cloud_llm",
            "EMBEDDING_API_KEY": "cloud_emb",
            "RERANK_API_KEY": "cloud_rr",
        }
        with patch.dict(os.environ, env_cfg), patch(
            "app01.services.model_router._probe_models_endpoint",
            side_effect=AssertionError("unauthenticated must not probe 3090 LLM"),
        ) as m_probe, patch(
            "openai.OpenAI",
            side_effect=AssertionError("unauthenticated must not call LLM/Embedding"),
        ) as m_openai, patch(
            "app01.services.hybrid_retriever.requests.post",
            side_effect=AssertionError("unauthenticated must not call Rerank"),
        ) as m_rr:
            rs = self.client.get("/api/system/status")
            self.assertEqual(rs.status_code, 200)
            sd = rs.json()
            self.assertFalse(sd["pipeline"]["llm_enabled"])
            self.assertFalse(sd["pipeline"]["vector_query_enabled"])
            self.assertFalse(sd["pipeline"]["rerank_enabled"])
            self.assertEqual(sd["pipeline"]["llm_model"], "login_required_demo")

            rq = self.client.post(
                "/api/qa/ask",
                data=json.dumps({"question": "上海港位于哪个城市和国家？"}),
                content_type="application/json",
            )
            self.assertEqual(rq.status_code, 200)
            qd = rq.json()["data"]
            self.assertEqual(qd["validation"]["mode"], "retrieval_only_login_required")
            self.assertTrue(qd["validation"]["requires_login"])

            rn = self.client.get("/api/news/list", {"keyword": "集装箱", "mode": "hybrid"})
            self.assertEqual(rn.status_code, 200)
            nd = rn.json()["data"]
            self.assertEqual(nd["mode"], "bm25")
            self.assertEqual(nd["downgraded_reason"], "login_required")

            m_probe.assert_not_called()
            m_openai.assert_not_called()
            m_rr.assert_not_called()

    def test_ngrok_skip_browser_warning_header(self):
        from app01.services.model_router import get_extra_headers

        self.assertEqual(
            get_extra_headers("https://demo-agent.ngrok-free.app/v1"),
            {"ngrok-skip-browser-warning": "1"},
        )
        self.assertEqual(get_extra_headers("https://api.deepseek.com"), {})
