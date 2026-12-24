# -*- coding: utf-8 -*-
"""
精简版路由配置：聚焦「航运多路召回智能问答 + 航运新闻资讯」，免登录直达。
"""

from django.urls import path
from app01.views import auth, index, news, qa

urlpatterns = [
    # 双 Tab 主工作台（只读检索免登录直达，调用外部 API 需单账号登录）
    path("", index.workspace, name="workspace"),
    path("healthz", index.healthz, name="healthz"),
    path("api/system/status", index.system_status, name="system_status"),

    # 单账号鉴权接口（禁用注册）
    path("api/auth/login", auth.auth_login, name="auth_login"),
    path("api/auth/logout", auth.auth_logout, name="auth_logout"),
    path("api/auth/me", auth.auth_me, name="auth_me"),
    path("api/auth/register", auth.auth_register_disabled, name="auth_register_disabled"),
    path("register/", auth.auth_register_disabled, name="register_disabled"),

    # 多路召回结构化智能问答与 Agent 工具/会话 API
    path("qa", qa.qa_page, name="qa_page"),
    path("qa/ask", qa.ask_question, name="qa_ask_legacy"),
    path("api/qa/ask", qa.ask_question, name="qa_ask"),
    path("api/qa/session/reset", qa.reset_session, name="qa_session_reset"),
    path("api/agent/tools", qa.list_agent_tools, name="agent_tools"),

    # 航运新闻与权威事实百科 API
    path("news/list", news.news_list, name="news_list"),
    path("api/news/list", news.news_api_list, name="news_api_list"),
    path("api/news/hot-keywords", news.news_hot_keywords, name="news_hot_keywords"),
    path("api/news/<str:article_id>", news.news_api_detail, name="news_api_detail"),
    path("api/facts/<str:fact_id>", news.fact_api_detail, name="fact_api_detail"),
]
