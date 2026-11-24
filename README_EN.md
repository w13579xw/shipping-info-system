<p align="center">
  <a href="./README.md">简体中文</a> | <strong>English</strong>
</p>

# Knowledge-Graph Enhanced Maritime Information Service System

A comprehensive maritime information platform built with **Django**, integrating **Knowledge-Graph Q&A (Neo4j + LLM)**, **Ship Visual Detection (YOLO)**, **Maritime News Search & Recommendation (Crawler + BM25 + Personalized Recommendation)**, **ECharts Data Visualization**, **Community Forum**, and **User/Admin Management**.

> Main Django web application lives in [`system/`](system/), while modular development scripts reside in `模块/`.

## Core Modules

| Module | Description |
| :--- | :--- |
| **Maritime Q&A (Graph-RAG)** | Natural-language Q&A grounded by a Neo4j port knowledge graph + DeepSeek LLM |
| **Ship Detection** | Image upload & deep-learning ship classification (cargo, carrier, cruise, tanker, warship) via YOLO |
| **News Search & Recommendation** | MongoDB-backed news with pagination, BM25 full-text search, trending & personalized recommendations |
| **User & Admin System** | Registration, CAPTCHA login, RBAC middleware, profile management, and admin CRUD |
| **Data Visualization** | Interactive ECharts dashboards for module traffic, user stats, and activity distribution |
| **Forum** | Posts, comments, sorting by recency/popularity, and access control |

## Tech Stack

- **Backend**: Django (Python)
- **Frontend**: Bootstrap, ECharts, jQuery, Marked, highlight.js
- **Databases**: MySQL (relational core, required), MongoDB (news, optional), Neo4j (port knowledge graph, optional)
- **AI / Algorithms**: DeepSeek API (OpenAI-compatible), Ultralytics YOLO, BM25 + jieba

## Quick Start

```bash
# 1. Create MySQL database:
#    CREATE DATABASE django DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;

# 2. Install dependencies & configure .env
cd system
pip install -r requirements.txt
cp .env.example .env

# 3. Migrate & run (default admin: Admin / 123)
python manage.py migrate
python manage.py runserver
```

Or launch Django + MySQL + MongoDB + Neo4j via Docker:

```bash
cd system
cp .env.example .env
docker compose up --build
```

For full chapter-by-chapter documentation and UI screenshots, see the [Chinese README](./README.md) and [`docs/`](docs/).
