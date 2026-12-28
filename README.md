# Long-term-Agent

**A Hybrid Long-Term Memory Agent Prototype with Vector DB + SQLite Persistence, Time-Decay Forgetting, and Multimodal Document Ingestion.**  
<sub>面向长周期多轮对话的长期记忆智能体原型（ChromaDB 语义向量库 + SQLite 会话持久化 + 记忆遗忘衰减与重拾机制 + 多模态文档解析）</sub>

<p>
  <img src="https://img.shields.io/static/v1?label=Language&message=Python%203.10%2B&color=2563EB&labelColor=1E293B&style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/static/v1?label=Framework&message=Django%205&color=0F172A&labelColor=1E293B&style=flat-square" alt="Django 5" />
  <img src="https://img.shields.io/static/v1?label=Storage&message=ChromaDB%20%2B%20SQLite&color=059669&labelColor=1E293B&style=flat-square" alt="ChromaDB + SQLite" />
  <img src="https://img.shields.io/static/v1?label=Status&message=v1%20Open-Source%20Prototype&color=334155&labelColor=1E293B&style=flat-square" alt="v1 Prototype" />
</p>

> **Project Lineage / 演进说明**：本仓库是 **长期记忆 Agent v1 开源原型**（核心记忆模块已完成工程化封装与技术授权，落地于国家级大学生创新创业训练计划项目）。该架构后续已持续演进为三端统一的 **`EduAgent-Personalized-Tutor` (v2, Private)**，升级引入 `Hippo-RAPTOR` 图谱树混合检索、`CLS-Sleep` 双周期睡眠记忆整合、`BKT-FSRS` 知识追踪与五阶主动苏格拉底状态机（详见主页 [`@RedLouie`](https://github.com/RedLouie)）。

---

## Architecture · 核心架构

```mermaid
flowchart LR
    U["User Input / File Upload"] --> M["Multimodal Parser · TXT / DOCX / PPTX / Vision"]
    M --> W["Memory Writer · OpenAI Embedding + MD5 Dedup"]
    W --> VDB["ChromaDB · Semantic Vector Store"]
    W --> SQL["SQLite · Session, Recent Turns & Weight Decay"]
    VDB --> RET["Context Retriever · Semantic + Recent 10 Turns"]
    SQL --> RET
    RET --> LLM["LLM Role Agent · Tutor / Teacher / Navigator"]
    LLM --> W
```

### Key Features
- **Dual-Store Memory Persistence（向量库 + 关系型库双存储）**：`ChromaDB` 负责语义向量检索，`SQLite` 负责用户/会话管理、精确最近 10 轮短期窗口与结构化元数据。
- **Human-Like Memory Decay & Reinforcement（记忆衰减与重拾机制）**：
  - 重复访问强化：相同记忆被再次命中或写入时权重按 `weight × 1.1` 递增；
  - 跨日遗忘衰减：超过 1 天未访问的记忆按每日 `weight × 0.98` 衰减，低于阈值 `0.1` 自动清理；
  - 排序加权：检索时联合余弦相似度与当前记忆权重（`cosine_similarity(embedding, query) × weight`）。
- **Multimodal Document Ingestion（多模态文档入库）**：`memory_agent_web` 支持上传 `.txt` / `.csv` / `.docx` / `.pptx` 及图片文件（Vision API 提取描述 + 长文档摘要压缩）并写入长期记忆库。
- **Multi-Role Prototype Variants（多角色场景原型）**：涵盖通用长记忆多模态 Web 端（`memory_agent_web/`）、苏格拉底英语跨文化学生端（`student_app/`）、思政教学备课教师端（`teacher_app/`）以及零框架单文件 CLI 原型（`examples/standalone_cli_agent.py`）。

---

## Repository Structure · 目录结构

```text
Long-term-Agent/
├── README.md
├── .env.example                       # API Key 与模型配置模板
├── requirements.txt                   # Python 依赖清单
├── memory_agent_web/                  # 核心版：Django + ChromaDB + SQLite + 多模态文件解析
│   ├── manage.py
│   ├── config/                        # Django 全局配置 (settings / urls / wsgi / asgi)
│   ├── chat_app/
│   │   ├── agent.py                   # ChromaDB + SQLite 双存储、衰减与文档摄取核心
│   │   ├── small_agent.py             # 会话标题摘要辅助 Agent
│   │   ├── models.py                  # User / ChatSession / ChatMessage 数据模型
│   │   ├── views.py                   # 对话、会话管理与文件上传接口
│   │   └── test_chroma.py             # ChromaDB 集合状态自检脚本
│   ├── templates/
│   └── static/
├── student_app/                       # 学生端原型：中英双语苏格拉底提问 + CEFR 多维评估 + 翻译辅助
├── teacher_app/                       # 教师端原型：课程思政映射、三维目标与教学活动设计
└── examples/
    └── standalone_cli_agent.py        # 极简单文件原型：纯 SQLite + NumPy 向量相似度与衰减
```

---

## Quick Start · 快速运行

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/RedLouie/Long-term-Agent.git
cd Long-term-Agent

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Never hardcode API keys in source code. Copy `.env.example` or export environment variables in your shell:

```powershell
# Windows PowerShell
$env:OPENAI_API_KEY="your-api-key-here"
$env:OPENAI_BASE_URL="https://api.openai.com/v1"   # 支持任意 OpenAI 兼容中转/本地网关
$env:LLM_CHAT_MODEL="gpt-4o-mini"
$env:LLM_EMBEDDING_MODEL="text-embedding-3-small"
```

```bash
# Linux / macOS
export OPENAI_API_KEY="your-api-key-here"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export LLM_CHAT_MODEL="gpt-4o-mini"
export LLM_EMBEDDING_MODEL="text-embedding-3-small"
```

### 3. Run the Core Web Prototype (`memory_agent_web/`)

```bash
cd memory_agent_web
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Open `http://127.0.0.1:8000/` in your browser.  
To run the student-end (`student_app/`) or teacher-end (`teacher_app/`) variant, switch into the corresponding folder and run the same `migrate` + `runserver` commands.

### 4. Inspect ChromaDB Memory Store (Optional)

```bash
cd memory_agent_web
python chat_app/test_chroma.py
```

---

## Prototype Limitations & Evolution Notes · 原型局限与演进方向

> As an early `v1` research prototype, this repository prioritizes clarity of core memory mechanics over production hardening. Known prototype gaps addressed in `v2 (EduAgent)` include:

- **Auth & Security**：原型视图采用简化明文会话登录逻辑，**仅限本地学习与演示使用**，不可直接暴露公网生产环境（`v2` 已升级 Django 完整 RBAC 与权限隔离）。
- **Retrieval Architecture**：`v1` 采用 ChromaDB 语义召回 + SQLite 权重衰减；`v2` 升级为真实稠密向量 + BM25 + 薄弱度调制 PPR 的三模态 RRF 融合（`Hippo-RAPTOR`）与类脑双周期睡眠整合（`CLS-Sleep`）。
- **Concurrency**：`v1` 使用默认 SQLite 同步连接；`v2` 已加入 WAL 并发模式与单会话互斥锁。

---

## Author

- **Hong Zhang (章红)** · [`@RedLouie`](https://github.com/RedLouie) · [`15961518037@163.com`](mailto:15961518037@163.com)
