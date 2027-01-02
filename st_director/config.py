"""配置：环境变量 + 可选 .env（零依赖解析）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    """把 .env 里尚未定义的变量补进 os.environ。

    真实环境变量优先，所以命令行里临时覆盖的值得以生效。
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def _num(value: str | None, default):
    if value in (None, ""):
        return default
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        return default


def _bool(value: str | None, default: bool) -> bool:
    if value in (None, ""):
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_weights(value: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """解析 "0.7,0.2,0.1" 这样的三元组（语义相关 / 时间衰减 / 情感显著度）。"""
    if not value:
        return default
    try:
        parts = tuple(float(x.strip()) for x in value.split(","))
    except ValueError:
        return default
    return parts if len(parts) == 3 else default


def _parse_model_map(value: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in (value or "").split(","):
        if "=" not in pair:
            continue
        src, _, dst = pair.partition("=")
        src, dst = src.strip(), dst.strip()
        if src and dst:
            out[src] = dst
    return out


@dataclass(frozen=True)
class Config:
    root: Path
    host: str
    port: int
    upstream_base_url: str
    upstream_api_key: str
    upstream_timeout_s: float
    upstream_reasoning_effort: str
    upstream_disable_thinking: bool
    upstream_min_max_tokens: int
    proxy_api_key: str
    upstream_model: str
    model_map: dict[str, str]
    model_ids: list[str]
    log_enabled: bool
    log_dir: Path
    log_prompts: bool
    director_enabled: bool
    director_anticliche_enabled: bool
    time_inject: bool
    inject_position: str
    cache_stabilize_prefix: bool
    cache_stabilize_max_relocate_chars: int
    context_max_history_chars: int
    context_keep_recent_turns: int
    context_summary_max_chars: int
    max_body_bytes: int
    memory_db: Path
    memory_model: str
    memory_reasoning_effort: str
    memory_disable_thinking: bool
    memory_json_mode: bool
    memory_json_schema: bool
    memory_auto_close_loops: bool
    memory_extract_assistant: bool
    memory_auto: bool
    memory_poll_seconds: float
    background_idle_seconds: float
    memory_max_attempts: int
    memory_batch: int
    memory_inject: bool
    memory_scope_by_character: bool
    memory_scope_strict: bool
    memory_inject_max_chars: int
    memory_core_facts: int
    memory_profile_predicates: str
    memory_profile_facts: int
    memory_top_k: int
    memory_open_loops: int
    memory_open_loop_max_stale_days: int
    memory_half_life_days: float
    memory_min_score: float
    memory_weights: tuple[float, float, float]
    memory_adaptive_rag: bool
    memory_contextual_query: bool
    memory_graph_expand: bool
    memory_graph_boost: float
    memory_guard_grounding: bool
    memory_guard_grounding_facts: bool
    memory_guard_grounding_loops: bool
    memory_guard_example_leak: bool
    memory_guard_speech_act: bool
    memory_guard_subject: bool
    memory_guard_predicate: bool
    memory_guard_due: bool
    memory_guard_object: bool
    memory_guard_habit: bool
    memory_guard_kind_repair: bool
    memory_promote_threshold: int
    memory_consolidate_model: str
    memory_consolidate_max_steps: int
    memory_consolidate_max_actions: int
    memory_consolidate_stale_days: int
    memory_bitemporal_auto_evolve: bool
    sleeptime_enabled: bool
    sleeptime_interval_minutes: float
    sleeptime_use_llm: bool
    sleeptime_model: str
    sleeptime_card_inject: bool
    sleeptime_card_max_chars: int
    relationship_enabled: bool
    relationship_inject: bool
    relationship_max_chars: int
    proactive_enabled: bool
    proactive_poll_seconds: float
    proactive_cooldown_hours: float
    proactive_idle_minutes: float
    proactive_max_nudges: int
    proactive_quiet_hours: str
    proactive_draft: bool
    proactive_model: str
    proactive_webhook_url: str
    proactive_webhook_kind: str
    proactive_webhook_timeout_s: float
    proactive_panel_url: str
    proactive_notify_macos: bool
    simulator_model: str
    intent_enabled: bool
    intent_model: str
    intent_fallback_enabled: bool
    embedding_enabled: bool
    embedding_model: str
    embedding_base_url: str
    embedding_timeout_s: float
    embedding_query_timeout_s: float
    embedding_weight: float
    embedding_episode_floor: float
    rerank_enabled: bool
    rerank_backend: str
    rerank_base_url: str
    rerank_api_key: str
    rerank_model: str
    rerank_timeout_s: float
    rerank_top_n: int
    rerank_weight: float
    rerank_min_score: float
    tool_routing_enabled: bool
    output_review_enabled: bool
    output_retry_enabled: bool
    output_retry_max: int
    output_repetition_threshold: float
    output_empty_retry_enabled: bool
    stream_review_buffer_chars: int
    stream_safety_append: bool
    safety_mode: str
    safety_age_group: str
    safety_content_level: str
    safety_redact: bool
    safety_crisis_response: str

    def summary(self) -> dict:
        """给 `st-director check` 和 /health 用的可读配置摘要。"""
        return {
            "host": self.host,
            "port": self.port,
            "upstream_base_url": self.upstream_base_url,
            "upstream_key_set": bool(self.upstream_api_key),
            "upstream_reasoning_effort": self.upstream_reasoning_effort or None,
            "upstream_disable_thinking": self.upstream_disable_thinking,
            "upstream_min_max_tokens": self.upstream_min_max_tokens,
            "model_ids": self.model_ids,
            "model_map": self.model_map,
            "upstream_model": self.upstream_model or None,
            "proxy_key_required": bool(self.proxy_api_key),
            "director_enabled": self.director_enabled,
            "director_anticliche_enabled": self.director_anticliche_enabled,
            "time_inject": self.time_inject,
            "inject_position": self.inject_position,
            "cache_stabilize_prefix": self.cache_stabilize_prefix,
            "cache_stabilize_max_relocate_chars": self.cache_stabilize_max_relocate_chars,
            "context_max_history_chars": self.context_max_history_chars,
            "context_keep_recent_turns": self.context_keep_recent_turns,
            "context_summary_max_chars": self.context_summary_max_chars,
            "log_enabled": self.log_enabled,
            "log_prompts": self.log_prompts,
            "log_dir": str(self.log_dir),
            "max_body_bytes": self.max_body_bytes,
            "memory_db": str(self.memory_db),
            "memory_model": self.memory_model or None,
            "memory_reasoning_effort": self.memory_reasoning_effort or None,
            "memory_disable_thinking": self.memory_disable_thinking,
            "memory_json_mode": self.memory_json_mode,
            "memory_json_schema": self.memory_json_schema,
            "memory_auto_close_loops": self.memory_auto_close_loops,
            "memory_extract_assistant": self.memory_extract_assistant,
            "memory_auto": self.memory_auto,
            "memory_inject": self.memory_inject,
            "memory_scope_by_character": self.memory_scope_by_character,
            "memory_scope_strict": self.memory_scope_strict,
            "memory_inject_max_chars": self.memory_inject_max_chars,
            "memory_min_score": self.memory_min_score,
            "memory_weights": list(self.memory_weights),
            "memory_core_facts": self.memory_core_facts,
            "memory_profile_facts": self.memory_profile_facts,
            "memory_top_k": self.memory_top_k,
            "memory_open_loops": self.memory_open_loops,
            "memory_open_loop_max_stale_days": self.memory_open_loop_max_stale_days,
            "memory_adaptive_rag": self.memory_adaptive_rag,
            "memory_contextual_query": self.memory_contextual_query,
            "memory_graph_expand": self.memory_graph_expand,
            "memory_poll_seconds": self.memory_poll_seconds,
            "background_idle_seconds": self.background_idle_seconds,
            "memory_guard_grounding": self.memory_guard_grounding,
            "memory_guard_grounding_facts": self.memory_guard_grounding_facts,
            "memory_guard_predicate": self.memory_guard_predicate,
            "memory_guard_due": self.memory_guard_due,
            "memory_guard_object": self.memory_guard_object,
            "memory_guard_habit": self.memory_guard_habit,
            "memory_guard_kind_repair": self.memory_guard_kind_repair,
            "memory_guard_grounding_loops": self.memory_guard_grounding_loops,
            "memory_guard_example_leak": self.memory_guard_example_leak,
            "memory_guard_speech_act": self.memory_guard_speech_act,
            "memory_guard_subject": self.memory_guard_subject,
            "memory_promote_threshold": self.memory_promote_threshold,
            "memory_consolidate_model": self.memory_consolidate_model or None,
            "memory_consolidate_max_steps": self.memory_consolidate_max_steps,
            "memory_consolidate_max_actions": self.memory_consolidate_max_actions,
            "memory_consolidate_stale_days": self.memory_consolidate_stale_days,
            "memory_bitemporal_auto_evolve": self.memory_bitemporal_auto_evolve,
            "sleeptime_enabled": self.sleeptime_enabled,
            "sleeptime_interval_minutes": self.sleeptime_interval_minutes,
            "sleeptime_use_llm": self.sleeptime_use_llm,
            "sleeptime_model": self.sleeptime_model or None,
            "sleeptime_card_inject": self.sleeptime_card_inject,
            "sleeptime_card_max_chars": self.sleeptime_card_max_chars,
            "relationship_enabled": self.relationship_enabled,
            "relationship_inject": self.relationship_inject,
            "proactive_enabled": self.proactive_enabled,
            "proactive_cooldown_hours": self.proactive_cooldown_hours,
            "proactive_idle_minutes": self.proactive_idle_minutes,
            "proactive_max_nudges": self.proactive_max_nudges,
            "proactive_quiet_hours": self.proactive_quiet_hours,
            "proactive_webhook_kind": self.proactive_webhook_kind,
            "proactive_webhook_set": bool(self.proactive_webhook_url),
            "proactive_notify_macos": self.proactive_notify_macos,
            "simulator_model": self.simulator_model or None,
            "intent_enabled": self.intent_enabled,
            "intent_fallback_enabled": self.intent_fallback_enabled,
            "embedding_enabled": self.embedding_enabled,
            "embedding_model": self.embedding_model,
            "embedding_query_timeout_s": self.embedding_query_timeout_s,
            "embedding_episode_floor": self.embedding_episode_floor,
            "rerank_enabled": self.rerank_enabled,
            "rerank_backend": self.rerank_backend,
            "rerank_model": self.rerank_model,
            "rerank_key_set": bool(self.rerank_api_key),
            "rerank_top_n": self.rerank_top_n,
            "rerank_weight": self.rerank_weight,
            "tool_routing_enabled": self.tool_routing_enabled,
            "output_review_enabled": self.output_review_enabled,
            "output_retry_enabled": self.output_retry_enabled,
            "output_repetition_threshold": self.output_repetition_threshold,
            "output_empty_retry_enabled": self.output_empty_retry_enabled,
            "stream_review_buffer_chars": self.stream_review_buffer_chars,
            "stream_safety_append": self.stream_safety_append,
            "safety_mode": self.safety_mode,
            "safety_age_group": self.safety_age_group,
            "safety_content_level": self.safety_content_level,
            "safety_redact": self.safety_redact,
        }


def load_config() -> Config:
    load_dotenv(ROOT / ".env")
    env = os.environ
    return Config(
        root=ROOT,
        host=env.get("HOST") or "127.0.0.1",
        port=_num(env.get("PORT"), 8787),
        upstream_base_url=(env.get("UPSTREAM_BASE_URL") or "https://api.openai.com/v1").rstrip("/"),
        upstream_api_key=env.get("UPSTREAM_API_KEY") or "",
        # 环境变量沿用毫秒，内部换算成秒
        upstream_timeout_s=_num(env.get("UPSTREAM_TIMEOUT_MS"), 600_000) / 1000.0,
        # 对话热路径思考控制（留空/false 保持透传；Ollama Qwen3 设为 none 可把单轮延迟从 ~48s 压到 ~5s）
        upstream_reasoning_effort=(env.get("UPSTREAM_REASONING_EFFORT") or "").strip(),
        upstream_disable_thinking=_bool(env.get("UPSTREAM_DISABLE_THINKING"), False),
        # 对话热路径最小 max_tokens 保底（0=不改；设 2048 可防止 Qwen3 思考烧光 ST 默认的 1030 token）
        upstream_min_max_tokens=max(0, _num(env.get("UPSTREAM_MIN_MAX_TOKENS"), 0)),
        proxy_api_key=env.get("PROXY_API_KEY") or "",
        upstream_model=env.get("UPSTREAM_MODEL") or "",
        model_map=_parse_model_map(env.get("MODEL_MAP")),
        model_ids=[s.strip() for s in (env.get("MODEL_IDS") or "st-director").split(",") if s.strip()],
        log_enabled=_bool(env.get("LOG_ENABLED"), True),
        log_dir=(ROOT / (env.get("LOG_DIR") or "logs")).resolve(),
        log_prompts=_bool(env.get("LOG_PROMPTS"), True),
        director_enabled=_bool(env.get("DIRECTOR_ENABLED"), False),
        # 抗套路微调：连续两轮助手回复开场动作/句式高度相似时，注入 1 句轻提示打断复读惯性
        director_anticliche_enabled=_bool(env.get("DIRECTOR_ANTICLICHE_ENABLED"), True),
        # 注入当前本地日期/星期/时间/时段（默认开启，0ms 延迟，使角色能准确回答时间并具备昼夜与待办日期感）
        time_inject=_bool(env.get("TIME_INJECT"), True),
        inject_position=(
            pos
            if (pos := (env.get("INJECT_POSITION") or "tail_system").strip().lower())
            in ("tail_system", "before_last_user", "merge_first_system")
            else "tail_system"
        ),
        # KV-Cache 前缀稳定化：把跨轮变化的动态世界书/易变前缀 system 块移至尾部，并启用分段冻结摘要复用
        cache_stabilize_prefix=_bool(env.get("CACHE_STABILIZE_PREFIX"), True),
        # 多 Slot 自适应尾移阈值（字符数，0=总是尾移；默认 800：2 种以内超大世界书留原位吃 Ollama 多 Slot，>=3 种或中小块立即尾移）
        cache_stabilize_max_relocate_chars=max(0, _num(env.get("CACHE_STABILIZE_MAX_RELOCATE_CHARS"), 800)),
        # 长对话滚动上下文压缩（0=关闭；>0 时将超过该字数的较早对话压成紧凑「前情提要」）
        context_max_history_chars=max(0, _num(env.get("CONTEXT_MAX_HISTORY_CHARS"), 0)),
        context_keep_recent_turns=max(1, _num(env.get("CONTEXT_KEEP_RECENT_TURNS"), 6)),
        context_summary_max_chars=max(80, _num(env.get("CONTEXT_SUMMARY_MAX_CHARS"), 500)),
        max_body_bytes=_num(env.get("MAX_BODY_BYTES"), 64 * 1024 * 1024),
        memory_db=(ROOT / (env.get("MEMORY_DB") or "data/memory.sqlite3")).resolve(),
        memory_model=env.get("MEMORY_MODEL") or "",
        memory_reasoning_effort=env.get("MEMORY_REASONING_EFFORT", "none"),
        # vLLM (Qwen3 等) 直接通过 chat_template_kwargs={"enable_thinking": False} 关思考，
        # 开启后首轮即走该字段，无需先踩一次 reasoning_effort="none" 的 400。
        memory_disable_thinking=_bool(env.get("MEMORY_DISABLE_THINKING"), False),
        memory_json_mode=_bool(env.get("MEMORY_JSON_MODE"), True),
        # 严格 JSON Schema 约束解码（Ollama / vLLM / OpenAI Structured Outputs；不支持时自动退回 json_object）
        memory_json_schema=_bool(env.get("MEMORY_JSON_SCHEMA"), True),
        # 确定性规则自动闭合未完成事件（如「周五面试结束了」/「下周体检取消了」）
        memory_auto_close_loops=_bool(env.get("MEMORY_AUTO_CLOSE_LOOPS"), True),
        memory_extract_assistant=_bool(env.get("MEMORY_EXTRACT_ASSISTANT"), False),
        memory_auto=_bool(env.get("MEMORY_AUTO"), True),
        memory_poll_seconds=_num(env.get("MEMORY_POLL_SECONDS"), 20.0),
        # 前台对话结束后静默多少秒才允许后台 memory / proactive worker 调模型，避免连续聊天时抢 GPU/显存
        background_idle_seconds=max(0.0, float(_num(env.get("BACKGROUND_IDLE_SECONDS"), 15.0))),
        memory_max_attempts=_num(env.get("MEMORY_MAX_ATTEMPTS"), 3),
        memory_batch=_num(env.get("MEMORY_BATCH"), 2),
        memory_inject=_bool(env.get("MEMORY_INJECT"), True),
        # 多角色隔离：开启后未传 X-St-Director-Character 请求头时，自动按首条 system 角色卡哈希隔离
        # 戏内事实 / 事件 / 待办 / 关系状态；开启 MEMORY_SCOPE_STRICT 后连用户事实与偏好也完全按角色隔离。
        memory_scope_by_character=_bool(env.get("MEMORY_SCOPE_BY_CHARACTER"), False),
        memory_scope_strict=_bool(env.get("MEMORY_SCOPE_STRICT"), False),
        memory_inject_max_chars=_num(env.get("MEMORY_INJECT_MAX_CHARS"), 600),
        memory_core_facts=_num(env.get("MEMORY_CORE_FACTS"), 5),
        memory_profile_predicates=env.get("MEMORY_PROFILE_PREDICATES", "职业,城市,年龄,家人,宠物,学历,名字,身份"),
        memory_profile_facts=_num(env.get("MEMORY_PROFILE_FACTS"), 5),
        memory_top_k=_num(env.get("MEMORY_TOP_K"), 5),
        memory_open_loops=_num(env.get("MEMORY_OPEN_LOOPS"), 5),
        # 超过该天数的超期/无期限陈旧待办不再在每轮硬注入【还没完成的事】（0 表示关闭）
        memory_open_loop_max_stale_days=max(0, _num(env.get("MEMORY_OPEN_LOOP_MAX_STALE_DAYS"), 14)),
        memory_half_life_days=_num(env.get("MEMORY_HALF_LIFE_DAYS"), 30.0),
        memory_min_score=_num(env.get("MEMORY_MIN_SCORE"), 0.35),
        memory_weights=_parse_weights(env.get("MEMORY_WEIGHTS"), (0.7, 0.2, 0.1)),
        # RAG 进阶开关（默认关以保持既有基线一致，按需在 .env 开启）
        memory_adaptive_rag=_bool(env.get("MEMORY_ADAPTIVE_RAG"), False),
        memory_contextual_query=_bool(env.get("MEMORY_CONTEXTUAL_QUERY"), False),
        memory_graph_expand=_bool(env.get("MEMORY_GRAPH_EXPAND"), False),
        memory_graph_boost=_num(env.get("MEMORY_GRAPH_BOOST"), 0.25),
        memory_guard_grounding=_bool(env.get("MEMORY_GUARD_GROUNDING"), True),
        # 事实的痕迹检查默认关：会误杀同义词（「母亲」对「我妈」），
        # 实测 P 0.85 -> 0.92 但 R 0.79 -> 0.73，不划算（见 docs/eval.md 的消融）
        memory_guard_grounding_facts=_bool(env.get("MEMORY_GUARD_GROUNDING_FACTS"), False),
        memory_guard_grounding_loops=_bool(env.get("MEMORY_GUARD_GROUNDING_LOOPS"), True),
        memory_guard_example_leak=_bool(env.get("MEMORY_GUARD_EXAMPLE_LEAK"), True),
        memory_guard_speech_act=_bool(env.get("MEMORY_GUARD_SPEECH_ACT"), True),
        memory_guard_subject=_bool(env.get("MEMORY_GUARD_SUBJECT"), True),
        memory_guard_predicate=_bool(env.get("MEMORY_GUARD_PREDICATE"), True),
        memory_guard_due=_bool(env.get("MEMORY_GUARD_DUE"), True),
        memory_guard_object=_bool(env.get("MEMORY_GUARD_OBJECT"), True),
        memory_guard_habit=_bool(env.get("MEMORY_GUARD_HABIT"), True),
        memory_guard_kind_repair=_bool(env.get("MEMORY_GUARD_KIND_REPAIR"), True),
        # 瞬时消费行为（「今天在看柯南」）先降级为 episode 并记候选；重复提及达到该次数后自动晋升为 user_preference（<=0 关闭）
        memory_promote_threshold=_num(env.get("MEMORY_PROMOTE_THRESHOLD"), 2),
        # 后台离线记忆整理 ReAct Agent（默认由 CLI / API 手动触发，绝不阻塞线上对话）
        memory_consolidate_model=env.get("MEMORY_CONSOLIDATE_MODEL") or "",
        memory_consolidate_max_steps=max(1, _num(env.get("MEMORY_CONSOLIDATE_MAX_STEPS"), 8)),
        memory_consolidate_max_actions=max(1, _num(env.get("MEMORY_CONSOLIDATE_MAX_ACTIONS"), 10)),
        memory_consolidate_stale_days=max(1, _num(env.get("MEMORY_CONSOLIDATE_STALE_DAYS"), 14)),
        # 双时态自动演进：开启后单值档案属性（职业/城市/公司等）的新值会自动闭合旧值有效期而非悬置冲突
        memory_bitemporal_auto_evolve=_bool(env.get("MEMORY_BITEMPORAL_AUTO_EVOLVE"), False),
        # Sleep-Time Compute：空闲期自动跑规则整理 + 预编译核心记忆简报（默认用零模型 rule 编译，不抢 GPU）
        sleeptime_enabled=_bool(env.get("SLEEPTIME_ENABLED"), True),
        sleeptime_interval_minutes=max(1.0, float(_num(env.get("SLEEPTIME_INTERVAL_MINUTES"), 30.0))),
        sleeptime_use_llm=_bool(env.get("SLEEPTIME_USE_LLM"), False),
        sleeptime_model=env.get("SLEEPTIME_MODEL") or "",
        # 热路径 0ms 注入预编译记忆简报（按需开启，天然稳定前缀、减少碎片事实列表）
        sleeptime_card_inject=_bool(env.get("SLEEPTIME_CARD_INJECT"), False),
        sleeptime_card_max_chars=max(120, _num(env.get("SLEEPTIME_CARD_MAX_CHARS"), 320)),
        relationship_enabled=_bool(env.get("RELATIONSHIP_ENABLED"), True),
        relationship_inject=_bool(env.get("RELATIONSHIP_INJECT"), True),
        relationship_max_chars=_num(env.get("RELATIONSHIP_MAX_CHARS"), 220),
        proactive_enabled=_bool(env.get("PROACTIVE_ENABLED"), False),
        proactive_poll_seconds=_num(env.get("PROACTIVE_POLL_SECONDS"), 60.0),
        proactive_cooldown_hours=_num(env.get("PROACTIVE_COOLDOWN_HOURS"), 12.0),
        proactive_idle_minutes=_num(env.get("PROACTIVE_IDLE_MINUTES"), 30.0),
        proactive_max_nudges=_num(env.get("PROACTIVE_MAX_NUDGES"), 2),
        proactive_quiet_hours=env.get("PROACTIVE_QUIET_HOURS") or "23-8",
        proactive_draft=_bool(env.get("PROACTIVE_DRAFT"), False),
        proactive_model=env.get("PROACTIVE_MODEL") or "",
        proactive_webhook_url=env.get("PROACTIVE_WEBHOOK_URL") or "",
        proactive_webhook_kind=(env.get("PROACTIVE_WEBHOOK_KIND") or "generic").strip().lower(),
        proactive_webhook_timeout_s=_num(env.get("PROACTIVE_WEBHOOK_TIMEOUT_S"), 10.0),
        proactive_panel_url=env.get("PROACTIVE_PANEL_URL") or "",
        proactive_notify_macos=_bool(env.get("PROACTIVE_NOTIFY_MACOS"), False),
        simulator_model=env.get("SIMULATOR_MODEL") or "",
        # 输出侧审核：默认开（只检测、不改台词）。重试默认关——它会让每轮多一次
        # 上游请求，而本地 Ollama 只有一个 GPU，重试会挤掉用户的下一句话。
        # 意图识别：默认开。规则层零成本，模型兜底只对「倾诉/闲聊/求安慰」三类
        # 判不准时才调，所以每轮的额外开销很小。
        intent_enabled=_bool(env.get("INTENT_ENABLED"), True),
        intent_model=env.get("INTENT_MODEL") or "",
        # 实测 1.7B 兜底是负收益（规则层 38/40 -> 加兜底 37/40，补对 1 条补坏 2 条），
        # 所以**默认关闭**：走规则层，95% + 零延迟 + 零模型调用。
        # 换更强的模型并重录回放确认有正收益之后，再设 INTENT_FALLBACK_ENABLED=true 打开。
        intent_fallback_enabled=_bool(env.get("INTENT_FALLBACK_ENABLED"), False),
        # 向量召回：默认开。模型不可用时自动退回纯字面，检索照常工作。
        embedding_enabled=_bool(env.get("EMBEDDING_ENABLED"), True),
        embedding_model=env.get("EMBEDDING_MODEL") or "bge-m3",
        embedding_base_url=env.get("EMBEDDING_BASE_URL") or "",
        embedding_timeout_s=_num(env.get("EMBEDDING_TIMEOUT_S"), 60.0),
        # 热路径（每轮聊天检索）的查询向量短超时：本地单卡 Ollama 换模或繁忙时快速降级纯字面，
        # 不把用户首字延迟拖到 60 秒；批量补向量仍走 embedding_timeout_s。
        embedding_query_timeout_s=_num(env.get("EMBEDDING_QUERY_TIMEOUT_S"), 3.0),
        # 字面和向量各占多少权重。1.0 = 只有向量，0.0 = 只有字面。
        # 0.3 是实测出来的拐点：召回 0.81 -> 0.905，注入字符只多 13 个。
        embedding_weight=_num(env.get("EMBEDDING_WEIGHT"), 0.3),
        # 事件卡片（episodes）的向量门槛。它们的句式雷同（「用户说X了」），
        # bge-m3 分不清「句式像、内容不像」的，得卡一道。
        embedding_episode_floor=_num(env.get("EMBEDDING_EPISODE_FLOOR"), 0.70),
        # System-1 重排与判别后端（cohere / http / ollama / jev），默认关，不可用时无缝退回第一阶段召回
        rerank_enabled=_bool(env.get("RERANK_ENABLED"), False),
        rerank_backend=(env.get("RERANK_BACKEND") or "cohere").strip().lower(),
        rerank_base_url=env.get("RERANK_BASE_URL") or "",
        rerank_api_key=env.get("RERANK_API_KEY") or "",
        rerank_model=env.get("RERANK_MODEL") or "bge-reranker-v2-m3",
        rerank_timeout_s=_num(env.get("RERANK_TIMEOUT_S"), 2.5),
        rerank_top_n=max(1, _num(env.get("RERANK_TOP_N"), 15)),
        rerank_weight=_num(env.get("RERANK_WEIGHT"), 0.6),
        rerank_min_score=_num(env.get("RERANK_MIN_SCORE"), 0.0),
        # 工具路由：默认开。工具本身由 ST 注册和执行，代理只做分流和审计。
        tool_routing_enabled=_bool(env.get("TOOL_ROUTING_ENABLED"), True),
        output_review_enabled=_bool(env.get("OUTPUT_REVIEW_ENABLED"), True),
        output_retry_enabled=_bool(env.get("OUTPUT_RETRY_ENABLED"), False),
        output_retry_max=max(1, _num(env.get("OUTPUT_RETRY_MAX"), 1)),
        # 多轮自复读检测阈值（0~1，与上一条助手回复的字符 3-gram 相似度达到该值视为 hard 复读；<=0 关闭）
        output_repetition_threshold=max(0.0, min(1.0, _num(env.get("OUTPUT_REPETITION_THRESHOLD"), 0.72))),
        # 空回复自动兜底重试：上游返回空正文且无 tool_calls（如 Qwen3 思考耗尽 max_tokens）时，
        # 自动关思考并抬高 max_tokens 重试一次（默认开启）
        output_empty_retry_enabled=_bool(env.get("OUTPUT_EMPTY_RETRY_ENABLED"), True),
        # 流式首段短缓冲字数：0=完全零延迟透传；>0（如 80）时先缓冲首段做硬出戏/越界/复读检查，
        # 命中且开启 OUTPUT_RETRY_ENABLED 时可在字节发给客户端前无缝重试。
        stream_review_buffer_chars=max(0, _num(env.get("STREAM_REVIEW_BUFFER_CHARS"), 0)),
        # 流式安全闭环兜底：输入侧触发危机/轻生关怀但流式回复未接住时，在 [DONE] 前补发关怀提示 chunk。
        stream_safety_append=_bool(env.get("STREAM_SAFETY_APPEND"), True),
        safety_mode=(env.get("SAFETY_MODE") or "fixed").strip().lower(),
        safety_age_group=(env.get("SAFETY_AGE_GROUP") or "unknown").strip().lower(),
        safety_content_level=(env.get("SAFETY_CONTENT_LEVEL") or "standard").strip().lower(),
        safety_redact=_bool(env.get("SAFETY_REDACT"), True),
        safety_crisis_response=env.get("SAFETY_CRISIS_RESPONSE") or "",
    )
