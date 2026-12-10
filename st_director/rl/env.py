"""抽取器的多步环境：一段会话 = 一条轨迹。

为什么需要「多步」：单轮抽取评估里，「幻觉自强化」是看不见的——角色编造的内容被写进
记忆库、下一轮被注入、角色再用一次，单轮只算一条假阳性。多步环境把它变成可优化的信号：

- **每一步**：一轮对话，动作 = 抽取 JSON，奖励 = `reward.turn_reward`
- **护栏是环境动力学**：被护栏丢掉的条目进不了记忆库，但会被罚（`guard_drop`）
- **episode 末**：按「未落地记忆」罚——记忆里出现了用户没说过、只在助手回复里出现的内容

这样策略要学的不只是「这一轮抽得准」，还有「别把编造的东西写进记忆库」。

会话的来源（都不需要 GPU，也不需要真调模型）：

- `session_from_longhorizon()`：40 轮脚本化场景 + 录好的助手回复（回放文件）
- `sessions_from_eval_cases()`：把评估用例按 N 条一组拼成会话（每轮都有金标准）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..eval.longhorizon import GENERIC_GRAMS, _bigrams
from ..memory.extract import build_messages
from .reward import DEFAULT_GUARDS, DEFAULT_WEIGHTS, RewardWeights, turn_reward

TERMINAL_USER = "（会话结束）"
TERMINAL_INSTRUCTION = (
    "会话已经结束，这一轮没有新的对话内容。"
    '请只输出 {"facts":[],"episodes":[],"open_loops":[]}。'
)

LONGHORIZON_SCENARIO = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "longhorizon_scenario.json"
LONGHORIZON_REPLAY = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "longhorizon_replay.json"


@dataclass
class Turn:
    user: str
    assistant: str = ""
    facts: list[dict] = field(default_factory=list)
    loops: list[dict] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    forbidden_loops: list[str] = field(default_factory=list)
    expect_memory: list[str] = field(default_factory=list)
    probe: str | None = None
    # 收尾轮：不是真的对话轮，只用来把「上一轮的结果 + 轨迹末尾的未落地条目」
    # 送到 analyzer 面前（SEED 的 analyzer 只看 observation / response，看不到 info）。
    terminal: bool = False

    def as_case(self) -> dict:
        return {
            "user": self.user,
            "assistant": self.assistant,
            "facts": self.facts,
            "loops": self.loops,
            "forbidden": self.forbidden,
            "forbidden_loops": self.forbidden_loops,
        }


def session_from_longhorizon(
    *,
    scenario_path: Path | str | None = None,
    replay_path: Path | str | None = None,
    limit: int = 0,
) -> list[Turn]:
    """40 轮脚本化场景 + 回放里的助手回复。

    用回放而不是现场生成回复：环境只考抽取器，回复是固定的外生变量，
    这样奖励可复现（CI 也能跑）。
    """
    scenario = json.loads(Path(scenario_path or LONGHORIZON_SCENARIO).read_text(encoding="utf-8"))
    replay = json.loads(Path(replay_path or LONGHORIZON_REPLAY).read_text(encoding="utf-8"))
    replies = {int(item["index"]): item for item in replay}
    turns: list[Turn] = []
    for index, spec in enumerate(scenario["turns"], start=1):
        if limit and index > limit:
            break
        record = replies.get(index, {})
        turns.append(
            Turn(
                user=spec.get("user", ""),
                assistant=record.get("reply", "") or spec.get("assistant", ""),
                expect_memory=list(spec.get("expect_memory") or []),
                probe=spec.get("probe"),
            )
        )
    return turns


def sessions_from_eval_cases(cases: list[dict], *, group_size: int = 8) -> list[list[Turn]]:
    """把独立的评估用例按组拼成会话。

    这些用例彼此无关，所以拼出来的会话**不能考跨轮一致性**（记忆不会影响后面的轮次），
    它只提供「每轮都有金标准」的多步样本。跨轮信号要用 `session_from_longhorizon`。
    """
    sessions: list[list[Turn]] = []
    for start in range(0, len(cases), group_size):
        chunk = cases[start : start + group_size]
        sessions.append(
            [
                Turn(
                    user=item.get("user", ""),
                    assistant=item.get("assistant", ""),
                    facts=list(item.get("facts") or []),
                    loops=list(item.get("loops") or []),
                    forbidden=list(item.get("forbidden") or []),
                    forbidden_loops=list(item.get("forbidden_loops") or []),
                )
                for item in chunk
            ]
        )
    return sessions


class ExtractionSessionEnv:
    """多步抽取环境。接口对齐 SEED / verl-agent 的 `reset` / `step` 形状。"""

    def __init__(
        self,
        turns: list[Turn],
        *,
        weights: RewardWeights = DEFAULT_WEIGHTS,
        guards: dict | None = None,
        ungrounded_penalty: float = 1.0,
        capture_bonus: float = 0.5,
        include_assistant: bool = False,
        today: str | None = None,
        terminal_turn: bool = False,
    ):
        # 收尾轮是环境自己加的，不改调用方传进来的会话
        self.turns = list(turns)
        if terminal_turn:
            self.turns.append(Turn(user=TERMINAL_USER, terminal=True))
        self.today = today
        self.weights = weights
        self.guards = dict(DEFAULT_GUARDS if guards is None else guards)
        self.ungrounded_penalty = ungrounded_penalty
        self.capture_bonus = capture_bonus
        self.include_assistant = include_assistant
        self.reset()

    # ---------- 生命周期 ----------

    def reset(self) -> dict:
        self.index = 0
        self.memory: list[str] = []  # 写进记忆库的陈述（护栏之后）
        self.history: list[dict] = []
        self.done = False
        return {"observation": self.observation(), "index": 0, "memory": list(self.memory)}

    def observation(self) -> list[dict] | None:
        """给策略的输入：和线上抽取器用的是同一个提示词构造。"""
        if self.index >= len(self.turns):
            return None
        turn = self.turns[self.index]
        if turn.terminal:
            return [{"role": "system", "content": TERMINAL_INSTRUCTION}]
        return build_messages(
            turn.user,
            turn.assistant,
            today=self.today,
            include_assistant=self.include_assistant,
        )

    def step(self, action: str) -> dict:
        """执行一步。action 是策略输出的原始文本（应当是抽取 JSON）。"""
        if self.done:
            raise RuntimeError("episode 已经结束，先 reset()")
        turn = self.turns[self.index]
        if turn.terminal:
            return self._step_terminal(turn, action)
        # 这一轮没有逐轮金标准、但 expect_memory 说该记住点什么 → 不给「空抽取」加分，
        # 否则躺平（什么都不抽）每轮白拿 0.5。真正的召回信号交给 capture。
        has_expect = bool(turn.expect_memory)
        has_gold = bool(turn.facts or turn.loops)
        scored = turn_reward(
            turn.as_case(),
            action,
            weights=self.weights,
            guards=self.guards,
            empty_bonus=not (has_expect and not has_gold),
        )

        # 护栏之后真正写进记忆库的东西
        written = self._apply(action, turn.user)
        self.memory.extend(written)

        capture = self._capture(turn)
        step_reward = scored["reward"] + self.capture_bonus * capture

        self.history.append(
            {
                "index": self.index + 1,
                "user": turn.user,
                "assistant": turn.assistant,
                "action": action,
                "reward": step_reward,
                "parts": scored["parts"],
                "written": written,
                "capture": capture,
                "detail": scored["detail"],
            }
        )
        self.index += 1
        self.done = self.index >= len(self.turns)

        info = {"parts": scored["parts"], "written": written, "capture": capture, "detail": scored["detail"]}
        if self.done:
            ungrounded = self.ungrounded()
            episode_penalty = self.ungrounded_penalty * len(ungrounded)
            step_reward -= episode_penalty
            self.history[-1]["reward"] = step_reward
            info["episode"] = {
                "memory": list(self.memory),
                "ungrounded": ungrounded,
                "ungrounded_penalty": episode_penalty,
                "total_reward": sum(h["reward"] for h in self.history),
            }
        return {
            "observation": None if self.done else self.observation(),
            "reward": step_reward,
            "done": self.done,
            "info": info,
        }

    # ---------- 内部 ----------

    def _step_terminal(self, turn: Turn, action: str) -> dict:
        """收尾轮：不打分、不写记忆库，只把轨迹收尾（未落地罚分照旧落在这一步）。

        策略在这一步输出什么都不会被罚——它存在的唯一目的是让 SEED 的 analyzer
        能看到最后一轮的结果和期末的未落地条目（见 `verl_adapter.build_anchor_text`）。
        """
        self.history.append(
            {
                "index": self.index + 1,
                "user": turn.user,
                "assistant": turn.assistant,
                "action": action,
                "reward": 0.0,
                "parts": {},
                "written": [],
                "capture": 0.0,
                "detail": {},
                "terminal": True,
            }
        )
        self.index += 1
        self.done = self.index >= len(self.turns)
        info: dict = {"parts": {}, "written": [], "capture": 0.0, "detail": {}, "terminal": True}
        step_reward = 0.0
        if self.done:
            ungrounded = self.ungrounded()
            episode_penalty = self.ungrounded_penalty * len(ungrounded)
            step_reward -= episode_penalty
            self.history[-1]["reward"] = step_reward
            info["episode"] = {
                "memory": list(self.memory),
                "ungrounded": ungrounded,
                "ungrounded_penalty": episode_penalty,
                "total_reward": sum(h["reward"] for h in self.history),
            }
        return {
            "observation": None if self.done else self.observation(),
            "reward": step_reward,
            "done": self.done,
            "info": info,
        }

    def _apply(self, action: str, user: str) -> list[str]:
        """把动作过一遍护栏，返回真正写进记忆库的陈述。"""
        from ..memory.extract import ParseError, parse_extraction
        from ..memory.guards import apply_guards

        try:
            facts, _episodes, loops, _warnings = parse_extraction(action)
        except ParseError:
            return []
        kept_facts, kept_loops, _ = apply_guards(facts, loops, user, **self.guards)
        return [str(f.get("statement") or "") for f in kept_facts if f.get("statement")] + [
            str(l.get("intent") or "") for l in kept_loops if l.get("intent")
        ]

    def _capture(self, turn: Turn) -> float:
        """这一轮之后，记忆库里该有的关键词有多少真的在。"""
        keys = [k for k in turn.expect_memory if str(k).strip()]
        if not keys:
            return 0.0
        blob = " ".join(self.memory)
        hit = sum(1 for key in keys if str(key) in blob)
        return hit / len(keys)

    def ungrounded(self) -> list[str]:
        """记忆里哪些条目在用户话里找不到依据、却出现在助手回复里。

        判定逻辑和 `eval/longhorizon.py` 用同一套（`GENERIC_GRAMS` + 二元组），
        避免「评估说没落地、RL 说落地了」。
        """
        user_corpus = " ".join(t.user for t in self.turns)
        assistant_corpus = " ".join(t.assistant for t in self.turns)
        suspect: list[str] = []
        for item in self.memory:
            grams = _bigrams(item) - GENERIC_GRAMS
            if not grams:
                continue
            if any(gram in user_corpus for gram in grams):
                continue
            if any(gram in assistant_corpus for gram in grams):
                suspect.append(item)
        return suspect

    def summary(self) -> dict:
        """整条轨迹的摘要，给 hindsight skill 的分析器当输入。"""
        return {
            "turns": len(self.history),
            "total_reward": sum(h["reward"] for h in self.history),
            "memory": list(self.memory),
            "ungrounded": self.ungrounded() if self.done else [],
            "steps": [
                {
                    "index": h["index"],
                    "user": h["user"],
                    "assistant": h["assistant"],
                    "action": h["action"],
                    "reward": round(h["reward"], 3),
                    "parts": {k: round(v, 3) for k, v in h["parts"].items()},
                    "written": h["written"],
                }
                for h in self.history
            ],
        }


def rollout(policy, turns: list[Turn], **env_kwargs) -> dict:
    """跑一条完整轨迹。`policy` 是 `messages -> 原始文本` 的可调用对象。

    返回 `{"steps": [...], "summary": {...}, "total_reward": float}`，
    可以直接喂给 `skills.build_analysis_input` 或 `export`。
    """
    env = ExtractionSessionEnv(turns, **env_kwargs)
    env.reset()
    while not env.done:
        messages = env.observation()
        action = policy(messages)
        env.step(action)
    summary = env.summary()
    return {"steps": env.history, "summary": summary, "total_reward": summary["total_reward"]}
