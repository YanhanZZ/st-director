// st-director 记忆面板：查看 / 纠正长期记忆，并把用户反馈上报给代理。
//
// 依赖 SillyTavern 的扩展机制（AGPL-3.0，见同目录 LICENSE）。
// 装法：把这个目录复制到 <SillyTavern>/public/scripts/extensions/third-party/st-director/

import { getContext, extension_settings } from '../../../extensions.js';
import { addOneMessage, eventSource, event_types, saveChat, saveSettingsDebounced } from '../../../../script.js';
import { ToolManager } from '../../../tool-calling.js';

const DEFAULT_SETTINGS = {
    enabled: true,
    proxyUrl: 'http://127.0.0.1:8787',
    apiKey: '',
    reportSwipes: true,
    reportEdits: true,
    reportDeletes: true,
    proactivePoll: true,
    proactivePollSeconds: 60,
    autoRefresh: true,
    consolidateMode: 'rule',
};

function settings() {
    if (!extension_settings.st_director) {
        extension_settings.st_director = { ...DEFAULT_SETTINGS };
    }
    return extension_settings.st_director;
}

function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
        if (key === 'class') node.className = value;
        else if (key === 'text') node.textContent = value;
        else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
        else node.setAttribute(key, value);
    }
    for (const child of [].concat(children)) {
        if (child !== null && child !== undefined && child !== false) {
            node.append(child);
        }
    }
    return node;
}

async function api(path, options = {}) {
    const cfg = settings();
    const headers = { 'Content-Type': 'application/json' };
    if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`;
    const charName = (getContext().name2 || '').trim();
    if (charName) headers['X-St-Director-Character'] = encodeURIComponent(charName);
    let response;
    try {
        response = await fetch(`${cfg.proxyUrl.replace(/\/+$/, '')}${path}`, { ...options, headers });
    } catch (error) {
        // fetch 抛异常 = 网络层连不上（代理没起 / 地址错）。打上标记，让调用方能区分
        // 「连不上」和「扩展自己的 bug」。
        throw Object.assign(new Error(`${path}：${error.message}`), { isNetwork: true });
    }
    if (!response.ok) throw new Error(`${path} -> HTTP ${response.status}`);
    return response.json();
}

// ---------- 反馈上报 ----------

// 缓存助手消息编辑/删除前的原始正文，用于通过 sha1 关联到代理日志里的原始 turn_id。
const assistantTextCache = new Map();

function syncAssistantCache() {
    assistantTextCache.clear();
    const chat = getContext().chat || [];
    for (let i = 0; i < chat.length; i += 1) {
        const message = chat[i];
        if (message && !message.is_user && typeof message.mes === 'string') {
            assistantTextCache.set(i, message.mes);
        }
    }
}

function rememberAssistantMessage(messageId) {
    const message = (getContext().chat || [])[messageId];
    if (message && !message.is_user && typeof message.mes === 'string') {
        assistantTextCache.set(messageId, message.mes);
    }
}

async function report(action, messageId, extra = {}) {
    const cfg = settings();
    if (!cfg.enabled) return;
    const chat = getContext().chat || [];
    const message = chat[messageId];
    const fallbackText = message && !message.is_user ? (message.mes || '') : '';
    const payload = {
        action,
        assistant_text: fallbackText,
        source: 'st-extension',
        ...extra,
    };
    try {
        await api('/feedback', { method: 'POST', body: JSON.stringify(payload) });
    } catch (error) {
        console.warn('[st-director] 反馈上报失败：', error);
    }
}

function onSwiped(messageId) {
    if (!settings().reportSwipes) return;
    const message = (getContext().chat || [])[messageId];
    if (!message || message.is_user) return;
    rememberAssistantMessage(messageId);
    report('swipe', messageId, {
        swipe_index: message.swipe_id ?? 0,
        swipe_count: Array.isArray(message.swipes) ? message.swipes.length : 1,
    });
}

function onEdited(messageId) {
    if (!settings().reportEdits) return;
    const message = (getContext().chat || [])[messageId];
    if (!message || message.is_user) return;
    // MESSAGE_EDITED 在编辑完成后触发，message.mes 已经是改后的内容；
    // 优先用缓存的编辑前原文去匹配代理日志里的 response.content。
    const originalText = assistantTextCache.get(messageId) || (message.mes || '');
    rememberAssistantMessage(messageId);
    report('edit', messageId, { assistant_text: originalText });
}

function onDeleted(messageId) {
    if (!settings().reportDeletes) return;
    const originalText = assistantTextCache.get(messageId) || '';
    syncAssistantCache();
    report('delete', messageId, {
        assistant_text: originalText,
        note: `message_id=${messageId}`,
    });
}

// ---------- 工具 ----------
//
// 工具的**注册和执行都在 ST 那边**（ToolManager），代理只做分流：
// 按意图决定这一轮把哪些工具发给模型（st_director/tools.py）。
// 所以这里只管定义工具，参数里带上 x_st_director_always 标记，
// 告诉代理「这个工具在陪伴类意图下也该留着」。

const ALWAYS_MARKER = 'x_st_director_always';

async function registerTools() {
    if (!ToolManager.isToolCallingSupported()) return;

    // 天气：典型的「提问类才需要」的工具。
    // 用户在倾诉时不开放它——否则角色可能跑去查天气，把用户的情绪带跑偏。
    ToolManager.registerFunctionTool({
        name: 'st_get_weather',
        displayName: '查天气',
        description: '查询某个城市的当前天气。用户明确问天气时用。',
        parameters: Object.freeze({
            $schema: 'http://json-schema.org/draft-04/schema#',
            type: 'object',
            properties: {
                city: {
                    type: 'string',
                    description: '城市名，例如「杭州」。不填则用当前对话里提到的城市。',
                },
            },
            required: [],
        }),
        action: async (args) => {
            const city = (args && args.city) || guessCity();
            if (!city) return '没有确定的城市。可以先问用户想查哪里的天气。';
            const url = `https://wttr.in/${encodeURIComponent(city)}?format=j1`;
            try {
                const response = await fetch(url);
                if (!response.ok) {
                    return `查天气失败了（HTTP ${response.status}）。`;
                }
                const data = await response.json();
                const current = data.current_condition && data.current_condition[0];
                if (!current) return '没查到天气。';
                const descEntry =
                    (current.lang_zh && current.lang_zh[0])
                    || (current.weatherDesc && current.weatherDesc[0])
                    || (current.weather_desc && current.weather_desc[0]);
                const desc = (typeof descEntry === 'string' ? descEntry : descEntry && descEntry.value) || '未知';
                const temp = current.temp_C ?? '?';
                const feels = current.FeelsLikeC ?? '?';
                return `${city} 现在 ${desc}，${temp}°C（体感 ${feels}°C）。`;
            } catch (error) {
                return `查天气出错了：${error.message}`;
            }
        },
    });

    // 记住偏好：任何意图下都该留着——用户在倾诉时也可能顺口说「我最近戒咖啡了」。
    ToolManager.registerFunctionTool({
        name: 'st_remember',
        displayName: '记住一件事',
        description: '把用户说的一件事记下来（偏好、习惯、约定）。',
        parameters: Object.freeze({
            $schema: 'http://json-schema.org/draft-04/schema#',
            type: 'object',
            properties: {
                statement: {
                    type: 'string',
                    description: '要记住的事，一句话，例如「用户最近不喝手冲咖啡了」。',
                },
            },
            required: ['statement'],
            [ALWAYS_MARKER]: true,
        }),
        action: async (args) => {
            const statement = args && args.statement;
            if (!statement) return '没说要记住什么。';
            try {
                const cfg = settings();
                const headers = { 'Content-Type': 'application/json' };
                if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`;
                const charName = (getContext().name2 || '').trim();
                if (charName) headers['X-St-Director-Character'] = encodeURIComponent(charName);
                const response = await fetch(`${cfg.proxyUrl.replace(/\/+$/, '')}/memory/facts`, {
                    method: 'POST',
                    headers,
                    body: JSON.stringify({ kind: 'user_preference', statement }),
                });
                if (!response.ok) return `记住失败（HTTP ${response.status}）。`;
                return `记住了：${statement}`;
            } catch (error) {
                return `记住出错了：${error.message}`;
            }
        },
    });
}

function guessCity() {
    // 从当前对话里找用户提过的「住在X」这类线索——没有就问用户。
    const chat = getContext().chat || [];
    for (let i = chat.length - 1; i >= 0; i -= 1) {
        const message = chat[i];
        if (!message || !message.is_user) continue;
        const match = /(?:住在|在)([\u4e00-\u9fff]{2,6})(?:市|区|县)?/.exec(String(message.mes || ''));
        if (match) return match[1];
    }
    return null;
}

// ---------- 面板 ----------

function panelRoot() {
    return document.getElementById('std_panel');
}

function setStatus(text, isError = false) {
    const node = document.getElementById('std_status');
    if (!node) return;
    node.textContent = text;
    node.className = isError ? 'std-error' : 'std-status';
}

async function refresh({ silent = false } = {}) {
    try {
        if (!silent) setStatus('加载中…');
        // 解构的名字必须和下面 Promise.all 的个数一一对应。之前漏了 intents（5 个名字对 6 个请求），
        // renderIntents(intents.intents) 直接 ReferenceError，整个刷新流程抛异常——面板实机验证时抓到的。
        const [stats, diagnosticsPayload, healthPayload, cardPayload, timelinePayload, facts, episodesPayload, loops, conflicts, flagged, intents] = await Promise.all([
            api('/memory/stats'),
            api('/memory/diagnostics?limit=5').catch(() => ({ turns: [] })),
            api('/memory/health').catch(() => ({ health: null })),
            api('/memory/card').catch(() => ({ card: null, cards: [] })),
            api('/memory/timeline?limit=30').catch(() => ({ history: [] })),
            api('/memory/facts?limit=100'),
            api('/memory/episodes?limit=30&include_archived=1').catch(() => ({ episodes: [] })),
            api('/memory/open-loops?status=open'),
            api('/memory/conflicts?limit=20'),
            api('/memory/flagged?limit=20').catch(() => ({ flagged: [] })),
            api('/memory/intents?limit=15').catch(() => ({ intents: [] })),
        ]);
        const extraStat =
            (stats.facts_superseded ? ` · 演进 ${stats.facts_superseded}` : '')
            + (stats.compiled_cards ? ` · 简报 ${stats.compiled_cards}` : '');
        setStatus(
            `事实 ${stats.facts}（已否认 ${stats.facts_retracted}）· 事件 ${stats.episodes} · `
            + `未闭合 ${stats.open_loops_open} · 冲突 ${stats.conflicts_unresolved}${extraStat}`,
        );
        renderDiagnostics(diagnosticsPayload && diagnosticsPayload.turns ? diagnosticsPayload.turns : []);
        renderHealth(healthPayload && healthPayload.health);
        renderCard(cardPayload);
        renderTimeline(timelinePayload);
        renderFacts(facts.facts || []);
        renderEpisodes(episodesPayload.episodes || []);
        renderLoops(loops.open_loops || []);
        renderConflicts(conflicts.conflicts || []);
        renderFlagged(flagged.flagged || []);
        renderIntents(intents.intents || []);
        await refreshProactive();
    } catch (error) {
        if (silent) {
            console.debug('[st-director] 自动刷新跳过：', error && error.message);
            return;
        }
        // 区分「网络连不上」和「扩展自己的 bug」：以前一律报「连不上代理」，
        // 结果上面那个 ReferenceError 被当成了网络问题，排查方向完全跑偏。
        const prefix = error && error.isNetwork ? '连不上代理' : '刷新出错（扩展 bug）';
        setStatus(`${prefix}：${error.message}`, true);
        console.error('[st-director] refresh 出错：', error);
    }
}

// ---------- 本轮实时诊断 ----------

const KIND_LABELS = {
    ooc: '出戏',
    repetition: '复读',
    content: '越界',
    safety_gap: '安全闭环',
};

function fmtDuration(ms) {
    if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return '-';
    const val = Number(ms);
    return val >= 1000 ? `${(val / 1000).toFixed(1)}s` : `${Math.round(val)}ms`;
}

function renderDiagnostics(turns) {
    const box = document.getElementById('std_diagnostics');
    if (!box) return;
    box.replaceChildren();
    if (!Array.isArray(turns) || !turns.length) {
        box.append(el('div', { class: 'std-empty', text: '暂无最近轮次诊断（发一条消息后自动更新）。' }));
        return;
    }

    const latest = turns[0];
    const statusMap = {
        ok: { cls: 'std-health-badge ok', text: '正常' },
        warn: { cls: 'std-health-badge warn', text: '告警' },
        error: { cls: 'std-health-badge err', text: '异常' },
    };
    const st = statusMap[latest.status] || statusMap.ok;

    const header = el('div', { class: 'std-conflict-side' }, [
        el('span', { class: st.cls, text: st.text }),
        el('span', {
            text: `${latest.model || '未知模型'} · ${fmtDuration(latest.duration_ms)}`
                + (latest.intent ? ` · ${latest.intent}` : ''),
        }),
    ]);

    const tags = [];
    if (latest.finish_reason && latest.finish_reason !== 'stop') {
        tags.push(el('span', { class: 'std-conflict-tag', text: `finish:${latest.finish_reason}` }));
    }
    if (latest.empty_reply_retried) {
        tags.push(el('span', {
            class: 'std-conflict-tag',
            text: latest.empty_reply_retry_fixed ? '空回复兜底已恢复' : '空回复兜底未恢复',
        }));
    }
    if (latest.review_retried) {
        const caught = (latest.review_first_kinds || []).map((k) => KIND_LABELS[k] || k).join('/');
        tags.push(el('span', {
            class: 'std-conflict-tag',
            text: `${caught || '审核'}重试${latest.review_retry_fixed ? '已修好' : '仍异常'}`,
        }));
    } else if (latest.review_blocked) {
        const caught = (latest.review_kinds || []).map((k) => KIND_LABELS[k] || k).join('/');
        tags.push(el('span', { class: 'std-conflict-tag', text: `拦截:${caught || 'review'}` }));
    }
    if (latest.safety_appended) {
        tags.push(el('span', { class: 'std-conflict-tag', text: '危机关怀已补发' }));
    }
    if (latest.prefix_cache && latest.prefix_cache.relocated > 0) {
        tags.push(el('span', {
            class: 'std-conflict-tag ok',
            text: `前缀稳定·尾移${latest.prefix_cache.relocated}`,
        }));
    }
    if (latest.context_compress) {
        if (latest.context_compress.epoch_reused === true) {
            tags.push(el('span', { class: 'std-conflict-tag ok', text: 'KV摘要复用' }));
        } else if (latest.context_compress.epoch_reused === false) {
            tags.push(el('span', { class: 'std-conflict-tag', text: '新Epoch压缩' }));
        }
    }
    if (latest.memory && latest.memory.compiled_card) {
        tags.push(el('span', { class: 'std-conflict-tag ok', text: '预编译记忆卡' }));
    }
    if (latest.memory && latest.memory.history > 0) {
        tags.push(el('span', { class: 'std-conflict-tag', text: `双时态回溯+${latest.memory.history}` }));
    }
    if (latest.memory && latest.memory.adaptive_skipped) {
        tags.push(el('span', { class: 'std-conflict-tag', text: '寒暄跳过重检索' }));
    }
    if (latest.memory && latest.memory.contextual_used) {
        tags.push(el('span', { class: 'std-conflict-tag', text: '指代补全' }));
    }
    if (latest.memory && latest.memory.graph_hits > 0) {
        tags.push(el('span', { class: 'std-conflict-tag', text: `1-Hop+${latest.memory.graph_hits}` }));
    }
    if (latest.memory && latest.memory.reranked) {
        tags.push(el('span', { class: 'std-conflict-tag', text: 'Rerank' }));
    }
    if (latest.anti_cliche && latest.anti_cliche.triggered) {
        const isActionSkeleton = Number(latest.anti_cliche.action_similarity || 0) >= 0.42;
        tags.push(el('span', {
            class: 'std-conflict-tag',
            text: isActionSkeleton ? '动作骨架抗套路' : '防套路微调',
        }));
    }
    const embedFallback = Boolean(latest.embedding_fallback || (latest.memory && latest.memory.embedding_fallback));
    if (embedFallback) {
        tags.push(el('span', {
            class: 'std-conflict-tag warn',
            text: '向量降级·纯字面',
            title: latest.embedding_fallback_reason || '向量服务不可用或超时，已自动退回纯字面检索',
        }));
    }

    const lines = [header];
    if (tags.length) {
        lines.push(el('div', { class: 'std-diag-tags' }, tags));
    }

    const detailParts = [`正文 ${Number(latest.content_chars || 0)} 字`];
    if (latest.reasoning_chars > 0) detailParts.push(`思考 ${Number(latest.reasoning_chars)} 字`);
    if (latest.memory) {
        const m = latest.memory;
        const histPart = m.history > 0 ? ` / 历史 ${m.history}` : '';
        detailParts.push(
            `注入 ${m.chars} 字（档案 ${m.core} / 相关 ${m.relevant} / 事件 ${m.episodes} / 待办 ${m.open_loops}${histPart}）`,
        );
    }
    if (latest.prefix_cache && latest.prefix_cache.relocated > 0) {
        detailParts.push(`前缀尾移 ${latest.prefix_cache.relocated_chars} 字`);
    }
    if (latest.context_compress) {
        const cc = latest.context_compress;
        detailParts.push(`前情压缩 ${cc.compressed_messages} 条（省 ${cc.saved_chars} 字）`);
    }
    lines.push(el('div', { class: 'std-item-meta', text: detailParts.join(' · ') }));

    if (embedFallback && latest.embedding_fallback_reason) {
        lines.push(el('div', {
            class: 'std-warn-note',
            text: `向量退回字面：${latest.embedding_fallback_reason}`,
        }));
    }

    if (latest.error) {
        lines.push(el('div', { class: 'std-error', text: `错误：${latest.error}` }));
    }

    if (turns.length > 1) {
        const recentRow = turns.slice(1, 4).map((t) => {
            const flag = t.status === 'error' ? '✕' : (t.status === 'warn' ? '!' : '✓');
            return `${flag} ${String(t.ts || '').slice(11, 16)} ${fmtDuration(t.duration_ms)}`;
        }).join('  |  ');
        lines.push(el('div', { class: 'std-item-meta', text: `更早：${recentRow}` }));
    }

    box.append(el('div', { class: 'std-item' }, lines));
}

// ---------- 记忆健康与离线整理 ----------

let lastConsolidateReport = null;
let consolidateBusy = false;

function currentConsolidateMode() {
    const select = document.getElementById('std_consolidate_mode');
    const raw = (select && select.value) || settings().consolidateMode || 'rule';
    return ['rule', 'hybrid', 'react'].includes(raw) ? raw : 'rule';
}

function renderConsolidateReport(report) {
    const box = document.getElementById('std_consolidate_result');
    if (!box) return;
    box.replaceChildren();
    if (!report) return;

    const actions = Array.isArray(report.actions) ? report.actions : [];
    const warnings = Array.isArray(report.warnings) ? report.warnings : [];
    const modeLabel = { rule: '规则', hybrid: '混合', react: 'ReAct' }[report.mode] || report.mode || '';
    const header = el('div', { class: 'std-conflict-side' }, [
        el('span', {
            class: report.dry_run ? 'std-health-badge warn' : 'std-health-badge ok',
            text: report.dry_run ? '预演' : '已执行',
        }),
        el('span', {
            class: 'std-item-meta',
            text: `${modeLabel} · ${report.stopped_reason || 'finished'} · ${actions.length} 项动作`,
        }),
    ]);

    const card = el('div', { class: 'std-consolidate-result' }, [
        header,
        report.summary ? el('div', { text: report.summary }) : null,
    ]);

    if (actions.length) {
        const list = el('div', { class: 'std-consolidate-actions' });
        for (const act of actions.slice(0, 10)) {
            const tag = act.dry_run ? '计划' : (act.applied ? '已执行' : '跳过');
            const canUndo =
                !act.dry_run
                && act.applied
                && !act.undone
                && act.target_id !== null
                && act.target_id !== undefined
                && (
                    act.kind === 'retract_duplicate'
                    || act.kind === 'retract_noise_fact'
                    || act.kind === 'archive_duplicate_episode'
                    || act.kind === 'archive_noise_episode'
                );
            const undoBtn = canUndo
                ? el('button', {
                    class: 'menu_button',
                    text: '撤销',
                    onclick: async () => {
                        try {
                            if (act.kind === 'retract_duplicate' || act.kind === 'retract_noise_fact') {
                                await api(`/memory/facts/${act.target_id}/restore`, {
                                    method: 'POST',
                                    body: JSON.stringify({ note: '用户在整理报告中撤销' }),
                                });
                            } else {
                                await api(`/memory/episodes/${act.target_id}/restore`, {
                                    method: 'POST',
                                    body: JSON.stringify({ note: '用户在整理报告中撤销' }),
                                });
                            }
                            act.undone = true;
                            await refresh();
                        } catch (error) {
                            setStatus(`撤销失败：${error.message}`, true);
                        }
                    },
                })
                : null;
            list.append(
                el('div', { class: 'std-conflict-side' }, [
                    el('span', { class: 'std-conflict-tag', text: act.undone ? '已撤销' : tag }),
                    el('span', { text: act.detail || act.kind || '' }),
                    undoBtn,
                ]),
            );
        }
        card.append(list);
    }

    if (warnings.length) {
        card.append(el('div', { class: 'std-error', text: `提示：${warnings.slice(0, 3).join('；')}` }));
    }

    if (report.dry_run && actions.length > 0) {
        card.append(
            el('div', { class: 'std-item-actions' }, [
                el('button', {
                    class: 'menu_button',
                    text: '应用以上整理',
                    onclick: () => runConsolidate({ dryRun: false, mode: report.mode }),
                }),
            ]),
        );
    }

    box.append(card);
}

async function runConsolidate({ dryRun = true, mode = '' } = {}) {
    if (consolidateBusy) return;
    consolidateBusy = true;
    const chosenMode = mode || currentConsolidateMode();
    const previewBtn = document.getElementById('std_consolidate_preview');
    const applyBtn = document.getElementById('std_consolidate_apply');
    if (previewBtn) previewBtn.disabled = true;
    if (applyBtn) applyBtn.disabled = true;

    try {
        setStatus(dryRun ? `正在预演整理（${chosenMode}）…` : `正在执行整理（${chosenMode}）…`);
        const report = await api('/memory/consolidate', {
            method: 'POST',
            body: JSON.stringify({ mode: chosenMode, dry_run: dryRun }),
        });
        lastConsolidateReport = report;
        renderConsolidateReport(report);
        if (dryRun) {
            setStatus(`预演完成：计划 ${report.actions_count ?? (report.actions || []).length} 项动作（未改库）`);
        } else {
            await refresh();
        }
    } catch (error) {
        const prefix = error && error.isNetwork ? '连不上代理' : '整理失败';
        setStatus(`${prefix}：${error.message}`, true);
        console.error('[st-director] consolidate 出错：', error);
    } finally {
        consolidateBusy = false;
        if (previewBtn) previewBtn.disabled = false;
        if (applyBtn) applyBtn.disabled = false;
    }
}

function renderHealth(health) {
    const box = document.getElementById('std_health');
    if (!box) return;
    box.replaceChildren();

    const cfg = settings();
    const modeSelect = el('select', { id: 'std_consolidate_mode', class: 'std-select' }, [
        el('option', { value: 'rule', text: '规则快速整理（零模型）' }),
        el('option', { value: 'hybrid', text: '混合整理（规则 + ReAct）' }),
        el('option', { value: 'react', text: '纯 ReAct 深度整理' }),
    ]);
    modeSelect.value = ['rule', 'hybrid', 'react'].includes(cfg.consolidateMode) ? cfg.consolidateMode : 'rule';
    modeSelect.addEventListener('change', () => {
        cfg.consolidateMode = modeSelect.value;
        saveSettingsDebounced();
    });

    const controls = el('div', { class: 'std-item-actions' }, [
        modeSelect,
        el('button', {
            id: 'std_consolidate_preview',
            class: 'menu_button',
            text: '预演检查',
            onclick: () => runConsolidate({ dryRun: true }),
        }),
        el('button', {
            id: 'std_consolidate_apply',
            class: 'menu_button',
            text: '一键整理',
            onclick: () => runConsolidate({ dryRun: false }),
        }),
    ]);

    if (!health) {
        box.append(
            el('div', { class: 'std-item' }, [
                el('div', { class: 'std-empty', text: '点「刷新」查看记忆健康度，或直接点下方整理。' }),
                controls,
                el('div', { id: 'std_consolidate_result' }),
            ]),
        );
        renderConsolidateReport(lastConsolidateReport);
        return;
    }

    const dups = Number(health.duplicate_pairs || 0);
    const dupEps = Number(health.duplicate_episodes || 0);
    const stale = Number(health.stale_loops || 0);
    const conflicts = Number(health.unresolved_conflicts || 0);
    const issues = dups + dupEps + stale + conflicts;

    const badge = el('span', {
        class: issues === 0 ? 'std-health-badge ok' : 'std-health-badge warn',
        text: issues === 0 ? '健康' : `待整理 ${issues} 项`,
    });

    const metaText =
        `重复事实 ${dups} · 重复事件 ${dupEps} · 待清理待办 ${stale}`
        + `（已完成 ${Number(health.episode_completed_loops || 0)} / 超期 ${Number(health.overdue_loops || 0)}）`
        + ` · 未决冲突 ${conflicts} · 事件 ${Number(health.episodes || 0)}`;

    box.append(
        el('div', { class: 'std-item' }, [
            el('div', { class: 'std-conflict-side' }, [
                badge,
                el('span', {
                    text: issues === 0 ? '记忆库干净，暂无重复或滞留待办' : '建议先「预演检查」再「一键整理」',
                }),
            ]),
            el('div', { class: 'std-item-meta', text: metaText }),
            controls,
            el('div', { id: 'std_consolidate_result' }),
        ]),
    );
    renderConsolidateReport(lastConsolidateReport);
}

// ---------- Sleep-Time 核心记忆简报 ----------

let sleeptimeBusy = false;

async function runSleeptime({ useLlm = false, runConsolidateRule = false } = {}) {
    if (sleeptimeBusy) return;
    sleeptimeBusy = true;
    const ruleBtn = document.getElementById('std_sleeptime_rule');
    const llmBtn = document.getElementById('std_sleeptime_llm');
    if (ruleBtn) ruleBtn.disabled = true;
    if (llmBtn) llmBtn.disabled = true;

    try {
        setStatus(useLlm ? '正在执行 Sleep-Time 清理与模型反思编译…' : '正在快速预编译核心记忆简报…');
        const result = await api('/memory/sleeptime', {
            method: 'POST',
            body: JSON.stringify({
                use_llm: Boolean(useLlm),
                force: true,
                run_consolidate: Boolean(runConsolidateRule),
            }),
        });
        setStatus(
            `Sleep-Time 完成：更新简报 ${Number(result.cards_updated || 0)} 份`
            + (result.consolidated_actions ? ` · 规则清理 ${result.consolidated_actions} 项` : ''),
        );
        await refresh();
    } catch (error) {
        const prefix = error && error.isNetwork ? '连不上代理' : '预编译失败';
        setStatus(`${prefix}：${error.message}`, true);
        console.error('[st-director] sleeptime 出错：', error);
    } finally {
        sleeptimeBusy = false;
        if (ruleBtn) ruleBtn.disabled = false;
        if (llmBtn) llmBtn.disabled = false;
    }
}

function renderCard(payload) {
    const box = document.getElementById('std_card');
    if (!box) return;
    box.replaceChildren();

    const controls = el('div', { class: 'std-item-actions' }, [
        el('button', {
            id: 'std_sleeptime_rule',
            class: 'menu_button',
            text: '快速编译（零模型）',
            onclick: () => runSleeptime({ useLlm: false, runConsolidateRule: false }),
        }),
        el('button', {
            id: 'std_sleeptime_llm',
            class: 'menu_button',
            text: '清理并反思编译',
            onclick: () => runSleeptime({ useLlm: true, runConsolidateRule: true }),
        }),
    ]);

    const card = payload && payload.card;
    const fallbackList = (payload && Array.isArray(payload.cards)) ? payload.cards : [];
    const shown = card || fallbackList[0] || null;
    if (!shown || !shown.card_text) {
        box.append(
            el('div', { class: 'std-item' }, [
                el('div', { class: 'std-empty', text: '尚未编译核心记忆简报。点下方按钮立即生成，或等待空闲后台自动更新。' }),
                controls,
            ]),
        );
        return;
    }

    const modeLabels = { rule: '规则编译', llm: '模型反思', rule_fallback: '规则兜底' };
    const badgeText = modeLabels[shown.mode] || shown.mode || '已编译';
    const updated = String(shown.updated_at || '').slice(0, 16).replace('T', ' ');
    const meta =
        `角色 ${shown.scope || 'default'} · ${String(shown.card_text).length} 字`
        + ` · 事实 ${Number(shown.facts_count || 0)} / 事件 ${Number(shown.episodes_count || 0)} / 待办 ${Number(shown.loops_count || 0)}`
        + (updated ? ` · ${updated}` : '');

    box.append(
        el('div', { class: 'std-item' }, [
            el('div', { class: 'std-conflict-side' }, [
                el('span', { class: 'std-health-badge ok', text: badgeText }),
                el('span', { class: 'std-item-meta', text: meta }),
            ]),
            el('div', { class: 'std-card-text', text: shown.card_text }),
            controls,
        ]),
    );
}

// ---------- 双时态历史演进时间线 ----------

async function loadTimelineSnapshot(asOf = '') {
    try {
        const trimmed = String(asOf || '').trim();
        const query = trimmed
            ? `/memory/timeline?as_of=${encodeURIComponent(trimmed)}`
            : '/memory/timeline?limit=30';
        const data = await api(query);
        renderTimeline(data, { asOf: trimmed });
    } catch (error) {
        setStatus(`读取时间线失败：${error.message}`, true);
    }
}

function renderTimeline(payload, { asOf = '' } = {}) {
    const box = document.getElementById('std_timeline');
    if (!box) return;
    box.replaceChildren();

    const dateInput = el('input', {
        type: 'text',
        id: 'std_timeline_asof',
        value: asOf || (payload && payload.as_of) || '',
        placeholder: '按日期查快照，如 2026-06-01',
    });
    const filterRow = el('div', { class: 'std-row' }, [
        dateInput,
        el('button', {
            class: 'menu_button',
            text: '查快照',
            onclick: () => loadTimelineSnapshot(dateInput.value),
        }),
        el('button', {
            class: 'menu_button',
            text: '全部',
            onclick: () => loadTimelineSnapshot(''),
        }),
    ]);

    const activeAsOf = asOf || (payload && payload.as_of) || '';
    const rows = activeAsOf
        ? ((payload && Array.isArray(payload.facts)) ? payload.facts : [])
        : ((payload && Array.isArray(payload.history)) ? payload.history : []);

    if (!rows.length) {
        box.append(
            el('div', { class: 'std-item' }, [
                filterRow,
                el('div', {
                    class: 'std-empty',
                    text: activeAsOf ? `在 ${activeAsOf} 这一时间点没有有效事实记录。` : '暂无事实演进时间线记录。',
                }),
            ]),
        );
        return;
    }

    const evolvedCount = rows.filter((r) => r && r.superseded_by !== null && r.superseded_by !== undefined).length;
    const summaryText = activeAsOf
        ? `快照 @ ${activeAsOf}：共 ${rows.length} 条有效事实`
        : `共 ${rows.length} 条时间线记录（含 ${evolvedCount} 条历史演进）`;

    const list = el('div', { class: 'std-consolidate-actions' });
    for (const row of rows.slice(0, 30)) {
        const vf = String(row.valid_from || row.turn_ts || '').slice(0, 10) || '?';
        const isSuperseded = row.superseded_by !== null && row.superseded_by !== undefined;
        const vu = isSuperseded ? (String(row.valid_until || '').slice(0, 10) || '?') : '至今';
        const tail = (isSuperseded && row.superseded_statement)
            ? ` → 现为：${row.superseded_statement}`
            : '';
        list.append(
            el('div', { class: 'std-conflict-side' }, [
                el('span', {
                    class: isSuperseded ? 'std-conflict-tag warn' : 'std-conflict-tag ok',
                    text: isSuperseded ? '历史' : '有效',
                }),
                el('span', {
                    text: `[${vf} ~ ${vu}] ${row.statement || ''}${tail}`,
                }),
            ]),
        );
    }

    const details = el('details', { class: 'std-timeline-details' }, [
        el('summary', { class: 'std-item-meta', text: summaryText }),
        list,
    ]);
    if (activeAsOf || evolvedCount > 0) {
        details.open = true;
    }

    box.append(el('div', { class: 'std-item' }, [filterRow, details]));
}

function renderFacts(facts) {
    const box = document.getElementById('std_facts');
    if (!box) return;
    box.replaceChildren();
    if (!facts.length) {
        box.append(el('div', { class: 'std-empty', text: '还没有记忆。聊几句后 worker 会自动抽取。' }));
        return;
    }
    for (const fact of facts) {
        const retracted = fact.status === 'retracted';
        const item = el('div', { class: retracted ? 'std-item retracted' : 'std-item' }, [
            el('div', { text: fact.statement }),
            el('div', {
                class: 'std-item-meta',
                text: `${fact.kind} · 置信度 ${Number(fact.confidence).toFixed(2)} · ${String(fact.turn_ts).slice(0, 16).replace('T', ' ')}`,
            }),
        ]);
        if (!retracted) {
            item.append(
                el('div', { class: 'std-item-actions' }, [
                    el('button', {
                        class: 'menu_button',
                        text: '改',
                        onclick: async () => {
                            const next = prompt('改成什么？', fact.statement);
                            if (!next) return;
                            await api(`/memory/facts/${fact.id}/edit`, {
                                method: 'POST',
                                body: JSON.stringify({ statement: next }),
                            });
                            refresh();
                        },
                    }),
                    el('button', {
                        class: 'menu_button',
                        text: '这不是真的',
                        onclick: async () => {
                            await api(`/memory/facts/${fact.id}/retract`, {
                                method: 'POST',
                                body: JSON.stringify({ note: '用户在面板里否认' }),
                            });
                            refresh();
                        },
                    }),
                ]),
            );
        } else {
            item.append(
                el('div', { class: 'std-item-actions' }, [
                    el('button', {
                        class: 'menu_button',
                        text: '恢复',
                        onclick: async () => {
                            await api(`/memory/facts/${fact.id}/restore`, {
                                method: 'POST',
                                body: JSON.stringify({ note: '用户在面板里恢复' }),
                            });
                            refresh();
                        },
                    }),
                ]),
            );
        }
        box.append(item);
    }
}

function renderEpisodes(episodes) {
    const box = document.getElementById('std_episodes');
    if (!box) return;
    box.replaceChildren();
    if (!episodes.length) {
        box.append(el('div', { class: 'std-empty', text: '还没有事件卡片。' }));
        return;
    }
    for (const ep of episodes) {
        const archived = ep.status === 'archived';
        const val = Number(ep.valence || 0);
        const valText = val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
        const meta = `情绪 ${valText} · ${String(ep.turn_ts || '').slice(0, 16).replace('T', ' ')}`
            + (ep.note ? ` · ${ep.note}` : '');
        const item = el('div', { class: archived ? 'std-item retracted' : 'std-item' }, [
            el('div', { text: ep.summary || '' }),
            el('div', { class: 'std-item-meta', text: meta }),
            el('div', { class: 'std-item-actions' }, [
                archived
                    ? el('button', {
                        class: 'menu_button',
                        text: '恢复',
                        onclick: async () => {
                            await api(`/memory/episodes/${ep.id}/restore`, {
                                method: 'POST',
                                body: JSON.stringify({ note: '用户在面板里恢复' }),
                            });
                            refresh();
                        },
                    })
                    : el('button', {
                        class: 'menu_button',
                        text: '归档',
                        onclick: async () => {
                            await api(`/memory/episodes/${ep.id}/archive`, {
                                method: 'POST',
                                body: JSON.stringify({ note: '用户在面板里归档' }),
                            });
                            refresh();
                        },
                    }),
            ]),
        ]);
        box.append(item);
    }
}

function renderLoops(loops) {
    const box = document.getElementById('std_loops');
    if (!box) return;
    box.replaceChildren();
    if (!loops.length) {
        box.append(el('div', { class: 'std-empty', text: '没有待跟进的事。' }));
        return;
    }
    for (const loop of loops) {
        box.append(
            el('div', { class: 'std-item' }, [
                el('div', { text: `${loop.subject}：${loop.intent}` }),
                el('div', { class: 'std-item-meta', text: loop.due ? `日期 ${loop.due}` : '没有具体日期' }),
                el('div', { class: 'std-item-actions' }, [
                    el('button', {
                        class: 'menu_button',
                        text: '已完成',
                        onclick: async () => {
                            await api(`/memory/open-loops/${loop.id}/close`, {
                                method: 'POST',
                                body: JSON.stringify({ status: 'done' }),
                            });
                            refresh();
                        },
                    }),
                    el('button', {
                        class: 'menu_button',
                        text: '不用管了',
                        onclick: async () => {
                            await api(`/memory/open-loops/${loop.id}/close`, {
                                method: 'POST',
                                body: JSON.stringify({ status: 'dropped' }),
                            });
                            refresh();
                        },
                    }),
                ]),
            ]),
        );
    }
}

// 裁决一条冲突。decision 决定两边事实的去留：
//   trust_a / trust_b —— 采信其中一条，另一条撤回
//   keep_both         —— 两条都留（这个属性本来就允许多个值）
//   drop_both         —— 两条都撤回
async function adjudicate(conflict, decision, note = '') {
    const cfg = settings();
    const headers = { 'Content-Type': 'application/json' };
    if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`;
    const charName = (getContext().name2 || '').trim();
    if (charName) headers['X-St-Director-Character'] = encodeURIComponent(charName);
    const response = await fetch(`${cfg.proxyUrl.replace(/\/+$/, '')}/memory/conflicts/${conflict.id}/resolve`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ decision, note }),
    });
    if (!response.ok) throw new Error(`裁决失败：HTTP ${response.status}`);
    return response.json();
}

function renderConflicts(conflicts) {
    const box = document.getElementById('std_conflicts');
    if (!box) return;
    box.replaceChildren();
    if (!conflicts.length) {
        box.append(el('div', { class: 'std-empty', text: '没有待裁决的冲突。' }));
        return;
    }
    for (const conflict of conflicts) {
        // A/B 只是数据库里的两个 id，不代表新旧。面板按时间排：新的那条标「较新」，
        // 免得用户面对两个字母猜哪个是后来的。
        const newer = conflict.a_newer ? 'a' : 'b';
        const older = newer === 'a' ? 'b' : 'a';
        const stmt = (side) => (side === 'a' ? conflict.a_statement : conflict.b_statement);
        const ts = (side) => String(side === 'a' ? conflict.a_ts : conflict.b_ts).slice(0, 16).replace('T', ' ');

        const line = (side) => el('div', { class: 'std-conflict-side' }, [
            el('span', { class: 'std-conflict-tag', text: side === newer ? '较新' : '较旧' }),
            el('span', { text: stmt(side) }),
            el('span', { class: 'std-item-meta', text: ts(side) }),
        ]);

        const pick = async (decision) => {
            try {
                await adjudicate(conflict, decision);
                refresh();
            } catch (error) {
                setStatus(error.message, true);
            }
        };

        const item = el('div', { class: 'std-item' }, [
            el('div', { class: 'std-item-meta', text: conflict.reason || '两条记忆互相矛盾' }),
            line('a'),
            line('b'),
            el('div', { class: 'std-item-actions' }, [
                el('button', {
                    class: 'menu_button',
                    text: `采信较新的（${stmt(newer).slice(0, 8)}）`,
                    onclick: () => pick(newer === 'a' ? 'trust_a' : 'trust_b'),
                }),
                el('button', {
                    class: 'menu_button',
                    text: `采信较旧的（${stmt(older).slice(0, 8)}）`,
                    onclick: () => pick(newer === 'a' ? 'trust_b' : 'trust_a'),
                }),
                el('button', {
                    class: 'menu_button',
                    text: '两条都留',
                    onclick: () => pick('keep_both'),
                }),
                el('button', {
                    class: 'menu_button',
                    text: '两条都不对',
                    onclick: () => pick('drop_both'),
                }),
            ]),
        ]);
        box.append(item);
    }
}

// 最近几轮的意图判定。用于确认分流对不对——判错了用户能一眼看出来。
function renderIntents(items) {
    const box = document.getElementById('std_intents');
    if (!box) return;
    box.replaceChildren();
    if (!items.length) {
        box.append(el('div', { class: 'std-empty', text: '还没有记录到意图判定。' }));
        return;
    }
    const sourceName = { rule: '规则', model: '模型', default: '降级' };
    for (const item of items) {
        box.append(
            el('div', { class: 'std-item' }, [
                el('div', { class: 'std-conflict-side' }, [
                    el('span', { class: 'std-conflict-tag', text: item.intent || '?' }),
                    el('span', { text: item.user_text || '' }),
                ]),
                el('div', {
                    class: 'std-item-meta',
                    text: `${sourceName[item.source] || item.source || ''} · ${String(item.ts || '').slice(11, 16)}`,
                }),
            ]),
        );
    }
}

// 被输出侧审核标记过的回复。出戏 / 复读 / 内容越界 / 安全闭环没闭上都会落在这里。
function renderFlagged(items) {
    const box = document.getElementById('std_flagged');
    if (!box) return;
    box.replaceChildren();
    if (!items.length) {
        box.append(el('div', { class: 'std-empty', text: '没有被标记的回复。' }));
        return;
    }
    for (const item of items) {
        const rawKinds = (item.kinds && item.kinds.length)
            ? item.kinds
            : Array.from(new Set((item.first_findings || []).map((f) => f && f.kind).filter(Boolean)));
        const tags = rawKinds.map((kind) =>
            el('span', { class: 'std-conflict-tag', text: KIND_LABELS[kind] || kind }),
        );
        const meta = [];
        if (item.retried) {
            meta.push(item.retry_fixed ? '重试后已修好' : '重试后仍有问题');
        }
        if (item.hard) meta.push(`${item.hard} 条严重`);
        if (item.ts) meta.push(String(item.ts).slice(0, 16).replace('T', ' '));

        box.append(
            el('div', { class: 'std-item' }, [
                tags.length ? el('div', { class: 'std-conflict-side' }, tags) : null,
                el('div', { text: item.reply || '（无正文）' }),
                el('div', { class: 'std-item-meta', text: meta.join(' · ') }),
            ]),
        );
    }
}

// ---------- 主动消息 ----------

async function ackProactive(id, action, note = '') {
    await api('/proactive/ack', { method: 'POST', body: JSON.stringify({ id, action, note }) });
    refreshProactive();
}

async function speakProactive(message) {
    // 台词由代理按最近一次轨迹里的角色设定拟稿（Director 只决定「该说什么」，
    // 角色自己开口）；拟好之后插进当前聊天并落盘。
    const context = getContext();
    let draft = message.draft || '';
    try {
        const result = await api('/proactive/draft', { method: 'POST', body: JSON.stringify({ id: message.id }) });
        draft = result.draft || draft;
    } catch (error) {
        console.warn('[st-director] 拟稿失败，用已有草稿：', error);
    }
    if (!draft) {
        setStatus('代理没给出草稿，试试「稍后」或手动问一句', true);
        return;
    }
    try {
        addOneMessage({
            name: context.name2 || 'Assistant',
            is_user: false,
            mes: draft,
            extra: { st_director_proactive: message.id },
        });
        await saveChat();
        await ackProactive(message.id, 'sent', '扩展插入到聊天');
    } catch (error) {
        // 插不进聊天（ST 版本差异）就退化成「复制到剪贴板」，别让用户卡在这里
        console.warn('[st-director] 插入聊天失败：', error);
        try {
            await navigator.clipboard.writeText(draft);
            setStatus('插不进聊天，已把草稿复制到剪贴板：' + draft);
        } catch {
            setStatus('草稿：' + draft);
        }
    }
}

async function triggerProactivePlan(force = false) {
    try {
        setStatus(force ? '正在强制检查到点提醒…' : '正在检查到点提醒…');
        const result = await api('/proactive/plan', {
            method: 'POST',
            body: JSON.stringify({ force: Boolean(force) }),
        });
        const created = Array.isArray(result.created) ? result.created.length : 0;
        if (created > 0) {
            setStatus(`已排入 ${created} 条到点主动消息`);
        } else {
            setStatus(`主动检查：${result.reason || '暂无可触发的到点待办'}`);
        }
        await refreshProactive();
    } catch (error) {
        setStatus(`检查主动提醒失败：${error.message}`, true);
    }
}

function renderProactive(messages) {
    const box = document.getElementById('std_proactive');
    if (!box) return;
    box.replaceChildren();
    box.append(
        el('div', { class: 'std-item-actions' }, [
            el('button', {
                class: 'menu_button',
                text: '检查到点提醒',
                onclick: () => triggerProactivePlan(false),
            }),
            el('button', {
                class: 'menu_button',
                text: '立即触发（忽略冷却）',
                onclick: () => triggerProactivePlan(true),
            }),
        ]),
    );
    if (!messages.length) {
        box.append(el('div', { class: 'std-empty', text: '没有待发的主动消息。' }));
        return;
    }
    for (const message of messages) {
        box.append(
            el('div', { class: 'std-item' }, [
                el('div', { text: message.intent }),
                el('div', {
                    class: 'std-item-meta',
                    text: `${message.scope && message.scope !== 'default' ? '角色 ' + message.scope + ' · ' : ''}${message.due ? '日期 ' + message.due + ' · ' : ''}${message.kind}`,
                }),
                el('div', { class: 'std-item-meta', text: message.directive }),
                message.draft ? el('div', { class: 'std-draft', text: '草稿：' + message.draft }) : null,
                el('div', { class: 'std-item-actions' }, [
                    el('button', {
                        class: 'menu_button',
                        text: '让角色现在说',
                        onclick: () => speakProactive(message),
                    }),
                    el('button', {
                        class: 'menu_button',
                        text: '稍后',
                        onclick: () => ackProactive(message.id, 'snoozed', '用户点了稍后'),
                    }),
                    el('button', {
                        class: 'menu_button',
                        text: '忽略',
                        onclick: () => ackProactive(message.id, 'dismissed', '用户忽略'),
                    }),
                ]),
            ]),
        );
    }
}

async function refreshProactive() {
    const box = document.getElementById('std_proactive');
    if (!box) return;
    try {
        const result = await api('/proactive/pending');
        renderProactive(result.messages || []);
    } catch (error) {
        // 轮询失败不弹窗：代理可能没开，安静降级
        console.debug('[st-director] 主动消息轮询失败：', error.message);
    }
}

function buildPanel() {
    const cfg = settings();
    const root = el('div', { class: 'std-panel' });

    root.append(
        el('div', { class: 'std-row' }, [
            el('input', { type: 'text', id: 'std_proxy_url', value: cfg.proxyUrl, placeholder: '代理地址' }),
            el('button', {
                class: 'menu_button',
                text: '保存',
                onclick: () => {
                    cfg.proxyUrl = document.getElementById('std_proxy_url').value.trim() || DEFAULT_SETTINGS.proxyUrl;
                    cfg.apiKey = document.getElementById('std_api_key').value.trim();
                    saveSettingsDebounced();
                    refresh();
                },
            }),
            el('button', { class: 'menu_button', text: '刷新', onclick: () => refresh() }),
        ]),
        el('div', { class: 'std-row' }, [
            el('input', {
                type: 'password',
                id: 'std_api_key',
                value: cfg.apiKey,
                placeholder: 'API Key（PROXY_API_KEY 留空则不用填）',
            }),
        ]),
        el('div', { id: 'std_status', class: 'std-status', text: '点「刷新」加载记忆' }),
    );

    for (const [id, title] of [
        ['std_diagnostics', '本轮实时诊断'],
        ['std_health', '记忆健康与离线整理'],
        ['std_card', '核心记忆简报（Sleep-Time）'],
        ['std_intents', '最近的意图判定'],
        ['std_flagged', '被标记的回复（出戏 / 复读 / 越界）'],
        ['std_proactive', '主动消息（到点的事）'],
        ['std_loops', '还没完成的事'],
        ['std_facts', '长期记忆'],
        ['std_timeline', '历史演进时间线（Bi-Temporal）'],
        ['std_episodes', '近期事件（episodes）'],
        ['std_conflicts', '待裁决的冲突'],
    ]) {
        root.append(el('div', { class: 'std-section-title', text: title }), el('div', { id }));
    }

    for (const [key, label] of [
        ['autoRefresh', '打开/切换角色时自动刷新面板'],
        ['reportSwipes', '上报重答（swipe）'],
        ['reportEdits', '上报编辑'],
        ['reportDeletes', '上报删除'],
        ['proactivePoll', '轮询主动消息（每分钟）'],
    ]) {
        const box = el('label', { class: 'std-row' });
        const input = el('input', { type: 'checkbox' });
        input.checked = Boolean(cfg[key]);
        input.addEventListener('change', () => {
            cfg[key] = input.checked;
            saveSettingsDebounced();
        });
        box.append(input, el('span', { text: label }));
        root.append(box);
    }

    return root;
}

export async function init() {
    try {
        await registerTools();
    } catch (error) {
        console.warn('[st-director] 工具注册失败：', error);
    }

    const container = document.getElementById('extensions_settings');
    if (container && !panelRoot()) {
        const wrapper = el('div', { id: 'std_panel' });
        wrapper.append(buildPanel());
        container.append(wrapper);
        renderHealth(null);
        renderCard(null);
        renderTimeline(null);
    }

    syncAssistantCache();
    if (event_types.CHAT_CHANGED) {
        eventSource.on(event_types.CHAT_CHANGED, () => {
            syncAssistantCache();
            if (settings().enabled && settings().autoRefresh) {
                refresh({ silent: true });
            }
        });
    }
    if (event_types.MESSAGE_RECEIVED) {
        let diagTimer = null;
        eventSource.on(event_types.MESSAGE_RECEIVED, (messageId) => {
            rememberAssistantMessage(messageId);
            if (settings().enabled && settings().autoRefresh) {
                if (diagTimer) clearTimeout(diagTimer);
                diagTimer = setTimeout(() => refresh({ silent: true }), 450);
            }
        });
    }
    eventSource.on(event_types.MESSAGE_SWIPED, onSwiped);
    eventSource.on(event_types.MESSAGE_EDITED, onEdited);
    eventSource.on(event_types.MESSAGE_DELETED, onDeleted);

    if (settings().enabled && settings().autoRefresh) {
        refresh({ silent: true });
    }
    refreshProactive();
    setInterval(() => {
        if (settings().enabled && settings().proactivePoll) refreshProactive();
    }, Math.max(15, Number(settings().proactivePollSeconds) || 60) * 1000);

    console.log('[st-director] 记忆面板已加载');
}
