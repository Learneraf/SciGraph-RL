'use strict';
const $ = id => document.getElementById(id);
const state = {session: sessionStorage.getItem('scigraphSession'), graph: {nodes: [], edges: []}, presets: [], visited: new Set(), traversed: new Set(), selected: null, busy: false, toolCards: [], view: {x: 0, y: 0, scale: 1}};
const colors = {PAPER: 'var(--accent)', SECTION: 'var(--emerald)', PARAGRAPH: 'var(--emerald)', TABLE: 'var(--cobalt)', FIGURE: 'var(--coral)', EQUATION: '#d8b453', BENCHMARK: 'var(--violet)'};
function el(tag, className, text) { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; }
function toast(message) { $('toast').textContent = message; $('toast').hidden = false; clearTimeout(toast.timer); toast.timer = setTimeout(() => { $('toast').hidden = true; }, 9000); }
function notice(message, error = false) { $('libraryNotice').textContent = message; $('libraryNotice').classList.toggle('error', error); }
async function api(path, options = {}) { const response = await fetch(path, options); const data = await response.json(); if (!response.ok) throw new Error(data.message || `HTTP ${response.status}`); return data; }
function post(path, data) { return api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)}); }
function setBusy(value) { state.busy = value; for (const id of ['submit', 'load', 'reset', 'files', 'selectAll']) $(id).disabled = value; $('dropzone').setAttribute('aria-disabled', String(value)); }
function graphKey(edge) { return `${edge.source}|${edge.target}|${edge.edge_type}`; }
function setWorkspace(data) {
  state.session = data.session_id; sessionStorage.setItem('scigraphSession', state.session);
  state.graph = data.graph; state.visited.clear(); state.traversed.clear();
  $('workspaceStatus').textContent = `${data.stats.num_papers} Papers · ${data.stats.num_nodes} Nodes`;
  $('graphCount').textContent = `${data.stats.num_nodes} nodes · ${data.stats.num_edges} edges`;
  $('papers').replaceChildren();
  for (const paper of data.papers) { const item = el('div', 'paper-item'); item.append(el('div', 'paper-id', paper.paper_id), el('strong', '', paper.title)); item.append(el('div', 'node-counts', Object.entries(paper.node_counts || {}).map(([type, count]) => `${type.toLowerCase()} ${count}`).join(' · '))); $('papers').append(item); }
  if (!data.papers.length) $('papers').append(el('p', 'empty small', '暂无论文 / No papers loaded'));
  drawGraph();
}
async function health() {
  try { const data = await api('/api/health'); for (const name of ['policy', 'vlm']) { const pill = $(`${name}Status`); pill.textContent = `${name === 'policy' ? 'Policy' : 'VLM'} 7B · ${data[name].online ? 'Online' : 'Offline'}`; pill.className = `pill ${data[name].online ? 'online' : 'offline'}`; pill.title = data[name].error || data[name].models?.join(', ') || ''; }
    $('files').title = data.pymupdf_available ? 'PDF and LaTeX supported' : 'PDF rendering unavailable: PyMuPDF is missing. LaTeX sources are supported.';
  } catch (error) { for (const id of ['policyStatus', 'vlmStatus']) { $(id).textContent = 'Server unreachable'; $(id).className = 'pill offline'; } }
}
async function loadSelected(ids) {
  if (state.busy) return; setBusy(true); notice('正在解析 LaTeX 并构建图谱… / Building graph live…');
  try { const selected = ids || [...$('presets').querySelectorAll('input:checked')].map(input => input.value); if (!selected.length) throw new Error('请选择至少一篇论文 / Select at least one paper'); const data = await post('/api/workspace/load_preset', {session_id: state.session, paper_ids: selected}); setWorkspace(data); notice(`已加载 ${data.stats.num_papers} 篇论文 / Graph ready`); }
  catch (error) { notice(error.message, true); toast(error.message); }
  finally { setBusy(false); }
}
async function upload(files) {
  if (state.busy || !files.length) return;
  setBusy(true); notice('正在上传与解析… / Uploading and parsing…');
  try { const form = new FormData(); if (state.session) form.append('session_id', state.session); for (const file of files) form.append('files', file); const data = await api('/api/workspace/upload', {method: 'POST', body: form}); setWorkspace(data); notice(`已导入 ${data.uploaded.length} 个文件 / Papers indexed`); }
  catch (error) { notice(error.message, true); toast(error.message); }
  finally { setBusy(false); $('files').value = ''; }
}
function svgEl(tag, attrs = {}) { const node = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value); return node; }
function applyView() { const {x, y, scale} = state.view; $('graphWorld').setAttribute('transform', `translate(${x} ${y}) scale(${scale})`); }
function drawGraph() {
  const world = $('graphWorld'); world.replaceChildren(); state.nodeElements = new Map(); state.edgeElements = new Map();
  const nodes = state.graph.nodes, papers = [...new Set(nodes.filter(n => n.paper_id !== 'GLOBAL').map(n => n.paper_id))];
  const positions = new Map(), width = Math.max(600, papers.length * 260), height = 520;
  for (let p = 0; p < papers.length; p++) { const group = nodes.filter(n => n.paper_id === papers[p]); const cx = (p + .5) * width / Math.max(1, papers.length), cy = 240;
    group.forEach((node, i) => { if (node.node_type === 'PAPER') { positions.set(node.node_id, {x: cx, y: cy}); return; } const angle = i * 2.3999632297; const radius = 30 + 10 * Math.sqrt(i); positions.set(node.node_id, {x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius}); });
    const label = svgEl('text', {x: cx, y: height - 24, 'text-anchor': 'middle', fill: 'var(--muted)', 'font-size': '13'}); label.textContent = papers[p]; world.append(label);
  }
  const hubs = nodes.filter(n => n.paper_id === 'GLOBAL' || n.node_type === 'BENCHMARK'); hubs.forEach((node, i) => positions.set(node.node_id, {x: (i + 1) * width / (hubs.length + 1), y: 35}));
  for (const edge of state.graph.edges) { const a = positions.get(edge.source), b = positions.get(edge.target); if (!a || !b) continue; const line = svgEl('line', {x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: 'graph-edge'}); const title = svgEl('title'); title.textContent = `${edge.source} → ${edge.edge_type} → ${edge.target}`; line.append(title); world.append(line); const key = graphKey(edge); const existing = state.edgeElements.get(key) || []; existing.push(line); state.edgeElements.set(key, existing); }
  for (const node of nodes) { const point = positions.get(node.node_id); if (!point) continue; const group = svgEl('g', {class: `graph-node type-${node.node_type}`, transform: `translate(${point.x} ${point.y})`, tabindex: '0', role: 'button', 'aria-label': `${node.node_type}: ${node.title || node.node_id}`}); const circle = svgEl('circle', {r: node.node_type === 'PAPER' ? 11 : node.node_type === 'BENCHMARK' ? 8 : ['TABLE', 'FIGURE'].includes(node.node_type) ? 6 : 3.5}); group.append(circle); const title = svgEl('title'); title.textContent = `${node.node_id}\n${node.title}\n${node.preview}`; group.append(title);
    group.addEventListener('click', event => { event.stopPropagation(); inspect(node.node_id); }); group.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); inspect(node.node_id); } }); world.append(group); state.nodeElements.set(node.node_id, group);
  }
  const scale = Math.min(600 / width, 440 / height); state.view = {x: (600 - width * scale) / 2, y: 15, scale}; applyView(); highlight();
}
function highlight() { for (const [id, node] of state.nodeElements || []) { node.classList.toggle('visited', state.visited.has(id)); node.classList.toggle('selected', state.selected === id); } for (const [key, edges] of state.edgeElements || []) for (const edge of edges) edge.classList.toggle('traversed', state.traversed.has(key)); }
function imagePreview(url, alt) { const image = el('img'); image.src = url; image.alt = alt; image.loading = 'lazy'; image.addEventListener('click', () => { $('lightboxImage').src = url; $('lightboxImage').alt = alt; $('lightbox').showModal(); }); image.addEventListener('error', async () => { let message = 'Figure unavailable'; try { const response = await fetch(url); const data = await response.json(); message = data.message || message; } catch (_) { /* preserve fallback */ } image.replaceWith(el('div', 'image-error', message)); }); return image; }
async function inspect(nodeId) {
  if (!state.session) return; state.selected = nodeId; highlight(); $('evidence').replaceChildren(el('p', 'muted', '正在加载证据… / Loading source…'));
  try { const data = await api(`/api/workspace/${state.session}/node/${encodeURIComponent(nodeId)}`); if (state.selected !== nodeId) return; const target = $('evidence'); target.replaceChildren(); target.append(el('span', `badge type-${data.node_type}`, data.node_type), el('div', 'evidence-id', data.node_id), el('h3', '', data.title));
    if (data.caption) target.append(el('p', 'source-text', data.caption));
    if (data.parsed_grid?.length) { const wrap = el('div', 'table-wrap'), table = el('table'); data.parsed_grid.forEach((row, i) => { const tr = el('tr'); for (const value of row) tr.append(el(i === 0 ? 'th' : 'td', '', String(value))); table.append(tr); }); wrap.append(table); target.append(wrap); }
    else if (data.markdown) target.append(el('pre', '', data.markdown));
    if (data.equation_latex) target.append(el('pre', '', data.equation_latex));
    for (const url of data.figure_urls || []) target.append(imagePreview(url, data.caption || data.title));
    if (data.node_type !== 'TABLE' && data.text && data.text !== data.caption) target.append(el('p', 'source-text', data.text));
    const details = el('details'); details.append(el('summary', '', '原始节点 / Raw source node'), el('pre', '', JSON.stringify(data, null, 2))); target.append(details);
  } catch (error) { if (state.selected === nodeId) $('evidence').replaceChildren(el('p', 'image-error', error.message)); }
}
function addCitations(target, answer, ids, valid) {
  // Text is always inserted via textContent, including model-authored output.
  const text = el('div', 'answer-text'); const pattern = /\[([^\[\]\n]+::[^\[\]\n]+)\]/g; let offset = 0;
  for (const match of answer.matchAll(pattern)) { text.append(document.createTextNode(answer.slice(offset, match.index))); text.append(citation(match[1], valid)); offset = match.index + match[0].length; }
  text.append(document.createTextNode(answer.slice(offset))); target.append(text);
  const list = el('div', 'citations'); for (const id of [...new Set(ids || [])]) list.append(citation(id, valid)); target.append(list);
}
function citation(id, valid) { const button = el('button', `citation${valid && !valid.has(id) ? ' unvisited' : ''}`, `[${id}]`); button.title = valid && !valid.has(id) ? 'Not visited by successful tools; inspect source separately' : 'Inspect exact source'; button.addEventListener('click', () => inspect(id)); return button; }
function answerCard(data, rag = false) {
  const card = el('article', `answer-card ${rag ? 'rag' : 'ours'}`), heading = el('div', 'answer-heading'); heading.append(el('h3', '', rag ? '全文 RAG / B1_fulltext' : '研究答案 / SciGraph-RL'));
  if (!rag) { const badge = el('span', data.hmac_verified ? 'verified' : 'unverified', data.hmac_verified ? '✓ HMAC-SHA256 Verified' : 'No verified tool trace'); badge.title = `Tool trace integrity only · ${data.hmac_signature_prefix || 'No executed tools'}`; heading.append(badge); }
  card.append(heading); addCitations(card, data.answer, data.cited_nodes, new Set(rag ? data.retrieved_nodes : data.valid_citations));
  const metrics = el('div', 'metrics'); const tokens = data.total_tokens == null ? 'unknown' : data.total_tokens.toLocaleString(); const items = [`${data.latency_sec.toFixed(2)}s latency`, `${tokens} tokens`];
  if (!rag) items.push(`${data.vlm_calls} VLM · ${data.graph_calls} graph · ${data.table_calls} Python`, `Proxy cost ${data.total_cost.toFixed(2)}`);
  for (const item of items) metrics.append(el('span', '', item)); card.append(metrics);
  if (!rag && (!data.format_valid || data.unvisited_citations.length)) card.append(el('p', 'unverified', `${!data.format_valid ? 'Response format invalid. ' : ''}${data.unvisited_citations.length ? `${data.unvisited_citations.length} citation(s) were not visited.` : ''}`));
  if (rag) { const details = el('details'); details.append(el('summary', '', '检索节点 / Retrieved sources')); for (const id of data.retrieved_nodes) details.append(citation(id)); card.append(details); }
  else if (data.trace_envelope) { const details = el('details'); details.append(el('summary', '', '签名轨迹 / Signed cumulative trace'), el('pre', '', JSON.stringify(data.trace_envelope, null, 2))); card.append(details); }
  $('answers').append(card);
}
function onEvent(event, data) {
  if (event === 'turn_start') { const item = el('div', 'turn-start', `TURN ${String(data.turn).padStart(2, '0')}`); $('stream').append(item); $('runStatus').textContent = `Turn ${data.turn} · running`; }
  if (event === 'tool_call') { const card = el('article', 'tool-card'), heading = el('div', 'tool-head'); heading.append(el('strong', '', data.tool), el('span', `badge ${data.cost_tier}`, `c=${data.unit_cost.toFixed(2)} · ${Math.round(data.unit_cost / .05)}×`)); card.append(heading);
    const args = {...data.arguments}; if (args.python_code) { card.append(el('pre', 'python', args.python_code)); delete args.python_code; } card.append(el('div', 'tool-args', JSON.stringify(args, null, 2)), el('div', 'tool-result muted', 'Executing…')); $('stream').append(card); state.toolCards.push({tool: data.tool, turn: data.turn, card, pending: true}); }
  if (event === 'tool_result') { const item = state.toolCards.find(item => item.pending && item.turn === data.turn && item.tool === data.tool); if (item) { item.pending = false; const result = item.card.querySelector('.tool-result'); result.textContent = data.result_preview; result.classList.toggle('unverified', !data.ok); const details = el('details'); details.append(el('summary', '', '完整工具输出 / Raw tool output'), el('pre', '', data.full_result)); item.card.append(details); if (data.figure_url) item.card.append(imagePreview(data.figure_url, 'Live VLM figure evidence')); item.card.append(el('div', 'tool-footer', `${data.newly_visited.length} new sources · ${data.elapsed_sec.toFixed(2)}s · cumulative cost ${data.total_cost.toFixed(2)}`)); }
    for (const id of data.visited_nodes_ordered) state.visited.add(id); for (const edge of data.traversed_edges || []) state.traversed.add(graphKey(edge)); highlight(); }
  if (event === 'final_answer') { answerCard(data); $('runStatus').textContent = $('compare').checked ? 'Answer ready · running RAG comparison' : 'Complete'; }
  if (event === 'rag_result') { answerCard(data, true); $('runStatus').textContent = 'Complete · RAG compared'; }
  if (event === 'error') { $('stream').append(el('div', 'image-error', data.message)); $('runStatus').textContent = 'Request failed'; toast(data.message); }
  $('stream').scrollTop = $('stream').scrollHeight;
}
async function readSSE(response) {
  if (!response.ok) { const data = await response.json(); throw new Error(data.message || `HTTP ${response.status}`); }
  const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '';
  function consume() { let boundary; while ((boundary = buffer.indexOf('\n\n')) !== -1) { const block = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2); let event = 'message'; const lines = []; for (const line of block.split('\n')) { if (line.startsWith('event:')) event = line.slice(6).trim(); if (line.startsWith('data:')) lines.push(line.slice(5).trimStart()); } if (lines.length) onEvent(event, JSON.parse(lines.join('\n'))); } }
  for (;;) { const {value, done} = await reader.read(); if (done) break; buffer += decoder.decode(value, {stream: true}).replace(/\r\n/g, '\n'); consume(); } buffer += decoder.decode(); consume();
}
$('askForm').addEventListener('submit', async event => { event.preventDefault(); if (state.busy) return; if (!state.session || !state.graph.nodes.length) return toast('先加载或上传论文 / Load or upload papers first'); const question = $('question').value.trim(); if (!question) return;
  setBusy(true); state.visited.clear(); state.traversed.clear(); highlight(); state.toolCards = []; $('stream').replaceChildren(); $('answers').replaceChildren(); $('answers').classList.toggle('compare', $('compare').checked); $('runStatus').textContent = 'Connecting to policy…'; $('compare').disabled = true;
  try { await readSSE(await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({session_id: state.session, question, compare_rag: $('compare').checked, max_turns: 7})})); }
  catch (error) { onEvent('error', {message: error.message}); }
  finally { setBusy(false); $('compare').disabled = false; health(); }
});
$('load').addEventListener('click', () => loadSelected());
$('reset').addEventListener('click', async () => { if (state.busy) return; setBusy(true); try { const data = await post('/api/workspace/reset', {session_id: state.session}); setWorkspace(data); state.selected = null; $('evidence').replaceChildren(el('p', 'empty', '工作区已清空 / Workspace reset')); $('stream').replaceChildren(); $('answers').replaceChildren(); notice('会话文件已清除 / Session files cleared'); } catch (error) { toast(error.message); } finally { setBusy(false); } });
$('selectAll').addEventListener('click', () => { const inputs = [...$('presets').querySelectorAll('input')], checked = inputs.every(input => input.checked); for (const input of inputs) input.checked = !checked; });
$('dropzone').addEventListener('click', () => { if (!state.busy) $('files').click(); });
$('dropzone').addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); if (!state.busy) $('files').click(); } });
$('files').addEventListener('change', event => upload([...event.target.files]));
for (const name of ['dragenter', 'dragover']) $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.add('drag'); });
for (const name of ['dragleave', 'drop']) $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.remove('drag'); if (name === 'drop') upload([...event.dataTransfer.files]); });
$('theme').addEventListener('click', () => { const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = theme; localStorage.setItem('scigraphTheme', theme); });
document.documentElement.dataset.theme = localStorage.getItem('scigraphTheme') || 'dark';
$('closeLightbox').addEventListener('click', () => $('lightbox').close());
$('lightbox').addEventListener('click', event => { if (event.target === $('lightbox')) $('lightbox').close(); });
$('fitGraph').addEventListener('click', drawGraph);
let drag = null;
$('graph').addEventListener('pointerdown', event => { if (event.target.closest('.graph-node')) return; drag = {x: event.clientX, y: event.clientY, startX: state.view.x, startY: state.view.y}; $('graph').setPointerCapture(event.pointerId); });
$('graph').addEventListener('pointermove', event => { if (!drag) return; const rect = $('graph').getBoundingClientRect(); state.view.x = drag.startX + (event.clientX - drag.x) * 600 / rect.width; state.view.y = drag.startY + (event.clientY - drag.y) * 440 / rect.height; applyView(); });
for (const event of ['pointerup', 'pointercancel']) $('graph').addEventListener(event, () => { drag = null; });
$('graph').addEventListener('wheel', event => { event.preventDefault(); const rect = $('graph').getBoundingClientRect(), x = (event.clientX - rect.left) * 600 / rect.width, y = (event.clientY - rect.top) * 440 / rect.height; const old = state.view.scale, scale = Math.max(.08, Math.min(8, old * (event.deltaY < 0 ? 1.15 : 1 / 1.15))); state.view.x = x - (x - state.view.x) * scale / old; state.view.y = y - (y - state.view.y) * scale / old; state.view.scale = scale; applyView(); }, {passive: false});
async function initialize() { health(); setInterval(health, 20000);
  try { const data = await api('/api/presets'); state.presets = data.papers; for (const paper of data.papers) { const label = el('label', 'preset'), input = el('input'); input.type = 'checkbox'; input.value = paper.paper_id; input.checked = true; label.title = paper.paper_id; label.append(input, document.createTextNode(paper.title)); $('presets').append(label); }
    for (const question of data.questions) { const chip = el('button', 'chip', question.kind); chip.type = 'button'; chip.title = question.question; chip.addEventListener('click', () => { $('question').value = question.question; for (const input of $('presets').querySelectorAll('input')) input.checked = question.paper_ids.includes(input.value); $('question').focus(); notice('示例已填入；请确保相关论文已导入 / Load the selected papers before asking'); }); $('questions').append(chip); }
    if (state.session) { try { const graph = await api(`/api/workspace/${state.session}/graph`); const papers = graph.nodes.filter(n => n.node_type === 'PAPER').map(n => ({paper_id: n.paper_id, title: n.title, node_counts: graph.nodes.filter(c => c.paper_id === n.paper_id).reduce((counts, c) => { counts[c.node_type] = (counts[c.node_type] || 0) + 1; return counts; }, {})})); setWorkspace({session_id: state.session, graph, papers, stats: {num_papers: papers.length, num_nodes: graph.nodes.length, num_edges: graph.edges.length}}); }
      catch (_) { state.session = null; sessionStorage.removeItem('scigraphSession'); } }
  } catch (error) { toast(error.message); }
}
initialize();
