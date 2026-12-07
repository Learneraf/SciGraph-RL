#!/usr/bin/env python3
"""Live SciGraph QA. HTTP/transport use stdlib; scientific tools are imported unchanged."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from email import policy as email_policy
from email.parser import BytesParser
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path, PurePosixPath
import re
import secrets
import signal
import shutil
import stat
import sys
import tarfile
import threading
import time
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, unquote, urlsplit
from urllib.request import Request, urlopen
import uuid
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from scigraph_rl.baselines.b1_text_rag import FlatTextRAGBaseline
from scigraph_rl.baselines.b3_react_agent import SYSTEM_PROMPT, _extract_tag_tool_calls
from scigraph_rl.baselines.llm_client import record_usage, track_usage
from scigraph_rl.env.graph_env import SciGraphEnv
from scigraph_rl.env.tools import GraphToolSuite
from scigraph_rl.env.vlm_client import BaseVLMClient, _encode_image_data_url
from scigraph_rl.graph.latex_builder import LatexGraphBuilder, _strip_latex_comments
from scigraph_rl.graph.latex_macros import clean_expanded, expand_macros, parse_macros
from scigraph_rl.graph.pdf_fallback import PDFFallbackGraphBuilder
from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType, PaperMeta
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import parse_final_response
try:
    import fitz
except ImportError:
    fitz = None

RAW = ROOT / 'data/raw/arxiv_papers'
STATIC = Path(__file__).parent / 'static'
MAX_UPLOAD = 50 * 1024 * 1024
MAX_EXPANDED = 200 * 1024 * 1024
PRESETS = [('2504.20595', 'ReasonIR'), ('2503.09516', 'Search-R1'),
           ('2506.09033', 'Router-R1'), ('2402.18571', 'Directional Preference Alignment'), ('2608.25992', 'ProgRouter')]
QUESTIONS = [
    {'kind': 'Graph lookup', 'paper_ids': ['2503.09516'], 'question': 'In Search-R1, find the training objective equation and the paragraphs referring to it. Explain the objective with source citations.'},
    {'kind': 'Table arithmetic', 'paper_ids': ['2504.20595'], 'question': 'In ReasonIR table tab:main_nlp, use Python to compute the MMLU score difference between ReasonIR-8B and GRIT-7B for Original question queries. Cite the table and preserve the query condition.'},
    {'kind': 'Cross-paper compare', 'paper_ids': ['2506.09033', '2503.09516'], 'question': 'Compare Router-R1 and Search-R1: which QA benchmarks and reinforcement learning objectives do they share? Follow cross-paper citations or benchmark hubs and cite evidence from both papers.'},
    {'kind': 'Vision · pixels required', 'paper_ids': ['2402.18571'], 'question': 'Inspect Directional Preference Alignment (2402.18571), figure fig:validation-reward, using the VLM. From the plotted pixels, identify the line colors and compare their ordering near the right edge. Do not infer colors from captions or vector text. Cite the figure.'},
    {'kind': 'Vision · trend', 'paper_ids': ['2608.25992'], 'question': 'Use the VLM to inspect a ProgRouter performance-versus-cost plot. Describe the curve shapes and any visible crossings, based on pixels only; state when the resolution does not support a precise value. Cite the figure.'},
]


def canonical(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()


def sign_trace(payload, secret):
    """Same envelope/canonicalization as rl/verl_tools.sign_tool_trace, without global env keys."""
    return {'payload': payload, 'hmac': hmac.new(secret, canonical(payload), hashlib.sha256).hexdigest()}


def verify_trace(envelope, secret, request_id, query):
    try:
        payload = envelope['payload']
        return (payload['request_id'] == request_id and payload['query'] == query
                and isinstance(payload['trace'], dict)
                and hmac.compare_digest(hmac.new(secret, canonical(payload), hashlib.sha256).hexdigest(), envelope['hmac']))
    except (KeyError, TypeError, ValueError):
        return False


def serialize_trace(traj):
    # Deliberately mirrors veRL cumulative trace fields; model-authored citations are separate.
    return dict(visited_nodes=sorted(traj.visited_nodes), total_cost=traj.total_cost,
                vlm_calls=traj.vlm_calls, table_calls=traj.table_calls, graph_calls=traj.graph_calls,
                invalid_calls=traj.invalid_calls, malformed_loop=traj.malformed_loop,
                steps=[dict(tool=s.tool_name, ok=s.ok, cost=s.cost, nodes=s.accessed_nodes) for s in traj.steps])


def json_http(url, payload=None, timeout=120):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = Request(url, data=body, headers={'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


class ChatClient:
    """urllib transport matching eval_benchmarks' exact chat payload and usage accounting."""
    def __init__(self, base_url, model):
        self.base_url, self.model = base_url.rstrip('/'), model

    def __call__(self, messages, tools=None):
        payload = dict(model=self.model, messages=messages, temperature=0.0, max_tokens=1024)
        if tools:
            payload['tools'] = tools
        data = None
        try:
            data = json_http(self.base_url + '/chat/completions', payload)
            return data['choices'][0]['message']
        finally:
            record_usage(data.get('usage') if data else None)


class VLMClient(BaseVLMClient):
    """Real image-attached OpenAI VLM calls; same figure-reader prompt as env/vlm_client."""
    def __init__(self, app, session):
        self.app, self.session = app, session

    def inspect_figure(self, image_paths, caption, query):
        prompt = ('You are a precise scientific figure reader. Answer strictly based on the visual '
                  'axes, legends, curves, bars, and caption. Do not guess values you cannot read.\n'
                  f'Figure Caption: {caption}\nQuestion: {query}')
        try:
            selected = [self.app.image_file(self.session, p) for p in image_paths[:2]]
            side_limit = 960 if len(selected) > 1 else 1024
            images = []
            for path in selected:
                data_url = _encode_image_data_url(str(path), max_side=side_limit)
                if data_url:
                    images.append({'type': 'image_url', 'image_url': {'url': data_url}})
            if not images:
                return {'ok': False, 'error': f'Image files missing: {image_paths}'}
            payload = dict(model=self.app.config.vlm_model, temperature=0.0, max_tokens=512,
                           messages=[{'role': 'user', 'content': [{'type': 'text', 'text': prompt}, *images]}])
            url = self.app.config.vlm_url.rstrip('/') + '/chat/completions'
            try:
                data = json_http(url, payload, timeout=60)
            except HTTPError as exc:
                if exc.code != 400:
                    raise
                record_usage(None)
                # Match the evaluation client's single compact image retry on HTTP 400.
                small = _encode_image_data_url(str(selected[0]), max_side=640)
                if small is None:
                    return {'ok': False, 'error': 'HTTP 400; compact image unavailable'}
                payload['messages'] = [{'role': 'user', 'content': [
                    {'type': 'text', 'text': prompt[:1200]},
                    {'type': 'image_url', 'image_url': {'url': small}}]}]
                data = json_http(url, payload, timeout=60)
            record_usage(data.get('usage'))
            return data['choices'][0]['message']['content'].strip()
        except Exception as exc:
            record_usage(None)
            return {'ok': False, 'error': str(exc)}


def contained(path, root):
    return path.resolve().is_relative_to(root.resolve())


def safe_name(value):
    if not value or '\\' in value or '\x00' in value or PurePosixPath(value).is_absolute() or '..' in PurePosixPath(value).parts:
        raise ValueError('Unsafe filename/path traversal rejected')
    return value


class SessionLatexBuilder(LatexGraphBuilder):
    """Constrain LaTeX file reads and expand local macros before table grid extraction."""
    def add_paper_from_dir(self, graph, paper_id, paper_dir, meta=None):
        self.paper_root = Path(paper_dir).resolve()
        self.macros = {}
        for path in sorted(self.paper_root.rglob('*.tex')):
            if not contained(path, self.paper_root) or path.is_symlink():
                raise ValueError('Symlink outside paper workspace rejected')
            self.macros.update(parse_macros(path.read_text(encoding='utf-8', errors='replace')))
        nodes = super().add_paper_from_dir(graph, paper_id, paper_dir, meta)
        for node in nodes:
            node.text = clean_expanded(node.text, self.macros)
            node.title = clean_expanded(node.title, self.macros)
            for key in ('markdown', 'caption'):
                if key in node.metadata:
                    node.metadata[key] = clean_expanded(node.metadata[key], self.macros)
            if node.metadata.get('parsed_grid'):
                grid = [[clean_expanded(cell, self.macros) for cell in row] for row in node.metadata['parsed_grid']]
                node.metadata['parsed_grid'] = grid
                # Rebuild markdown from the same expanded grid used by the Python sandbox.
                node.metadata['markdown'] = '\n'.join('| ' + ' | '.join(row) + ' |' for row in [grid[0], ['---'] * len(grid[0]), *grid[1:]])
        paper = graph.get_paper_meta(paper_id)
        paper.title = clean_expanded(paper.title, self.macros)
        return nodes

    def flatten_tex(self, tex_path, base_dir=None, visited=None):
        if not contained(Path(tex_path), self.paper_root):
            raise ValueError('LaTeX include outside paper workspace rejected')
        outer = visited is None
        # Validate every include before the parent implementation can open it.
        text = _strip_latex_comments(Path(tex_path).read_text(encoding='utf-8', errors='replace'))
        for rel in re.findall(r'\\(?:input|include)\s*\{([^}]+)\}', text):
            if not contained(Path(base_dir or tex_path.parent) / rel, self.paper_root):
                raise ValueError('LaTeX include path traversal rejected')
        flat = super().flatten_tex(tex_path, base_dir, visited)
        return expand_macros(flat, self.macros) if outer else flat

    def _resolve_image_paths(self, block, paper_dir):
        for rel in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\s*\{([^}]+)\}', block):
            if not contained(Path(paper_dir) / rel, self.paper_root):
                raise ValueError('LaTeX figure path traversal rejected')
        paths = super()._resolve_image_paths(block, paper_dir)
        if any(not contained(Path(p), self.paper_root) for p in paths):
            raise ValueError('Figure outside paper workspace rejected')
        return paths


@dataclass
class Config:
    policy_url: str = 'http://127.0.0.1:24535/v1'
    policy_model: str = 'policy'
    vlm_url: str = 'http://127.0.0.1:24530/v1'
    vlm_model: str = 'Qwen2.5-VL-7B-Instruct'
    session_root: Path = Path('/tmp/scigraph_demo_sessions')
    raw_root: Path = RAW


@dataclass
class Session:
    session_id: str
    directory: Path
    graph: SciHeteroGraph = field(default_factory=SciHeteroGraph)
    builder: SessionLatexBuilder = field(default_factory=SessionLatexBuilder)
    lock: threading.RLock = field(default_factory=threading.RLock)
    retriever: HybridNodeRetriever | None = None

    def rebuild(self):
        self.builder.link_cross_paper_citations(self.graph)
        self.retriever = HybridNodeRetriever(self.graph)

    def summary(self):
        papers = []
        for paper in self.graph.list_papers():
            counts = {}
            for node in self.graph.iter_nodes(paper_id=paper.paper_id):
                counts[node.node_type.value] = counts.get(node.node_type.value, 0) + 1
            papers.append(dict(paper.to_dict(), node_counts=counts))
        return dict(session_id=self.session_id, papers=papers, stats=self.graph.stats(), graph=self.compact_graph())

    def compact_graph(self):
        return dict(nodes=[dict(node_id=n.node_id, paper_id=n.paper_id, node_type=n.node_type.value,
                                title=n.title, preview=n.text[:180]) for n in self.graph.iter_nodes()],
                    edges=[dict(source=e['src'], target=e['dst'], edge_type=e['edge_type']) for e in self.graph.to_dict()['edges']])


class DemoApp:
    def __init__(self, config=None, *, chat_factory=None, vlm_factory=None, probe=None, secret_factory=None, image_renderer=None):
        self.image_renderer = image_renderer
        self.config = config or Config()
        self.config.session_root.mkdir(parents=True, exist_ok=True)
        self.sessions, self.lock = {}, threading.RLock()
        self.chat_factory = chat_factory or (lambda: ChatClient(self.config.policy_url, self.config.policy_model))
        self.vlm_factory = vlm_factory or (lambda session: VLMClient(self, session))
        self.probe = probe or self.probe_endpoint
        self.secret_factory = secret_factory or (lambda: secrets.token_bytes(32))

    @staticmethod
    def probe_endpoint(url):
        try:
            data = json_http(url.rstrip('/') + '/models', timeout=2)
            return {'online': bool(data.get('data')), 'models': [m['id'] for m in data.get('data', [])]}
        except Exception as exc:
            return {'online': False, 'error': str(exc)}

    def health(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            policy = pool.submit(self.probe, self.config.policy_url)
            vlm = pool.submit(self.probe, self.config.vlm_url)
            return dict(policy=policy.result(), vlm=vlm.result(), pymupdf_available=fitz is not None,
                        active_sessions=len(self.sessions))

    def presets(self):
        papers = [dict(paper_id=pid, title=title) for pid, title in PRESETS
                  if (self.config.raw_root / pid).is_dir() and list((self.config.raw_root / pid).rglob('*.tex'))]
        ids = {p['paper_id'] for p in papers}
        return dict(papers=papers, questions=[q for q in QUESTIONS if set(q['paper_ids']) <= ids])

    def session(self, sid=None, create=False):
        with self.lock:
            if sid:
                if not isinstance(sid, str) or not re.fullmatch('[a-f0-9]{32}', sid) or sid not in self.sessions:
                    raise KeyError('Session not found; load papers to start a workspace')
                return self.sessions[sid]
            if not create:
                raise ValueError('session_id required')
            sid = uuid.uuid4().hex
            directory = self.config.session_root / sid
            directory.mkdir(mode=0o700)
            session = Session(sid, directory)
            session.rebuild()
            self.sessions[sid] = session
            return session

    def close(self):
        with self.lock:
            for session in self.sessions.values():
                with session.lock:
                    shutil.rmtree(session.directory, ignore_errors=True)
            self.sessions.clear()

    def load(self, session, paper_ids):
        allowed = {p['paper_id'] for p in self.presets()['papers']}
        if not isinstance(paper_ids, list) or not paper_ids or any(pid not in allowed for pid in paper_ids):
            raise ValueError('Select available preset paper_ids')
        for pid in dict.fromkeys(paper_ids):
            if session.graph.get_paper_meta(pid):
                continue
            folder = session.directory / pid
            source = self.config.raw_root / pid
            if any(p.is_symlink() for p in source.rglob('*')):
                raise ValueError('Preset contains unsupported symlink')
            shutil.copytree(source, folder)
            metadata_file = folder / 'meta.json'
            meta = PaperMeta.from_dict(json.loads(metadata_file.read_text())) if metadata_file.exists() else None
            session.builder.add_paper_from_dir(session.graph, pid, folder, meta)
        session.rebuild()

    def upload(self, session, files):
        if not files:
            raise ValueError('No files uploaded')
        uploaded = []
        for filename, content in files:
            safe_name(filename)
            if '/' in filename:
                raise ValueError('Upload filename must be a basename')
            lower = filename.lower()
            if not lower.endswith(('.pdf', '.tar.gz', '.tgz', '.zip', '.tex')):
                raise ValueError('Supported files: .pdf, .tar.gz, .tgz, .zip, .tex')
            if lower.endswith('.pdf') and fitz is None:
                raise ValueError('PDF upload requires PyMuPDF (fitz). Use a container Python with PyMuPDF, or upload LaTeX source.')
            pid = 'upload-' + uuid.uuid4().hex[:12]
            folder = session.directory / pid
            folder.mkdir()
            if lower.endswith(('.tar.gz', '.tgz', '.zip')):
                extract_archive(content, folder, lower.endswith('.zip'))
                session.builder.add_paper_from_dir(session.graph, pid, folder)
            elif lower.endswith('.tex'):
                (folder / filename).write_bytes(content)
                session.builder.add_paper_from_dir(session.graph, pid, folder)
            else:
                pdf = folder / filename
                pdf.write_bytes(content)
                # Full page figures are explicit page evidence, not claimed semantic crops.
                def pages(image, number):
                    return {'figures': [{'label': f'page:{number}', 'number': number,
                                         'caption': f'Original PDF page {number} (full-page evidence)', 'crop_path': str(image)}]}
                PDFFallbackGraphBuilder(page_vlm_parser=pages).add_pdf(session.graph, pid, pdf, rendered_dir=folder / 'pages')
            uploaded.append({'filename': filename, 'paper_id': pid})
        session.rebuild()
        return uploaded

    def image_file(self, session, path):
        source = Path(path).resolve()
        if not (contained(source, session.directory) or contained(source, self.config.raw_root)):
            raise ValueError('Figure path outside allowed workspace')
        if not source.is_file():
            raise FileNotFoundError('Figure image not found')
        if source.suffix.lower() in ('.pdf', '.eps', '.ps'):
            if fitz is None and self.image_renderer is None:
                raise ValueError('Rendering PDF/EPS figures requires PyMuPDF (fitz); choose the container Python with PyMuPDF')
            cache = session.directory / 'rendered'
            cache.mkdir(exist_ok=True)
            stamp = str(source) + str(source.stat().st_mtime_ns)
            output = cache / (hashlib.sha256(stamp.encode()).hexdigest() + '.png')
            if not output.exists():
                try:
                    if self.image_renderer:
                        self.image_renderer(source, output)
                    else:
                        with fitz.open(str(source)) as doc:
                            pix = doc[0].get_pixmap(dpi=160, alpha=False)
                            pix.save(str(output))
                except Exception as exc:
                    raise ValueError(f'PyMuPDF cannot render this {source.suffix} figure; provide a PDF/PNG version: {exc}') from exc
            return output
        if source.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.gif'):
            raise ValueError('Unsupported figure image format')
        return source

    def figure_url(self, session, node_id, idx=0):
        return f'/api/workspace/{session.session_id}/figure?node_id={quote(node_id, safe="")}&idx={idx}'

    def node(self, session, node_id):
        node = session.graph.get_node(node_id)
        if node is None:
            raise KeyError('Node not found')
        return dict(node.to_dict(), parsed_grid=node.metadata.get('parsed_grid', []),
                    markdown=node.metadata.get('markdown', ''), equation_latex=node.metadata.get('latex_math', ''),
                    caption=node.metadata.get('caption', ''),
                    figure_urls=[self.figure_url(session, node_id, i) for i, _ in enumerate(node.metadata.get('image_paths', []))])

    def ask(self, session, question, compare_rag=False, max_turns=7):
        if not isinstance(question, str) or not question.strip() or len(question) > 16000:
            raise ValueError('Enter a question (maximum 16000 characters)')
        if not session.graph.list_papers():
            raise ValueError('Load or upload papers first')
        turns = min(7, max(1, int(max_turns)))
        env = SciGraphEnv(GraphToolSuite(session.graph, session.retriever, self.vlm_factory(session)), max_steps=turns)
        env.reset(question)
        secret, request_id = self.secret_factory(), uuid.uuid4().hex
        chat = self.chat_factory()
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': question}]
        schemas = GraphToolSuite.get_openai_tool_schemas()
        start = time.perf_counter()
        envelope = None
        with track_usage() as usage:
            for turn in range(1, turns + 1):
                yield 'turn_start', {'turn': turn}
                msg = chat(messages, schemas)
                native = msg.get('tool_calls') or []
                tagged = _extract_tag_tool_calls(str(msg.get('content') or '')) if not native else []
                if not native and not tagged:
                    answer, citations, fmt = parse_final_response(str(msg.get('content') or ''))
                    env.finalize(answer, citations, fmt)
                    break
                if native:
                    messages.append(dict(role='assistant', content=msg.get('content') or '', tool_calls=native))
                    calls = [(tc.get('function', {}).get('name', ''), tc.get('function', {}).get('arguments', {}), tc.get('id')) for tc in native]
                else:
                    messages.append(dict(role='assistant', content=msg.get('content') or ''))
                    calls = [(name, args, None) for name, args in tagged]
                observations = []
                for name, args, call_id in calls:
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    if not isinstance(args, dict):
                        args = {}
                    cost = env.tool_suite.get_cost(name) if len(env.trajectory.steps) < turns else 0
                    tier = 'vision' if name == 'inspect_figure_vlm' else 'table' if name == 'query_table_python' else 'graph'
                    yield 'tool_call', dict(turn=turn, tool=name, arguments=args, unit_cost=cost, cost_tier=tier)
                    before = set(env.trajectory.visited_nodes)
                    result = env.step(name, args)
                    traj = env.trajectory
                    envelope = sign_trace(dict(request_id=request_id, query=question, trace=serialize_trace(traj)), secret)
                    event = dict(turn=turn, tool=name, result_preview=result.observation[:360], full_result=result.observation,
                                 ok=result.ok, newly_visited=[n for n in traj.visited_nodes_ordered if n not in before],
                                 visited_nodes_ordered=list(traj.visited_nodes_ordered), total_cost=traj.total_cost,
                                 vlm_calls=traj.vlm_calls, graph_calls=traj.graph_calls, table_calls=traj.table_calls,
                                 elapsed_sec=round(time.perf_counter() - start, 3))
                    if name == 'inspect_figure_vlm' and session.graph.get_node(args.get('figure_node_id', '')):
                        event['figure_url'] = self.figure_url(session, args['figure_node_id'])
                    # Only explicit traversal actions mark connecting edges as traversed.
                    event['traversed_edges'] = []
                    if result.ok and name in ('jump_ref', 'expand_graph'):
                        reached = set(result.accessed_nodes)
                        event['traversed_edges'] = [e for e in session.compact_graph()['edges']
                                                    if e['source'] in reached and e['target'] in reached]
                    yield 'tool_result', event
                    if native:
                        messages.append(dict(role='tool', tool_call_id=call_id or name, name=name, content=result.observation[:1800]))
                    else:
                        observations.append(f'<tool_response>\n{result.observation[:1800]}\n</tool_response>')
                if not native:
                    messages.append(dict(role='user', content='\n'.join(observations)))
            else:
                messages.append(dict(role='user', content='Step limit reached. Provide final <answer>...</answer> and <citations>[...]</citations> now.'))
                msg = chat(messages, None)
                env.finalize(*parse_final_response(str(msg.get('content') or '')))
        traj = env.trajectory
        verified = envelope is not None and verify_trace(envelope, secret, request_id, question)
        yield 'final_answer', dict(answer=traj.final_answer, cited_nodes=traj.cited_nodes,
                                  visited_nodes=sorted(traj.visited_nodes), visited_nodes_ordered=traj.visited_nodes_ordered,
                                  valid_citations=[n for n in traj.cited_nodes if n in traj.visited_nodes and session.graph.has_node(n)],
                                  unvisited_citations=[n for n in traj.cited_nodes if n not in traj.visited_nodes],
                                  hmac_verified=verified, hmac_signature_prefix=envelope['hmac'][:16] if envelope else '',
                                  trace_envelope=envelope, latency_sec=round(time.perf_counter() - start, 3),
                                  **{k: getattr(usage, k) if usage.complete else None for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                                  vlm_calls=traj.vlm_calls, graph_calls=traj.graph_calls, table_calls=traj.table_calls,
                                  total_cost=traj.total_cost, format_valid=traj.format_valid)
        if compare_rag:
            started = time.perf_counter()
            with track_usage() as rag_usage:
                # Actual B1_fulltext interface in this repository, all text node types and top_k=6.
                rag = FlatTextRAGBaseline(session.graph, self.chat_factory(), top_k=6, fulltext=True).run(question)
            yield 'rag_result', dict(answer=rag.final_answer, cited_nodes=rag.cited_nodes,
                                     retrieved_nodes=rag.visited_nodes_ordered, latency_sec=round(time.perf_counter() - started, 3),
                                     total_tokens=rag_usage.total_tokens if rag_usage.complete else None)


def extract_archive(content, folder, is_zip):
    """Preflight paths/types/size; never extract links, devices, or paths via archive APIs."""
    with (zipfile.ZipFile(io.BytesIO(content)) if is_zip else tarfile.open(fileobj=io.BytesIO(content), mode='r:gz')) as archive:
        members = archive.infolist() if is_zip else archive.getmembers()
        total = 0
        if len(members) > 2000:
            raise ValueError('Archive contains too many files')
        for member in members:
            name = member.filename if is_zip else member.name
            safe_name(name)
            if not contained(folder / name, folder):
                raise ValueError('Archive path traversal rejected')
            if is_zip:
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                    raise ValueError('Archive links/special files rejected')
                size = member.file_size
            else:
                if not member.isfile() and not member.isdir():
                    raise ValueError('Archive links/special files rejected')
                size = member.size
            total += size
            if total > MAX_EXPANDED:
                raise ValueError('Archive expanded size limit exceeded')
        for member in members:
            name = member.filename if is_zip else member.name
            target = folder / name
            if member.is_dir() if is_zip else member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with (archive.open(member) if is_zip else archive.extractfile(member)) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)


class Handler(BaseHTTPRequestHandler):
    server_version = 'SciGraphLive/1.0'

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt, *args):
        pass  # No uploaded text/questions in HTTP logs.

    def send_bytes(self, data, mime='application/json', status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, status=200):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8', status)

    def do_GET(self):
        try:
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            if path == '/api/health':
                return self.json(self.app.health())
            if path == '/api/presets':
                return self.json(self.app.presets())
            if path == '/' or path.startswith('/static/'):
                filename = 'index.html' if path == '/' else path.removeprefix('/static/')
                if filename not in ('index.html', 'styles.css', 'app.js'):
                    raise KeyError('Static file not found')
                return self.send_bytes((STATIC / filename).read_bytes(), mimetypes.guess_type(filename)[0] + '; charset=utf-8')
            match = re.fullmatch(r'/api/workspace/([^/]+)/(graph|node/(.+)|figure)', path)
            if not match:
                raise KeyError('Endpoint not found')
            session = self.app.session(match[1])
            with session.lock:
                if match[2] == 'graph':
                    return self.json(session.compact_graph())
                if match[3]:
                    return self.json(self.app.node(session, match[3]))
                query = parse_qs(parsed.query)
                node_id = query.get('node_id', [''])[0]
                if node_id:
                    node = session.graph.get_node(node_id)
                    if not node or node.node_type != NodeType.FIGURE:
                        raise KeyError('Figure node not found')
                    index = int(query.get('idx', ['0'])[0])
                    paths = node.metadata.get('image_paths', [])
                    if index < 0 or index >= len(paths):
                        raise KeyError('Figure image index not found')
                    image_path = paths[index]
                else:
                    image_path = query.get('path', [''])[0]
                    # path URLs can only address an image registered on a figure node.
                    if not image_path or not any(image_path in n.metadata.get('image_paths', []) for n in session.graph.iter_nodes([NodeType.FIGURE])):
                        raise ValueError('Unregistered figure path')
                image = self.app.image_file(session, image_path)
                return self.send_bytes(image.read_bytes(), mimetypes.guess_type(str(image))[0] or 'image/png')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.json({'message': str(exc)}, 404 if isinstance(exc, (KeyError, FileNotFoundError)) else 400)

    def read_body(self):
        length = int(self.headers.get('Content-Length', '0'))
        if length <= 0 or length > MAX_UPLOAD:
            raise ValueError('Request body must be between 1 byte and 50 MiB')
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError('Incomplete request body')
        return body

    def do_POST(self):
        streaming = False
        try:
            # Same-origin writes only; no permissive CORS for a GPU-backed local app.
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                raise ValueError('Cross-origin request rejected')
            path = urlsplit(self.path).path
            body = self.read_body()
            files = []
            if path == '/api/workspace/upload':
                content_type = self.headers.get('Content-Type', '')
                if not content_type.startswith('multipart/form-data'):
                    raise ValueError('Expected multipart/form-data')
                message = BytesParser(policy=email_policy.default).parsebytes(('Content-Type: ' + content_type + '\r\nMIME-Version: 1.0\r\n\r\n').encode() + body)
                if not message.is_multipart():
                    raise ValueError('Invalid multipart body')
                data = {}
                for part in message.iter_parts():
                    filename = part.get_filename()
                    if filename is not None:
                        files.append((filename, part.get_payload(decode=True)))
                    elif part.get_param('name', header='content-disposition') == 'session_id':
                        data['session_id'] = part.get_content().strip()
            else:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError('Expected JSON object')
            if path not in ('/api/workspace/load_preset', '/api/workspace/upload', '/api/workspace/reset', '/api/ask'):
                raise KeyError('Endpoint not found')
            session = self.app.session(data.get('session_id'), create=path != '/api/ask')
            with session.lock:
                if path == '/api/ask':
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache')
                    self.send_header('X-Accel-Buffering', 'no')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    streaming = self.close_connection = True
                    for event, payload in self.app.ask(session, data.get('question'), data.get('compare_rag', False), data.get('max_turns', 7)):
                        self.sse(event, payload)
                    return
                if path == '/api/workspace/reset':
                    shutil.rmtree(session.directory)
                    session.directory.mkdir(mode=0o700)
                    session.graph, session.builder = SciHeteroGraph(), SessionLatexBuilder()
                    session.rebuild()
                    return self.json(session.summary())
                # Roll back failed imports: graph, citation registry, and newly extracted files.
                graph, builder = copy.deepcopy(session.graph), copy.deepcopy(session.builder)
                existing = set(session.directory.iterdir())
                try:
                    if path.endswith('load_preset'):
                        self.app.load(session, data.get('paper_ids'))
                        uploaded = None
                    else:
                        uploaded = self.app.upload(session, files)
                except Exception:
                    session.graph, session.builder = graph, builder
                    session.rebuild()
                    for item in set(session.directory.iterdir()) - existing:
                        if item.is_dir():
                            shutil.rmtree(item)
                        else:
                            item.unlink()
                    raise
                result = session.summary()
                if uploaded is not None:
                    result['uploaded'] = uploaded
                return self.json(result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if streaming:
                self.sse('error', {'message': f'{type(exc).__name__}: {exc}'})
            else:
                self.json({'message': str(exc)}, 404 if isinstance(exc, KeyError) else 400)

    def sse(self, event, payload):
        self.wfile.write(('event: ' + event + '\ndata: ' + json.dumps(payload, ensure_ascii=False) + '\n\n').encode())
        self.wfile.flush()


def make_server(app=None, host='0.0.0.0', port=8501):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.app = app or DemoApp()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--policy-url', default=Config.policy_url)
    parser.add_argument('--policy-model', default=Config.policy_model)
    parser.add_argument('--vlm-url', default=Config.vlm_url)
    parser.add_argument('--vlm-model', default=Config.vlm_model)
    args = parser.parse_args()
    app = DemoApp(Config(**{key: getattr(args, key) for key in ('policy_url', 'policy_model', 'vlm_url', 'vlm_model')}))
    server = make_server(app, args.host, args.port)
    print(f'SciGraph live QA: http://{args.host}:{args.port} | PyMuPDF={fitz is not None}', flush=True)
    def stop(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()


if __name__ == '__main__':
    main()
