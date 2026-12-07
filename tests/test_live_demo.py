"""GPU-free live HTTP/SSE integration tests with real builders, retriever and table sandbox."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo import server as demo
from scigraph_rl.baselines.b3_react_agent import SYSTEM_PROMPT
from scigraph_rl.baselines.llm_client import record_usage
from scigraph_rl.env.tools import GraphToolSuite


def png_bytes():
    def chunk(name, data):
        return struct.pack('!I', len(data)) + name + data + struct.pack('!I', zlib.crc32(name + data) & 0xffffffff)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 32, 32, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress((b'\x00' + b'\xe0\x50\x30' * 32) * 32)) + chunk(b'IEND', b'')


PNG = png_bytes()
TEX = r'''\documentclass{article}
\newcommand{\methodname}{TinyMethod}
\title{Live scientific QA fixture}
\begin{document}
\section{Results}
Our \methodname{} improves on a baseline as shown in Table~\ref{tab:scores}.
The score is measured on MMLU, with identical task conditions for both methods.
This paragraph references Figure~\ref{fig:plot} and Equation~\ref{eq:sum}.
The evidence is deliberately long enough to create a real paragraph node and test structural reference traversal rather than a synthetic graph.

\begin{table}\caption{MMLU benchmark Score comparison}\label{tab:scores}
\begin{tabular}{lr}\toprule Method & Score \\ \midrule
Baseline & 10 \\ \methodname & 15 \\ \bottomrule\end{tabular}
\end{table}
\begin{figure}\includegraphics{plot.png}\caption{Two performance curves}\label{fig:plot}\end{figure}
\begin{equation}\label{eq:sum}x = a+b\end{equation}
\end{document}'''


def archive_bytes(files, kind='tar'):
    stream = io.BytesIO()
    if kind == 'zip':
        with zipfile.ZipFile(stream, 'w') as archive:
            for name, content in files.items():
                archive.writestr(name, content)
    else:
        with tarfile.open(fileobj=stream, mode='w:gz') as archive:
            for name, content in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return stream.getvalue()


class MockBackend(BaseHTTPRequestHandler):
    """Real HTTP OpenAI transport fixture: no model or scientific tools are mocked."""
    targets = {}
    calls = []
    gate = None
    errors = []

    def log_message(self, *args):
        pass

    def reply(self, data, code=200):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply({'data': [{'id': 'policy'}, {'id': 'Qwen2.5-VL-7B-Instruct'}]})

    def do_POST(self):
        try:
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            type(self).calls.append(copy.deepcopy(payload))
            assert payload['temperature'] == 0.0
            if payload['model'] == 'Qwen2.5-VL-7B-Instruct':
                content = payload['messages'][0]['content']
                assert content[0]['text'].startswith('You are a precise scientific figure reader.')
                assert content[1]['image_url']['url'].startswith('data:image/png;base64,')
                message = {'role': 'assistant', 'content': 'The red curve is higher near the right edge.'}
            elif payload['messages'][0]['content'].startswith('Answer the scientific question strictly using the text passages below.'):
                assert 'tools' not in payload
                assert 'TinyMethod' in payload['messages'][0]['content']
                message = {'role': 'assistant', 'content': '<answer>The table score differs by 5.</answer><citations>' + json.dumps([self.targets['table']]) + '</citations>'}
            else:
                if self.gate is not None:
                    assert self.gate.wait(3), 'Test did not release policy gate'
                assert payload['messages'][0] == {'role': 'system', 'content': SYSTEM_PROMPT}
                assert payload['tools'] == GraphToolSuite.get_openai_tool_schemas()
                assert payload['max_tokens'] == 1024
                count = sum(msg['role'] == 'tool' for msg in payload['messages'])
                actions = [('search_nodes', {'query': 'MMLU Score', 'node_types': ['TABLE'], 'paper_id': self.targets['paper']}),
                           ('jump_ref', {'node_id': self.targets['table']}),
                           ('query_table_python', {'table_node_id': self.targets['table'], 'python_code': "result = float(df['Score'].iloc[1] - df['Score'].iloc[0])"}),
                           ('inspect_figure_vlm', {'figure_node_id': self.targets['figure'], 'question': 'Which curve is higher near the right edge?'})]
                if count < len(actions):
                    name, args = actions[count]
                    message = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'call_{count}', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
                else:
                    assert any('result: 5.0' in msg.get('content', '') for msg in payload['messages'])
                    message = {'role': 'assistant', 'content': '<answer>TinyMethod improves by 5. The red curve is higher.</answer><citations>' + json.dumps([self.targets['table'], self.targets['figure'], 'invented::not-visited']) + '</citations>'}
            self.reply({'choices': [{'message': message}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}})
        except Exception as exc:
            type(self).errors.append(str(exc))
            self.reply({'error': str(exc)}, 500)


class LiveDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='scigraph-test-')
        cls.backend = ThreadingHTTPServer(('127.0.0.1', 0), MockBackend)
        cls.backend_thread = threading.Thread(target=cls.backend.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        cls.backend_thread.start()
        cls.backend_url = f'http://127.0.0.1:{cls.backend.server_port}/v1'
        cls.render_calls = []
        def renderer(source, output):
            cls.render_calls.append(str(source))
            output.write_bytes(PNG)
        cls.key = b'deterministic-test-secret-32-bytes'
        cls.app = demo.DemoApp(demo.Config(policy_url=cls.backend_url, vlm_url=cls.backend_url, session_root=Path(cls.temp.name)),
                               secret_factory=lambda: cls.key, image_renderer=renderer)
        cls.server = demo.make_server(cls.app, '127.0.0.1', 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
        cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'
        cls.preset = cls.request('/api/workspace/load_preset', {'paper_ids': [pid for pid, _ in demo.PRESETS]})

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(2)
        cls.backend.shutdown(); cls.backend.server_close(); cls.backend_thread.join(2)
        cls.app.close(); cls.temp.cleanup()

    @classmethod
    def request(cls, path, data=None):
        headers = {'Content-Type': 'application/json'}
        req = Request(cls.url + path, data=None if data is None else json.dumps(data).encode(), headers=headers)
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    @classmethod
    def upload(cls, files, sid=None):
        boundary = 'scigraph-fixture-boundary'
        parts = []
        if sid:
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="session_id"\r\n\r\n{sid}\r\n'.encode())
        for name, content in files:
            parts.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(), content, b'\r\n'])
        parts.append(f'--{boundary}--\r\n'.encode())
        req = Request(cls.url + '/api/workspace/upload', data=b''.join(parts), headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    @staticmethod
    def events(raw):
        events = []
        for block in raw.decode().split('\n\n'):
            if block.strip():
                lines = block.splitlines()
                events.append((lines[0].removeprefix('event: '), json.loads(lines[1].removeprefix('data: '))))
        return events

    def test_health_presets_and_static(self):
        health = self.request('/api/health')
        self.assertTrue(health['policy']['online']); self.assertTrue(health['vlm']['online'])
        self.assertEqual(health['pymupdf_available'], demo.fitz is not None)
        self.assertGreaterEqual(health['active_sessions'], 1)
        presets = self.request('/api/presets')
        self.assertEqual(len(presets['papers']), 5); self.assertEqual(len(presets['questions']), 5)
        training = json.loads((ROOT / 'data/processed/sciroute_train_graph.json').read_text())
        training_ids = {paper['paper_id'] for paper in training['papers']}
        self.assertFalse(training_ids & {paper['paper_id'] for paper in presets['papers']})
        self.assertIn('Directional', next(p['title'] for p in presets['papers'] if p['paper_id'] == '2402.18571'))
        for paper in presets['papers']:
            self.assertTrue((demo.RAW / paper['paper_id']).is_dir())
        for path in ['/', '/static/styles.css', '/static/app.js']:
            with urlopen(self.url + path) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("default-src 'self'", response.headers['Content-Security-Policy'])
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url + '/static/../server.py')
        self.assertEqual(error.exception.code, 404)

    def test_real_preset_graph_inspector_and_figure_png(self):
        data = self.preset; sid = data['session_id']
        self.assertGreater(data['stats']['num_nodes'], 500)
        self.assertGreater(data['stats']['edge_types']['CITES'], 0)
        self.assertGreater(data['stats']['edge_types']['EVALUATES_ON'], 0)
        graph = self.request(f'/api/workspace/{sid}/graph')
        self.assertEqual(graph, data['graph'])
        node_id = '2504.20595::tab:main_nlp'
        node = self.request(f'/api/workspace/{sid}/node/{quote(node_id)}')
        self.assertIn('MMLU', node['parsed_grid'][0])
        self.assertIn('ReasonIR-8B', node['markdown'])
        self.assertNotIn(r'\modelname', node['markdown'])
        figure = self.request(f'/api/workspace/{sid}/node/2402.18571::fig:validation-reward')
        # Optional PDF renderer is injected, while the actual source path resolver/cache/HTTP run.
        with urlopen(self.url + figure['figure_urls'][0]) as response:
            self.assertEqual(response.headers['Content-Type'], 'image/png')
            self.assertEqual(response.read(), PNG)
        with urlopen(self.url + figure['figure_urls'][0]) as response:
            self.assertEqual(response.read(), PNG)
        self.assertEqual(sum(p.endswith('validation_rewards.pdf') for p in self.render_calls), 1)
        for path in [f'/api/workspace/{sid}/figure?path=/etc/passwd', f'/api/workspace/{sid}/figure?node_id=2402.18571::fig:validation-reward&idx=-1']:
            with self.assertRaises(HTTPError):
                urlopen(self.url + path)

    @unittest.skipIf(demo.fitz is None, 'PyMuPDF absent on this interpreter; real PDF decoding unavailable')
    def test_real_pymupdf_render_and_pdf_upload(self):
        app = demo.DemoApp(demo.Config(session_root=Path(self.temp.name) / 'real-pdf'))
        try:
            session = app.session(create=True)
            app.load(session, ['2402.18571'])
            node = session.graph.get_node('2402.18571::fig:validation-reward')
            image = app.image_file(session, node.metadata['image_paths'][0])
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG'))
            with demo.fitz.open() as doc:
                page = doc.new_page(); page.insert_text((50, 50), 'MMLU scientific result on page one.')
                pdf = doc.tobytes()
            uploaded = app.upload(session, [('paper.pdf', pdf)])
            self.assertEqual(len(uploaded), 1)
            page_nodes = session.graph.iter_nodes(paper_id=uploaded[0]['paper_id'])
            self.assertTrue(any(n.node_type.value == 'FIGURE' for n in page_nodes))
        finally:
            app.close()

    def test_upload_tex_tar_zip_and_transactional_path_rejection(self):
        first = self.upload([('single.tex', TEX.encode())])
        sid = first['session_id']
        self.assertEqual(first['stats']['num_papers'], 1)
        second = self.upload([('paper.tar.gz', archive_bytes({'nested/main.tex': TEX.encode(), 'nested/plot.png': PNG})),
                              ('paper.zip', archive_bytes({'main.tex': TEX.encode(), 'plot.png': PNG}, 'zip'))], sid)
        self.assertEqual(second['stats']['num_papers'], 3)
        self.assertEqual(len(second['uploaded']), 2)
        equation = next(n for n in second['graph']['nodes'] if n['node_type'] == 'EQUATION')
        inspected = self.request(f'/api/workspace/{sid}/node/{quote(equation["node_id"])}')
        self.assertIn('a+b', inspected['equation_latex'])
        baseline = second['graph']
        for name, content in [('bad.tar.gz', archive_bytes({'../escape.tex': TEX.encode()})),
                              ('bad.zip', archive_bytes({'/absolute.tex': TEX.encode()}, 'zip')),
                              ('../escape.tex', TEX.encode()),
                              ('evil.tex', TEX.replace(r'\section{Results}', r'\input{/etc/passwd}').encode())]:
            with self.subTest(name=name), self.assertRaises(HTTPError) as error:
                self.upload([(name, content)], sid)
            self.assertEqual(error.exception.code, 400)
            self.assertEqual(self.request(f'/api/workspace/{sid}/graph'), baseline)
        content = io.BytesIO()
        with tarfile.open(fileobj=content, mode='w:gz') as archive:
            info = tarfile.TarInfo('link.tex'); info.type = tarfile.SYMTYPE; info.linkname = '/etc/passwd'; archive.addfile(info)
        with self.assertRaises(HTTPError):
            self.upload([('symlink.tgz', content.getvalue())], sid)
        with patch.object(demo, 'fitz', None), self.assertRaises(HTTPError) as error:
            self.upload([('paper.pdf', b'%PDF-1.4')], sid)
        self.assertIn('PyMuPDF', error.exception.read().decode())
        # Failure after an earlier valid member of the same request rolls back both.
        with self.assertRaises(HTTPError):
            self.upload([('good.tex', TEX.encode()), ('bad.exe', b'bad')], sid)
        self.assertEqual(self.request(f'/api/workspace/{sid}/graph'), baseline)

    def test_full_http_sse_tools_hmac_rag_and_live_first_event(self):
        data = self.upload([('full.tgz', archive_bytes({'main.tex': TEX.encode(), 'plot.png': PNG}))])
        pid = data['uploaded'][0]['paper_id']; sid = data['session_id']
        MockBackend.targets = {'paper': pid, 'table': pid + '::tab:scores', 'figure': pid + '::fig:plot'}
        MockBackend.calls = []; MockBackend.errors = []; MockBackend.gate = threading.Event()
        question = 'Compare MMLU Score in the table using Python, follow its references, and read the colored figure.'
        req = Request(self.url + '/api/ask', data=json.dumps(dict(session_id=sid, question=question, compare_rag=True, max_turns=7)).encode(), headers={'Content-Type': 'application/json'})
        try:
            with urlopen(req, timeout=5) as response:
                self.assertTrue(response.headers['Content-Type'].startswith('text/event-stream'))
                # First event arrives before the intentionally blocked model response.
                first = response.readline() + response.readline() + response.readline()
                self.assertIn(b'event: turn_start', first)
                self.assertNotIn(b'tool_call', first)
                MockBackend.gate.set()
                events = self.events(first + response.read())
        finally:
            MockBackend.gate.set(); MockBackend.gate = None
        self.assertEqual(MockBackend.errors, [])
        names = [name for name, _ in events]
        self.assertNotIn('error', names)
        self.assertEqual(names.count('tool_call'), 4)
        self.assertEqual(names[-2:], ['final_answer', 'rag_result'])
        results = [payload for event, payload in events if event == 'tool_result']
        self.assertTrue(all(result['ok'] for result in results), results)
        self.assertIn('result: 5.0', results[2]['full_result'])
        self.assertTrue(results[1]['traversed_edges'])
        self.assertIn('figure_url', results[3])
        final = next(payload for event, payload in events if event == 'final_answer')
        self.assertTrue(final['hmac_verified']); self.assertTrue(final['format_valid'])
        self.assertEqual(final['unvisited_citations'], ['invented::not-visited'])
        self.assertEqual(set(final['valid_citations']), {pid + '::tab:scores', pid + '::fig:plot'})
        self.assertEqual((final['graph_calls'], final['table_calls'], final['vlm_calls']), (2, 1, 1))
        self.assertAlmostEqual(final['total_cost'], 1.2)
        self.assertEqual(final['total_tokens'], 90)  # 5 policy responses plus 1 real VLM HTTP response.
        envelope = final['trace_envelope']; request_id = envelope['payload']['request_id']
        self.assertTrue(demo.verify_trace(envelope, self.key, request_id, question))
        # Verify byte-for-byte signature parity and reconstruction with the actual veRL adapter.
        from scigraph_rl.rl.verl_tools import sign_tool_trace
        from scigraph_rl.rl.verl_reward_bridge import _trajectory_from_solution_str
        with patch.dict(os.environ, {'SCIGRAPH_TRACE_HMAC_KEY': self.key.decode()}):
            self.assertEqual(json.loads(sign_tool_trace(envelope['payload'])), envelope)
            recovered = _trajectory_from_solution_str('[SCIGRAPH_TOOL_META:' + json.dumps(envelope) + ']', query=question, request_id=request_id)
        self.assertEqual(recovered.visited_nodes, set(final['visited_nodes']))
        self.assertEqual(recovered.total_cost, final['total_cost'])
        tampered = copy.deepcopy(envelope); tampered['payload']['trace']['visited_nodes'].append('invented::not-visited')
        self.assertFalse(demo.verify_trace(tampered, self.key, request_id, question))
        self.assertFalse(demo.verify_trace(envelope, self.key, 'another-request', question))
        self.assertFalse(demo.verify_trace(envelope, b'wrong-key', request_id, question))
        self.assertFalse(demo.verify_trace(envelope, self.key, request_id, 'another question'))
        rag = events[-1][1]
        self.assertIn('differs by 5', rag['answer']); self.assertEqual(rag['total_tokens'], 15)
        self.assertLessEqual(len(rag['retrieved_nodes']), 6)
        self.assertTrue(any('FIGURE' in p['messages'][0]['content'] or 'Two performance curves' in p['messages'][0]['content'] for p in MockBackend.calls if p['messages'][0]['content'] and isinstance(p['messages'][0]['content'], str) and p['messages'][0]['content'].startswith('Answer the scientific')))
        with urlopen(self.url + results[3]['figure_url']) as response:
            self.assertEqual(response.read(), PNG)

    def test_hermes_fallback_budget_and_unknown_token_usage(self):
        session = self.app.session(create=True)
        self.app.upload(session, [('one.tex', TEX.encode())])
        calls = []
        def chat(messages, tools):
            calls.append(copy.deepcopy(messages))
            if tools:
                return {'content': '<tool_call>{"name":"search_nodes","arguments":{"query":"Score"}}</tool_call>'}
            return {'content': '<answer>Budget final.</answer><citations>[]</citations>'}
        with patch.object(self.app, 'chat_factory', lambda: chat):
            events = list(self.app.ask(session, 'Score?', max_turns=1))
        final = events[-1][1]
        self.assertEqual(final['answer'], 'Budget final.')
        self.assertEqual(final['graph_calls'], 1)
        self.assertTrue(any('<tool_response>' in msg.get('content', '') for msg in calls[-1]))
        self.assertIn('Step limit reached', calls[-1][-1]['content'])
        # An injected backend that reports no usage must explicitly record unknown usage.
        def missing(messages, tools):
            record_usage(None)
            return {'content': '<answer>No tool needed.</answer><citations>[]</citations>'}
        with patch.object(self.app, 'chat_factory', lambda: missing):
            final = list(self.app.ask(session, 'Hello'))[-1][1]
        self.assertIsNone(final['total_tokens']); self.assertFalse(final['hmac_verified'])

    def test_max_seven_steps_and_request_isolation(self):
        session = self.app.session(create=True)
        self.app.upload(session, [('budget.tex', TEX.encode())])
        def chat(messages, tools):
            record_usage({'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2})
            if tools:
                return {'tool_calls': [{'id': 'native', 'function': {'name': 'search_nodes', 'arguments': '{"query":"Score"}'}}]}
            return {'content': '<answer>Forced final.</answer><citations>[]</citations>'}
        with patch.object(self.app, 'chat_factory', lambda: chat):
            first = list(self.app.ask(session, 'Score?', max_turns=999))
            second = list(self.app.ask(session, 'Score?', max_turns=1))
        self.assertEqual(sum(event == 'turn_start' for event, _ in first), 7)
        self.assertEqual(first[-1][1]['graph_calls'], 7)
        self.assertEqual(first[-1][1]['total_tokens'], 16)  # 7 exploration + forced final.
        self.assertEqual(second[-1][1]['graph_calls'], 1)
        self.assertNotEqual(first[-1][1]['trace_envelope']['payload']['request_id'], second[-1][1]['trace_envelope']['payload']['request_id'])

    def test_offline_error_and_reset_isolation(self):
        data = self.upload([('reset.tex', TEX.encode())]); sid = data['session_id']
        directory = self.app.session(sid).directory
        with patch.object(self.app, 'chat_factory', lambda: demo.ChatClient('http://127.0.0.1:1/v1', 'policy')):
            request = Request(self.url + '/api/ask', data=json.dumps({'session_id': sid, 'question': 'What is the score?'}).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=5) as response:
                events = self.events(response.read())
            self.assertEqual(events[-1][0], 'error')
            self.assertNotIn('final_answer', [event for event, _ in events])
        reset = self.request('/api/workspace/reset', {'session_id': sid})
        self.assertEqual(reset['stats']['num_nodes'], 0)
        self.assertEqual(list(directory.iterdir()), [])
        self.assertGreater(len(self.request(f'/api/workspace/{self.preset["session_id"]}/graph')['nodes']), 500)
        with self.assertRaises(HTTPError) as error:
            self.request('/api/workspace/reset', {'session_id': '../../etc'})
        self.assertEqual(error.exception.code, 404)

    def test_js_syntax_and_launcher(self):
        if shutil.which('node'):
            result = subprocess.run(['node', '--check', str(ROOT / 'demo/static/app.js')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(['bash', '-n', str(ROOT / 'demo/start_demo.sh')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_frozen_files_untouched(self):
        hashes = json.loads((ROOT / 'tests/live_demo_frozen_sha256.json').read_text())
        self.assertEqual(len(hashes), 8)
        for path, expected in hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)


if __name__ == '__main__':
    unittest.main()
