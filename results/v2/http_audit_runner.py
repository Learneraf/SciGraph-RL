"""Run an unchanged entry script with HTTP status/usage auditing."""
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time
import requests

lock = threading.Lock()
original = requests.sessions.Session.request
audit_path = Path(os.environ['HTTP_AUDIT_PATH'])

def audited(self, method, url, **kwargs):
    start = time.time()
    payload = kwargs.get('json') or {}
    row = {'timestamp': start, 'method': method, 'url': url,
           'model': payload.get('model'), 'max_tokens': payload.get('max_tokens')}
    try:
        response = original(self, method, url, **kwargs)
        row['status_code'] = response.status_code
        try:
            data = response.json()
            row['usage'] = data.get('usage')
            row['finish_reasons'] = [c.get('finish_reason') for c in data.get('choices', [])]
        except ValueError:
            pass
        if response.status_code != 200:
            row['error_body'] = response.text
        return response
    except Exception as exc:
        row['error'] = repr(exc)
        raise
    finally:
        row['elapsed_sec'] = time.time() - start
        with lock, audit_path.open('a') as f:
            f.write(json.dumps(row) + '\n')

requests.sessions.Session.request = audited
script = sys.argv.pop(1)
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
