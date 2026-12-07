"""VisRAG (Yu et al., ICLR 2025): official retrieval + multi-page generation.

Torch/transformers/Pillow are lazy imports so evaluation helpers are host-testable.
Protocol: https://huggingface.co/openbmb/VisRAG-Ret (weighted mean, L2 norm).
"""
from __future__ import annotations
import base64
import gc
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

MODEL_ID = 'openbmb/VisRAG-Ret'
QUERY_INSTRUCTION = 'Represent this query for retrieving relevant documents: '
GEN_PROMPT = ('Answer the question using the provided document page images. '
              'Return only the answer, concisely, without explanation. '
              'For numeric questions return the number; for names or identifiers return the exact name or identifier.\nQuestion: ')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted_mean_pooling(hidden, attention_mask):
    weights = attention_mask * attention_mask.cumsum(dim=1)
    return (hidden * weights.unsqueeze(-1).float()).sum(dim=1) / weights.sum(dim=1).unsqueeze(-1).float()


def paper_recall(pages, gold_papers):
    gold = set(gold_papers)
    if not gold: raise ValueError('Missing gold papers')
    return len({p['paper_id'] for p in pages} & gold)/len(gold)


def rank_pages(query, embeddings, pages, k):
    """Cosine dot products of already unit-normalized official embeddings."""
    if not 0 < k <= len(pages): raise ValueError('Invalid top-k')
    scores = (query.float() @ embeddings.float().T).flatten().tolist()
    indices = sorted(range(len(pages)), key=lambda i: (-scores[i], i))[:k]
    return [dict(pages[i], score=scores[i]) for i in indices]


class VisRAGRetriever:
    def __init__(self, revision, cache_dir='/workspace/.cache/huggingface'):
        # CUDA_VISIBLE_DEVICES refers to the container's original local enumeration.
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
            raise RuntimeError('VisRAG encoding requires container CUDA_VISIBLE_DEVICES=1')
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision,
                             cache_dir=str(Path(cache_dir)/'hub'), trust_remote_code=True, local_files_only=True)
        self.model = AutoModel.from_pretrained(MODEL_ID, revision=revision,
                             cache_dir=str(Path(cache_dir)/'hub'), torch_dtype=torch.bfloat16,
                             trust_remote_code=True, local_files_only=True).to('cuda:0').eval()

    def encode(self, inputs):
        torch = self.torch
        if isinstance(inputs[0], str):
            args = dict(text=inputs, image=[None]*len(inputs), tokenizer=self.tokenizer)
        else:
            args = dict(text=['']*len(inputs), image=inputs, tokenizer=self.tokenizer)
        with torch.inference_mode():
            output = self.model(**args)
            reps = weighted_mean_pooling(output.last_hidden_state, output.attention_mask)
            return torch.nn.functional.normalize(reps,p=2,dim=1).float().cpu()

    def encode_queries(self, questions):
        return self.encode([QUERY_INSTRUCTION+q for q in questions])

    def encode_pages(self, root, pages, cache_path, manifest_hash):
        import torch
        from PIL import Image
        signature = dict(model=MODEL_ID, revision=self.revision, manifest_sha256=manifest_hash,
                         protocol=QUERY_INSTRUCTION, pooling='attention_mask * cumsum(attention_mask); L2')
        cache_path = Path(cache_path)
        if cache_path.exists():
            saved = torch.load(cache_path,map_location='cpu',weights_only=True)
            if saved['signature'] != signature: raise ValueError('Stale page embedding cache')
            if len(saved['embeddings']) != len(pages): raise ValueError('Incomplete page cache')
            return saved['embeddings']
        vectors=[]
        partial=cache_path.with_suffix('.partial.pt')
        if partial.exists():
            saved=torch.load(partial,map_location='cpu',weights_only=True)
            if saved['signature'] != signature: raise ValueError('Stale partial embeddings')
            vectors=list(saved['embeddings'].split(1))
        offset=len(vectors)
        for start in range(offset,len(pages),4):
            images=[]
            try:
                for page in pages[start:start+4]:
                    with Image.open(Path(root)/page['path']) as image:
                        images.append(image.convert('RGB'))
                vectors.extend(self.encode(images).split(1))
            finally:
                for image in images: image.close()
            if len(vectors)%100==0 or len(vectors)==len(pages):
                torch.save(dict(signature=signature,embeddings=torch.cat(vectors)),partial)
                print(f'Embedded {len(vectors)}/{len(pages)} pages',flush=True)
        embeddings=torch.cat(vectors)
        cache_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(signature=signature,pages=pages,embeddings=embeddings),cache_path)
        partial.unlink(missing_ok=True)
        return embeddings

    def close(self):
        del self.model
        del self.tokenizer
        gc.collect()
        self.torch.cuda.empty_cache()
        print(f"Encoder released: allocated={self.torch.cuda.memory_allocated()} reserved={self.torch.cuda.memory_reserved()} bytes",flush=True)


class VisRAGGenerator:
    def __init__(self, root, base_url='http://127.0.0.1:24530/v1',
                 model='Qwen2.5-VL-7B-Instruct', transport=None):
        self.root=Path(root); self.base_url=base_url; self.model=model
        self.transport=transport or self._request

    def _request(self, payload):
        req=urllib.request.Request(self.base_url.rstrip('/')+'/chat/completions',
                data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=240) as response:
            return json.load(response)

    def generate(self, question, pages):
        content=[]
        for page in pages:
            encoded=base64.b64encode((self.root/page['path']).read_bytes()).decode()
            content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+encoded}})
        content.append({'type':'text','text':GEN_PROMPT+question})
        payload={'model':self.model,'messages':[{'role':'user','content':content}],
                 'temperature':0.0,'max_tokens':512,'seed':42}
        start=time.perf_counter(); response=self.transport(payload); elapsed=time.perf_counter()-start
        usage=response.get('usage') or {}
        keys=('prompt_tokens','completion_tokens','total_tokens')
        if any(not isinstance(usage.get(k),int) for k in keys):
            raise ValueError('Missing server-reported usage; refuse incomplete evaluation')
        choice=response['choices'][0]
        return {'pred_answer':choice['message']['content'],'generation_latency_sec':elapsed,
                'pages_sent':len(pages),'vlm_calls':1,'token_usage_complete':True,
                **{k:usage[k] for k in keys},'response_id':response.get('id'),
                'response_model':response.get('model'),'finish_reason':choice.get('finish_reason'),
                'request_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),
                'response':response}
