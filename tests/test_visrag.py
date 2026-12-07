"""CPU-only protocol, metering, statistics and immutable-input regression tests."""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scigraph_rl.baselines.visrag import (VisRAGGenerator,VisRAGRetriever,QUERY_INSTRUCTION,
                                         paper_recall,rank_pages,sha256,weighted_mean_pooling)
from scripts.eval_visrag import frozen_check,bootstrap,summarize


class Array:
    """Small numerical stand-in avoids requiring torch on the host."""
    def __init__(self,values): self.values=values
    def float(self): return self
    @property
    def T(self): return Array(list(map(list,zip(*self.values))))
    def __matmul__(self,other):
        return Array([[sum(a*b for a,b in zip(row,col)) for col in zip(*other.values)] for row in self.values])
    def flatten(self): return Array([v for row in self.values for v in row])
    def tolist(self): return self.values


class VisRAGTests(unittest.TestCase):
    def test_frozen_sha256(self):
        hashes=frozen_check(ROOT)
        self.assertEqual(len(hashes),8)

    def test_official_instruction_and_device_guard(self):
        self.assertEqual(QUERY_INSTRUCTION,'Represent this query for retrieving relevant documents: ')
        from unittest.mock import patch
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'0'}):
            with self.assertRaises(RuntimeError): VisRAGRetriever('fake')

    def test_cosine_ranking_ties_and_page_recall(self):
        pages=[{'paper_id':'a'},{'paper_id':'a'},{'paper_id':'b'},{'paper_id':'c'}]
        ranked=rank_pages(Array([[1.,0.]]),Array([[1.,0.],[1.,0.],[.6,.8],[0.,1.]]),pages,3)
        self.assertEqual([p['paper_id'] for p in ranked],['a','a','b'])
        self.assertAlmostEqual(ranked[2]['score'],.6)
        self.assertEqual(paper_recall(ranked,['a','b','c']),2/3)
        with self.assertRaises(ValueError): rank_pages(Array([[1,0]]),Array([[1,0]]),pages,0)
        with self.assertRaises(ValueError): paper_recall([],[])

    def test_multi_image_request_and_real_usage(self):
        captured=[]
        def transport(payload):
            captured.append(payload)
            return {'id':'actual-response','model':'Qwen2.5-VL-7B-Instruct',
                    'choices':[{'message':{'content':'71.1'},'finish_reason':'stop'}],
                    'usage':{'prompt_tokens':6000,'completion_tokens':4,'total_tokens':6004}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'p.png').write_bytes(b'fixture')
            generator=VisRAGGenerator(root,transport=transport)
            result=generator.generate('Value?', [{'path':'p.png'}]*3)
        self.assertEqual(result['pages_sent'],3)
        self.assertEqual(result['total_tokens'],6004)
        self.assertGreaterEqual(result['generation_latency_sec'],0)
        content=captured[0]['messages'][0]['content']
        self.assertEqual([c['type'] for c in content],['image_url']*3+['text'])
        self.assertNotIn('71.1',content[-1]['text'])
        self.assertEqual(captured[0]['temperature'],0)

    def test_missing_usage_is_not_estimated(self):
        generator=VisRAGGenerator(ROOT,transport=lambda payload:{'usage':{}})
        with self.assertRaisesRegex(ValueError,'server-reported'): generator.generate('q',[])

    def test_cluster_bootstrap_matches_audited_method(self):
        rows=[{'cluster':p,'acc':v} for p,v in [('a',0),('b',1)] for _ in range(20)]
        ci=bootstrap(rows,'acc')
        self.assertEqual((ci['mean'],ci['low'],ci['high'],ci['clusters']),(0.5,0,1,2))
        self.assertEqual(ci,bootstrap(rows,'acc'))
        self.assertIsNone(bootstrap([{'cluster':'a','acc':1}],'acc'))

    def test_official_encode_protocol_with_cpu_model(self):
        try: import torch
        except ImportError: self.skipTest('torch absent on host')
        from types import SimpleNamespace
        captured=[]
        class Model:
            def __call__(self,**kwargs):
                captured.append(kwargs)
                return SimpleNamespace(last_hidden_state=torch.tensor([[[3.,0.],[0.,4.]]]),
                                       attention_mask=torch.tensor([[1,1]]))
        ret=object.__new__(VisRAGRetriever);ret.torch=torch;ret.model=Model();ret.tokenizer='fixture'
        encoded=ret.encode_queries(['example'])
        self.assertEqual(captured[0]['text'],[QUERY_INSTRUCTION+'example'])
        self.assertEqual(captured[0]['image'],[None])
        expected=torch.tensor([[3.,8.]])/math.sqrt(73)
        self.assertTrue(torch.allclose(encoded,expected))
        image=object();ret.encode([image])
        self.assertEqual(captured[1]['text'],[''])
        self.assertEqual(captured[1]['image'],[image])

    def test_official_pooling_numerically_when_torch_available(self):
        try: import torch
        except ImportError: self.skipTest('torch absent on host; protocol source checked separately')
        hidden=torch.tensor([[[1.],[3.],[99.]]]);mask=torch.tensor([[1,1,0]])
        pooled=weighted_mean_pooling(hidden,mask)
        self.assertAlmostEqual(pooled.item(),7/3,places=6)

    def test_corpus_and_results_when_present(self):
        manifest=ROOT/'data/processed/visrag_pages/manifest.json'
        if not manifest.exists(): self.skipTest('Corpus not prepared')
        d=json.loads(manifest.read_text())
        self.assertEqual(d['covered_papers'],40)
        self.assertEqual(len(d['heldout_covered']),9)
        self.assertEqual(d['total_pages'],sum(p['num_pages'] for p in d['papers']))
        self.assertTrue(all(max(p['width'],p['height'])<=1280 for paper in d['papers'] for p in paper['pages']))
        for k in (3,5):
            path=ROOT/f'results/v2/eval_visrag_k{k}_v2.json'
            if not path.exists(): continue
            result=json.loads(path.read_text())
            for name,n in [('sciroute_v2',69),('sciroute_dual_visual_v2',19),('sciroute_vision_mandatory_v2',17)]:
                dataset=result['datasets'][name]; rows=dataset['predictions']
                self.assertEqual(len(rows),n); self.assertIsNone(dataset['summary']['evid_f1'])
                self.assertTrue(all(r['pages_sent']==k and r['evid_f1'] is None for r in rows))
                self.assertTrue(all(r['total_tokens']==r['prompt_tokens']+r['completion_tokens'] for r in rows))
                self.assertAlmostEqual(dataset['summary']['accuracy'],sum(r['acc'] for r in rows)/n)
                self.assertEqual(dataset['summary']['bootstrap']['ci95']['acc'],bootstrap(rows,'acc'))
                self.assertTrue(all(r['paper_recall_at_k']==paper_recall(r['retrieved_pages'],r['gold_paper_ids']) for r in rows))

if __name__=='__main__': unittest.main()
