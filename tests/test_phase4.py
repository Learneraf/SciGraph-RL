"""Phase 4 scientific validity and reproducibility regressions; CPU/mock HTTP only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scigraph_rl.baselines.b1_text_rag import FlatTextRAGBaseline, FullTextRAGBaseline
from scigraph_rl.baselines.llm_client import (OpenAICompatibleChatClient, MeteredVLMClient,
                                             record_usage, track_usage)
from scigraph_rl.env.graph_env import StepRecord, TrajectoryRecord
from scigraph_rl.env.vlm_client import DiskCachedVLMClient, OpenAICompatibleVLMClient
from scigraph_rl.graph.latex_macros import (parse_macros, expand_macros, clean_expanded,
    expanded_grid, numeric_table_slices, require_same_metric)
from scigraph_rl.graph.retriever import HybridNodeRetriever
from scigraph_rl.graph.schema import GraphNode, NodeType
from scigraph_rl.graph.store import SciHeteroGraph
from scigraph_rl.reward.reward_fn import RewardConfig
from scigraph_rl.survey.synthesizer import (compact_evidence_cards, stage2_messages,
    prompt_token_upper_bound, verify_survey_claims, SurveySynthesizer)
from scripts.build_sciroute_v2 import (read_jsonl, audit_test_items, build_dual_items,
    verify_table_item, text_nonleakage, pixel_observation, MAIN)
from scripts.build_ood_eval_graphs import build_paperscope_graph_v2, build_paperscope_ood_v2
from scripts.eval_benchmarks import (_extract_ranked_papers, _run_one_item,
                                     _eval_dataset, build_provenance, m3sciqa_answer_metrics)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'


def fixture():
    graph = SciHeteroGraph()
    for index, kind in enumerate([NodeType.PAPER, NodeType.SECTION, NodeType.PARAGRAPH,
                                  NodeType.TABLE, NodeType.EQUATION, NodeType.FIGURE]):
        graph.add_node(GraphNode(f'p{index}::node', kind, f'p{index}', title='quasar', text='quasar ' + kind.value))
    return graph


class TestPhase4ScientificDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = SciHeteroGraph.load_json(DATA / 'sciroute_graph.json')
        cls.v2 = read_jsonl(DATA / 'sciroute_test_v2.jsonl')

    def test_frozen_files_unchanged(self):
        manifest = json.loads((ROOT / 'artifacts/phase4/frozen_sha256.json').read_text())
        self.assertEqual(len(manifest), 8)
        for path, expected in manifest.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)

    def test_macro_parser_nested_def_and_comments(self):
        macros = parse_macros(r'''
        \def\base{ReasonIR}
        \newcommand{\modelname}[0]{\textsc{\base-8B}\xspace}
        \newcommand{\wrap}[1]{\textbf{#1}}
        % \def\base{wrong}
        ''')
        self.assertEqual(clean_expanded(r'\wrap{\modelname}', macros), 'ReasonIR-8B')
        self.assertEqual(expand_macros(r'\modelnames', macros), r'\modelnames')
        cyclic = parse_macros(r'\def\a{\b}\def\b{\a}')
        self.assertLess(len(expand_macros(r'\a', cyclic)), 10)

    def test_main_nlp_macro_expansion_and_composite_conditions(self):
        node = self.graph.get_node(MAIN)
        grid = expanded_grid(node)
        self.assertIn(['ReasonIR-8B', 'Reason-query', '75.6', '35.4'], grid)
        slices = {s['metric_col']: s for s in numeric_table_slices(node)}
        for metric, winner, value in [('MMLU','ReasonIR-8B',75.6), ('GPQA','ReasonIR-8B',38.4)]:
            rows = slices[metric]['records']
            self.assertEqual(rows[0]['name'], winner)
            self.assertEqual(rows[0]['value'], value)
            grit = [r for r in rows if r['name'] == 'GRIT-7B']
            self.assertEqual(len(grit), 2)
            self.assertEqual(len({r['row_key'] for r in grit}), 2)
        self.assertEqual(node.metadata['parsed_grid'][5][0], r'\modelname')  # in-memory input also unchanged

    def test_cross_metric_rejection_in_both_builders(self):
        self.assertEqual(require_same_metric('MMLU', 'mmlu.'), 'mmlu')
        for a,b in [('ARC','MMLU'), ('Avg.','MMLU'), ('MMLU-Pro','MMLU'), ('Recall@10','Recall@100')]:
            with self.assertRaises(ValueError):
                require_same_metric(a,b)
        from scripts.build_sciroute_qa import _generate_split_items, frozen_paper_split, build_train_subgraph
        train, test = frozen_paper_split(self.graph, DATA / 'sciroute_test.jsonl')
        induced = build_train_subgraph(self.graph, train, test)
        for item in _generate_split_items(induced, train, 'train'):
            if item['category'] == 'L2_cross_paper_table':
                a,b = item['table_specs']
                require_same_metric(a['metric_col'],b['metric_col'])

    def test_all_table_gold_answers_audited_and_errata_complete(self):
        original = read_jsonl(DATA / 'sciroute_test.jsonl')
        self.assertEqual(self.v2, audit_test_items(self.graph, original))
        self.assertEqual(len(self.v2),69)
        self.assertEqual({p for r in original for p in r['paper_ids']}, {p for r in self.v2 for p in r['paper_ids']})
        self.assertEqual(len({p for r in self.v2 for p in r['paper_ids']}),9)
        by_id = {r['sample_id']:r for r in self.v2}
        self.assertEqual(by_id['test_tab_max_35']['answer'],'ReasonIR')
        self.assertEqual(by_id['test_tab_max_37']['answer'],'ReasonIR')
        self.assertEqual(by_id['test_l2tab_64']['answer'],'4.7')
        self.assertEqual(by_id['test_l2tab_64']['verification']['facts'][1]['value'],74.7)
        for item in self.v2:
            verify_table_item(self.graph,item)
            if any(self.graph.get_node(n).node_type == NodeType.TABLE for n in item['gold_nodes']):
                self.assertIn('verification', item)
        errata = json.loads((DATA / 'sciroute_v2_errata.json').read_text())
        logged = {c['sample_id'] for c in errata['changes'] if c['dataset']=='sciroute_test'}
        self.assertEqual(logged,{a['sample_id'] for a,b in zip(original,self.v2) if a!=b})
        for change in errata['changes']:
            self.assertTrue(change['reasons'])
            self.assertTrue(change['changed_fields'])

    def test_dual_visual_unique_conditions_and_figure_table_agreement(self):
        items = read_jsonl(DATA / 'sciroute_test_dual_visual_v2.jsonl')
        self.assertEqual(items,build_dual_items(self.graph))
        self.assertEqual(len({r['question'] for r in items}),len(items))
        # Values independently read from fig1b, deliberately excluding conflicting GPQA bars.
        chart = {'MMLU':{'Closed-book':71.1,'GRIT-7B':74.7,'ReasonIR-8B':75.6},
                 'GPQA':{'Closed-book':31.3,'Search Engine':33.8}}
        for item in items:
            verify_table_item(self.graph,item)
            self.assertIn('Query Type:',item['question'])
            self.assertEqual(item['alternative_gold_nodes'],[[item['figure_node_id']]])
            if item['verification']['operation'] != 'argmax':
                for f in item['verification']['facts']:
                    self.assertEqual(f['value'],chart[f['metric']][f['name']])

    def test_vision_gold_verified_from_pixels_and_no_text_leakage(self):
        items = read_jsonl(DATA / 'sciroute_test_vision_mandatory_v2.jsonl')
        self.assertGreaterEqual(len(items),16)
        self.assertGreaterEqual(len({p for r in items for p in r['paper_ids']}),3)
        self.assertEqual(len({r['question'] for r in items}),len(items))
        for item in items:
            verification = item['visual_verification']
            source = ROOT / item['image_path']
            self.assertIn(source.suffix,{'.pdf','.png'})
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),verification['source_sha256'])
            image = ROOT / verification['render_path']
            self.assertEqual(hashlib.sha256(image.read_bytes()).hexdigest(),verification['render_sha256'])
            self.assertEqual(pixel_observation(image,verification['bbox_px'],verification['kind'])['answer'],item['answer'])
            self.assertTrue(text_nonleakage(self.graph,item)['passed'],item['sample_id'])
        # A counterexample must fail the checker, rather than accepting every record.
        fake = SciHeteroGraph()
        fake.add_node(GraphNode('x::p',NodeType.PARAGRAPH,'x',text='The topk=1 line is blue.'))
        self.assertFalse(text_nonleakage(fake,dict(answer='blue',paper_ids=['x'],visual_subject='topk=1'))['passed'])


class TestPhase4RetrievalAndMetrics(unittest.TestCase):
    def test_paperscope_graph_only_reads_corpus_and_ignores_annotation_fields(self):
        source = inspect.getsource(build_paperscope_graph_v2)
        for forbidden in ['reasoning_corpus_1','answer_docs_links','source_paper_obj']:
            self.assertNotIn(forbidden,source)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            path = Path(tmp) / 'corpus_1.jsonl'
            rows = [dict(id='z',title='Learning Efficient Quasar Models', source_paper_obj={'secret':'poison'}),
                    dict(id='a',title='Efficient Quasar Retrieval', answer_docs_links=['leak'])]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            reads=[]
            original = Path.read_text
            def guarded(p,*args,**kwargs):
                reads.append(p)
                self.assertEqual(p,path)
                return original(p,*args,**kwargs)
            with patch.object(Path,'read_text',guarded):
                graph = build_paperscope_graph_v2(path)
            self.assertEqual(reads,[path])
            payload=json.dumps(graph.to_dict())
            self.assertNotIn('poison',payload)
            self.assertNotIn('secret',payload)
            self.assertNotIn('leak',payload)
            self.assertEqual({n.title for n in graph.iter_nodes([NodeType.BENCHMARK])},{'efficient','quasar'})
            rows = [{k:r[k] for k in ['id','title']} for r in rows]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            self.assertEqual(graph.to_dict(),build_paperscope_graph_v2(path).to_dict())
        frozen = read_jsonl(DATA / 'ood_paperscope_test.jsonl')
        self.assertEqual(frozen,read_jsonl(DATA / 'ood_paperscope_test_v2.jsonl'))
        self.assertEqual(len(frozen),40)
        materialized=SciHeteroGraph.load_json(DATA / 'ood_paperscope_graph_v2.json')
        rebuilt=build_paperscope_graph_v2(ROOT / 'data/benchmarks/paperscope/corpus_1.jsonl')
        self.assertEqual(materialized.to_dict(),rebuilt.to_dict())
        self.assertEqual(len(materialized.list_papers()),500)

    def test_chronological_retrieval_citations_and_failure_exclusion(self):
        traj=TrajectoryRecord('query')
        traj.record_step(StepRecord(1,'search_nodes',{},'',True,.05,['z::p','m::p','z::p']))
        traj.record_step(StepRecord(2,'expand_graph',{},'',False,.05,['bad::p']))
        traj.record_step(StepRecord(3,'search_nodes',{},'',True,.05,['a::p','m::other']))
        traj.cited_nodes=['m::other','z::p']
        self.assertEqual(traj.visited_nodes_ordered,['z::p','m::p','a::p','m::other'])
        self.assertEqual(_extract_ranked_papers(traj),['m','z','a'])
        traj.visited_nodes_ordered=[]
        self.assertEqual(_extract_ranked_papers(traj),['m','z','a'])  # legacy step-order fallback

    def test_m3_split_metrics_no_denominator_mixing(self):
        rows=[dict(answer_type='exact',acc=0,exact_match=0,token_f1=.5),
              dict(answer_type='exact',acc=1,exact_match=1,token_f1=1),
              dict(answer_type='token_f1',acc=.25,exact_match=0,token_f1=.25)]
        metrics=m3sciqa_answer_metrics(rows)
        self.assertEqual(metrics['mixed_answer_score'],.4167)
        self.assertEqual(metrics['accuracy'],metrics['mixed_answer_score'])
        self.assertEqual((metrics['exact_count'],metrics['exact_match_acc']),(2,.5))
        self.assertEqual((metrics['token_f1_count'],metrics['token_f1_open']),(1,.25))
        self.assertEqual(metrics['token_f1'],.5833)
        empty=m3sciqa_answer_metrics([])
        self.assertIsNone(empty['exact_match_acc'])
        self.assertIsNone(empty['token_f1_open'])

    def test_b1_fulltext_covers_all_types_without_traversal(self):
        graph=fixture()
        graph.get_node('p5::node').metadata['vector_texts'] = 'hidden scientific legend label'
        chat=lambda *_: {'content':'<answer>quasar</answer><citations>[]</citations>'}
        with patch.object(graph,'get_outgoing',side_effect=AssertionError('No traversal')):
            old=FlatTextRAGBaseline(graph,chat,top_k=20).run('quasar')
            new=FullTextRAGBaseline(graph,chat,top_k=20).run('quasar')
        self.assertEqual(len(old.visited_nodes),2)
        self.assertEqual(len(new.visited_nodes),6)
        self.assertEqual({graph.get_node(n).node_type for n in new.visited_nodes},
                         {NodeType.PAPER,NodeType.SECTION,NodeType.PARAGRAPH,NodeType.TABLE,NodeType.EQUATION,NodeType.FIGURE})
        self.assertEqual(len(new.steps),1)
        self.assertIn('hidden scientific legend label',new.steps[0].observation)


class TestPhase4Reproducibility(unittest.TestCase):
    def test_actual_usage_and_latency_are_thread_local_and_unknown_is_null(self):
        client=OpenAICompatibleChatClient()
        def response(*args,**kwargs):
            time.sleep(.003)
            return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'usage':{'prompt_tokens':7,'completion_tokens':3,'total_tokens':10},
                'choices':[{'message':{'content':'<answer>quasar</answer><citations>[]</citations>'}}]})
        graph=fixture()
        item=dict(question='quasar',sample_id='q',category='exact',answer='quasar')
        with patch('scigraph_rl.baselines.llm_client.requests.post',side_effect=response):
            with ThreadPoolExecutor(max_workers=3) as pool:
                results=list(pool.map(lambda _: _run_one_item('b1_fulltext',graph,HybridNodeRetriever(graph),None,client,item,2),range(6)))
        for _,traj in results:
            self.assertEqual((traj.prompt_tokens,traj.completion_tokens,traj.total_tokens),(7,3,10))
            self.assertGreaterEqual(traj.latency_sec,.003)
            self.assertEqual(traj.vlm_latency_sec,0)
        missing=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'choices':[{'message':{'content':'ok'}}]})
        with patch('scigraph_rl.baselines.llm_client.requests.post',return_value=missing):
            _,traj=_run_one_item('b1',graph,HybridNodeRetriever(graph),None,client,item,2)
        self.assertIsNone(traj.total_tokens)
        self.assertFalse(traj.token_usage_complete)
        self.assertGreater(client.last_metrics['latency_sec'],0)

    def test_vlm_usage_latency_and_cache_hits(self):
        class VLM:
            def inspect_figure(self,image_paths,caption,query):
                time.sleep(.003)
                record_usage({'prompt_tokens':11,'completion_tokens':2,'total_tokens':13})
                return 'blue'
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            cached=DiskCachedVLMClient(VLM(),Path(tmp)/'cache.jsonl')
            metered=MeteredVLMClient(cached)
            with track_usage() as usage:
                for _ in range(2):
                    self.assertEqual(metered.inspect_figure(['figure.png'],'caption','query'),'blue')
            self.assertEqual((usage.requests,usage.total_tokens),(1,13))
            self.assertGreaterEqual(usage.vlm_latency_sec,.003)
            self.assertEqual(cached.cache_hits,1)
        # Verify real API adapter consumes server usage without loading a model.
        response=SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:{
            'usage':{'prompt_tokens':19,'completion_tokens':4,'total_tokens':23},
            'choices':[{'message':{'content':'blue'}}]})
        with patch('scigraph_rl.env.vlm_client._encode_image_data_url',return_value='data:image/png;base64,AA=='), \
             patch('scigraph_rl.env.vlm_client.requests.post',return_value=response), track_usage() as usage:
            self.assertEqual(OpenAICompatibleVLMClient().inspect_figure(['fig.pdf'],'cap','color'),'blue')
        self.assertEqual(usage.total_tokens,23)

    def test_eval_summary_and_provenance(self):
        graph=fixture()
        client=OpenAICompatibleChatClient()
        item=dict(sample_id='q',category='m3sciqa_figure',question='quasar',answer='quasar',answer_type='exact')
        response=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'usage':{'prompt_tokens':9,'completion_tokens':2,'total_tokens':11},
            'choices':[{'message':{'content':'<answer>quasar</answer><citations>[]</citations>'}}]})
        with patch('scigraph_rl.baselines.llm_client.requests.post',return_value=response):
            result=_eval_dataset('m3sciqa','b1',graph,[item],None,client,RewardConfig(),2,1)
        summary=result['summary']
        self.assertEqual(summary['exact_count'],1)
        self.assertEqual(summary['exact_match_acc'],1)
        self.assertEqual(summary['avg_total_tokens'],11)
        self.assertGreater(summary['avg_latency_sec'],0)
        self.assertEqual(result['predictions'][0]['total_tokens'],11)
        args=SimpleNamespace(checkpoint_path=Path('checkpoints/policy'),model='policy',reward_config=ROOT/'configs/reward_ours.yaml',max_turns=6,workers=4)
        provenance=build_provenance(args,{'sciroute_v2':DATA/'sciroute_test_v2.jsonl'})
        for key in ['git_commit','git_dirty','command','checkpoint_path','model','reward_config','max_turns','workers','dataset_sha256','timestamp_utc']:
            self.assertIn(key,provenance)
        self.assertEqual(provenance['dataset_sha256']['sciroute_v2'],hashlib.sha256((DATA/'sciroute_test_v2.jsonl').read_bytes()).hexdigest())
        self.assertEqual(provenance['checkpoint_path'],'checkpoints/policy')

    def test_cli_routes_all_v2_datasets_and_writes_top_level_provenance(self):
        from scripts.eval_benchmarks import main
        datasets = ['sciroute_v2', 'sciroute_dual_visual_v2', 'sciroute_vision_mandatory_v2', 'paperscope_v2']
        routed = []
        def fake_eval(name, method, graph, items, *args):
            routed.append((name, method, len(items)))
            return {'summary': {'num_samples': len(items)}, 'predictions': []}
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as tmp:
            output = Path(tmp) / 'eval.json'
            argv = ['eval_benchmarks.py', '--method', 'b1_fulltext', '--datasets', ','.join(datasets),
                    '--data-dir', str(DATA), '--reward-config', str(ROOT / 'configs/reward_ours.yaml'),
                    '--checkpoint-path', '/workspace/checkpoints/policy', '--vlm-cache', str(Path(tmp)/'cache.jsonl'),
                    '--out-path', str(output)]
            # Test actual CLI parsing/routing/serialization, without any model HTTP.
            with patch.object(sys, 'argv', argv), patch('scripts.eval_benchmarks._eval_dataset', side_effect=fake_eval), \
                 patch('scripts.eval_benchmarks.SciHeteroGraph.load_json', side_effect=lambda _: fixture()):
                main()
            payload = json.loads(output.read_text())
        self.assertEqual(set(payload['datasets']), set(datasets))
        self.assertEqual([n for n, _, _ in routed], datasets)
        self.assertEqual([n for _, _, n in routed], [69, 19, 17, 40])
        self.assertEqual(payload['provenance']['checkpoint_path'], '/workspace/checkpoints/policy')
        self.assertEqual(len(payload['provenance']['dataset_sha256']), 8)

    def test_grpo_parameterization_and_shell_syntax(self):
        text=(ROOT/'scripts/run_grpo_train.sh').read_text()
        for required in ['SEED="${SEED:-42}"','VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"',
                         'TEST_FREQ="${TEST_FREQ:-12}"','data.seed="${SEED}"',
                         'actor_rollout_ref.actor.data_loader_seed="${SEED}"',
                         'trainer.val_before_train="${VAL_BEFORE_TRAIN}"','trainer.test_freq="${TEST_FREQ}"']:
            self.assertIn(required,text)
        subprocess.run(['bash','-n',str(ROOT/'scripts/run_grpo_train.sh')],check=True)


class TestPhase4Survey(unittest.TestCase):
    def test_compact_real_nine_paper_prompt_and_title_only_not_findings(self):
        from scripts.run_survey_demo import TEST_PAPER_IDS
        graph=SciHeteroGraph.load_json(DATA/'sciroute_graph.json')
        synth=SurveySynthesizer(graph)
        cards=[]
        for pid in TEST_PAPER_IDS:
            tables=[n for n in graph.iter_nodes([NodeType.TABLE],paper_id=pid) if n.metadata.get('parsed_grid')]
            node=tables[0] if tables else graph.iter_nodes([NodeType.PARAGRAPH],paper_id=pid)[0]
            card=synth._build_card(node)
            card['observations']=[dict(ok=True,tool_name='search_nodes',observation='verbose trace '*20000)]
            cards.extend([card,deepcopy(card)])
        compact=compact_evidence_cards(cards)
        self.assertEqual({c['paper_id'] for c in compact},set(TEST_PAPER_IDS))
        self.assertLessEqual(prompt_token_upper_bound(stage2_messages(compact)),6000)
        self.assertEqual(len({c['node_id'] for c in compact}),len(compact))
        self.assertNotIn('verbose trace',json.dumps(compact))
        main=synth._build_card(graph.get_node(MAIN))
        expanded=compact_evidence_cards([main])
        self.assertNotIn(r'\modelname',json.dumps(expanded))
        self.assertNotIn(r'\reasonq',json.dumps(expanded))
        card=dict(node_id='p::tab',title='Experimental results',node_type='TABLE',
                  parsed_grid=[['Method','Score'],['Beta','20']])
        title=verify_survey_claims('Experimental results [p::tab]',[card])
        self.assertEqual(title['substantive_claims'],0)
        self.assertEqual(title['heading_count'],1)
        self.assertFalse(title['passed'])
        claim=verify_survey_claims('Experimental results [p::tab]\nBeta scores 20 [p::tab].',[card])
        self.assertEqual(claim['substantive_claims'],1)
        self.assertTrue(claim['passed'])
        empty_cite=verify_survey_claims('- [p::tab]',[card])
        self.assertFalse(empty_cite['passed'])
        self.assertIn('empty_claim_only',empty_cite['diagnostics'][0]['errors'])

    def test_stage2_completion_budget_is_4096(self):
        text=(ROOT/'scripts/run_survey_demo.py').read_text()
        self.assertIn('max_tokens=4096',text)
        self.assertNotIn('max_tokens=8192',text)


if __name__ == '__main__':
    unittest.main()
