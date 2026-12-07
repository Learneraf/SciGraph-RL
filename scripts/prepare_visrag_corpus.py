"""Download official PDFs on the host, render every page in the shared container.

Host: python3 scripts/prepare_visrag_corpus.py --root "$PWD" --download-only
Container: /opt/conda/bin/python scripts/prepare_visrag_corpus.py --render-only
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_pdf(root, pid):
    dest=root/'data/raw/arxiv_pdfs'/f'{pid}.pdf'; url=f'https://arxiv.org/pdf/{pid}.pdf'
    receipt=dest.with_suffix('.source.json')
    if dest.exists():
        if not receipt.exists():
            receipt.write_text(json.dumps({'url':url,'source':'official_arxiv','download_errors':[],
                                          'pdf_sha256':sha256(dest)},indent=2)+'\n')
        return
    temp=dest.with_suffix('.download'); errors=[]; source='official_arxiv'
    for attempt in range(3):
        result=subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time','120',
                               '-o',str(temp),url],capture_output=True,text=True)
        if result.returncode==0 and temp.read_bytes().startswith(b'%PDF'): break
        errors.append(result.stderr or 'Not a PDF')
    else:
        source='local_tinytex_fallback'
        build=root/'.cache/visrag_tex'/pid
        shutil.copytree(root/'data/raw/arxiv_papers'/pid,build,dirs_exist_ok=True)
        candidates=[p for p in build.rglob('*.tex') if '\\documentclass' in p.read_text(errors='replace')]
        if not candidates: raise RuntimeError(f'No TeX entry point for {pid}: {errors}')
        main=sorted(candidates,key=lambda p:(p.name not in ('main.tex','paper.tex'),len(str(p))))[0]
        engine='/home/metax/.TinyTeX/bin/x86_64-linux/pdflatex'
        with (build/'compile.log').open('w') as log:
            for _ in range(3):
                subprocess.run([engine,'-interaction=nonstopmode',main.name],cwd=main.parent,stdout=log,check=False)
        shutil.copyfile(main.with_suffix('.pdf'),temp)
    temp.replace(dest)
    receipt.write_text(json.dumps({'url':url,'source':source,'download_errors':errors,
                                  'pdf_sha256':sha256(dest)},indent=2)+'\n')
    print(f'{pid}: PDF verified header ({dest.stat().st_size} bytes)',flush=True)


def prepare(root, download_only=False, render_only=False):
    papers=json.loads((root/'data/processed/sciroute_graph.json').read_text())['papers']
    heldout=sorted({p for line in (root/'data/processed/sciroute_test_v2.jsonl').read_text().splitlines()
                    for p in json.loads(line)['paper_ids']})
    pdfdir=root/'data/raw/arxiv_pdfs';pdfdir.mkdir(parents=True,exist_ok=True)
    pagesdir=root/'data/processed/visrag_pages';pagesdir.mkdir(parents=True,exist_ok=True)
    if not render_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda p:download_pdf(root,p['paper_id']),papers))
    if download_only:return
    import fitz
    records=[]
    for paper in sorted(papers,key=lambda p:p['paper_id']):
        pid=paper['paper_id'];pdf=pdfdir/f'{pid}.pdf';receipt=json.loads(pdf.with_suffix('.source.json').read_text())
        assert sha256(pdf)==receipt['pdf_sha256']
        outdir=pagesdir/pid;outdir.mkdir(exist_ok=True);page_records=[]
        with fitz.open(pdf) as doc:
            assert len(doc)>0
            for i,page in enumerate(doc):
                scale=min(2,1280/max(page.rect.width,page.rect.height))
                pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
                target=outdir/f'page_{i+1:04d}.png';pix.save(target)
                page_records.append({'paper_id':pid,'page_number':i+1,'path':str(target.relative_to(root)),
                                     'sha256':sha256(target),'width':pix.width,'height':pix.height})
        records.append(dict(receipt,paper_id=pid,pdf_path=str(pdf.relative_to(root)),
                            num_pages=len(page_records),pages=page_records))
        print(f'{pid}: {len(page_records)} rendered pages; {len(records)}/{len(papers)} papers',flush=True)
    manifest={'graph_sha256':sha256(root/'data/processed/sciroute_graph.json'),
              'render':{'dpi':144,'max_side':1280,'library':'PyMuPDF','version':fitz.VersionBind},
              'expected_papers':len(papers),'covered_papers':len(records),'heldout_papers':heldout,
              'heldout_covered':sorted(set(heldout)&{r['paper_id'] for r in records}),
              'total_pages':sum(r['num_pages'] for r in records),'papers':records}
    assert len(records)==40 and len(manifest['heldout_covered'])==9
    (pagesdir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/workspace'))
    group=p.add_mutually_exclusive_group();group.add_argument('--download-only',action='store_true')
    group.add_argument('--render-only',action='store_true');args=p.parse_args()
    prepare(args.root,args.download_only,args.render_only)
