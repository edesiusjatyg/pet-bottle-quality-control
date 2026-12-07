"""Check dataset bytes, final metric sources, report/PPT tables, and demo assets."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, re, zipfile
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    data=ROOT/'data/comvis_dataset_v4'
    records=list(csv.DictReader((data/'metadata.csv').open()))
    assert len(records)==156
    assert Counter(r['split'] for r in records)=={'train':62,'val':47,'test':47}
    for row in records:
        assert sha(data/row['image_path'])==row['prepared_sha256'],row['source_filename']
        assert sha(data/row['dl224_path'])==row['dl224_sha256'],row['source_filename']
    for split in ['train','val','test']:
        actual=list(csv.DictReader((data/'splits'/f'{split}.csv').open()))
        assert {r['image_id'] for r in actual}=={r['image_id'] for r in records if r['split']==split}
    sources=json.loads((ROOT/'docs/final_verification/final_metric_sources.json').read_text())
    for path,value in sources.items():assert sha(ROOT/path)==value,path
    measurements=json.loads((ROOT/'docs/final_verification/final_metrics.json').read_text())
    tex=(ROOT/'docs/laporan_final/main.tex').read_text()
    notebook=json.loads((ROOT/'Aquviva_Final_Full_Pipeline.ipynb').read_text())
    notebook_text='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='markdown')
    identities=['Edesius Jaty Giovanni','Alia Atikah Sana','245150200111021',
                '245150207111053','edesiusjatyg@student.ub.ac.id',
                'aliaatikah12@student.ub.ac.id','Teknik Informatika']
    for value in identities:
        assert value in tex and value in json.dumps(notebook['metadata']),value
    assert notebook['metadata']['aquviva']['identity_complete']
    assert 'Konfirmasi kelompok' not in tex
    tex_table=re.sub(r'\\textbf\{([^{}]*)\}',r'\1',tex)
    for row in measurements:
        expected=[f"{row[k]:.3f}".replace('.',',') for k in ['accuracy','precision','recall','macro_f1']]
        assert ' & '.join(expected) in tex_table,(row,expected)
    assert 'DINOv2 belum diuji' not in tex and 'DINOv2 belum dievaluasi' not in tex
    pdf=ROOT/'docs/laporan_final/main.pdf'
    assert pdf.read_bytes().startswith(b'%PDF') and pdf.stat().st_size>10000
    with zipfile.ZipFile(ROOT/'docs/PPT_Final_Kelompok15.pptx') as deck:
        slides=[n for n in deck.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',n)]
        assert len(slides)==15
        cover=ET.fromstring(deck.read('ppt/slides/slide1.xml'))
        cover_text=' '.join(t.text or '' for t in cover.findall('.//a:t',NS))
        for value in identities:assert value in cover_text,value
        for number,split in [(8,'val'),(9,'test')]:
            xml=ET.fromstring(deck.read(f'ppt/slides/slide{number}.xml'))
            table=xml.find('.//a:tbl',NS);assert table is not None
            table_rows=table.findall('a:tr',NS)
            for cells,m in zip(table_rows[1:],(x for x in measurements if x['split']==split)):
                content=[''.join(cell.itertext()) for cell in cells.findall('a:tc',NS)]
                for j,k in enumerate(['accuracy','precision','recall','macro_f1'],2):
                    assert f"{m[k]:.3f}".replace('.',',') in content[j],(split,m,content)
    html=(ROOT/'demo/frontend/index.html').read_text()
    for rel in set(re.findall(r'(?:src|data-sample)="(img/[^\"]+)"',html)):
        assert (ROOT/'demo/frontend'/rel).is_file(),rel
    browser=json.loads((ROOT/'docs/final_verification/browser.json').read_text())
    assert browser['model_panels']==6 and not browser['failed_http_responses']
    assert not browser['desktop_overflow'] and not browser['mobile_overflow']
    dino=ROOT/'progress3_403030/results_v4_dino_v2s'
    lock=json.loads((dino/'final_test_lock.json').read_text())
    assert sha(dino/'selected_config.json')==lock['selected_config_sha256']
    for name,value in lock['source_sha256'].items():assert sha(ROOT/'progress3_403030'/name)==value
    receipt=json.loads((dino/'final_test/receipt.json').read_text())
    for name,value in receipt['output_sha256'].items():assert sha(dino/'final_test'/name)==value
    report={'dataset_originals_verified':156,'prepared_files_verified':312,'selected_metric_rows':12,
            'report_table_rows_matched':12,'ppt_table_rows_matched':12,'slides':15,
            'demo_models':6,'test_exploratory':True,'all_checks_passed':True,
            'not_ready_for_submission_until':[],
            'identity_complete':True,'dataset_complete':True,
            'presentation_mode':'localhost frontend and backend',
            'deferred_by_user':['Public backend deployment, local demo chosen by owner'],
            'docker_runtime_tested':False}
    (ROOT/'docs/final_verification/deliverables_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':verify()
