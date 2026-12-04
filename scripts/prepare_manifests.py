"""Install private patient mappings after verifying checkpoint provenance locally."""
import argparse,csv
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--private-manifest',required=True,help='Original verified manifest_candidates.csv; keep private')
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
with open(a.private_manifest,newline='',encoding='utf-8-sig') as f:
    records=list(csv.DictReader(f))
lookup={}
for r in records:
    key=(int(r['forget_index']),r['method'],r['checkpoint_path'])
    if key in lookup: raise ValueError('Duplicate private manifest key')
    lookup[key]=r['expected_patient']
for template in sorted((root/'experiments').glob('*/manifest_template.csv')):
    with template.open(newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        key=(int(r['forget_index']),r['method'],r['checkpoint_path'])
        r['expected_patient']=lookup[key]
        if not r['expected_patient'].strip(): raise ValueError('Missing verified patient mapping')
    target=template.with_name('manifest_candidates.csv')
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Installed private manifest:',target.relative_to(root))
