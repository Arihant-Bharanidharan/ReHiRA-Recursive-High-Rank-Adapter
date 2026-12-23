import json
from pathlib import Path
R=Path(__file__).resolve().parents[2]/'results/natural_selection'
def main():
 d=json.loads((R/'TOURNAMENT.json').read_text()); l=json.loads((R/'CANDIDATE_LEDGER.json').read_text()); c=json.loads((R/'CHAMPION.json').read_text())
 assert len(l)==15 and len(d['finalists'])==3
 assert c['champion']=='phase2_core' and c['immutable_reference']
 assert all(not r['ensemble'] and r['architecture_preserved'] for r in d['screen_rows']+d['confirmation'])
 assert len(d['confirmation'])==15
 print('Natural Selection checks passed')
if __name__=='__main__':main()
