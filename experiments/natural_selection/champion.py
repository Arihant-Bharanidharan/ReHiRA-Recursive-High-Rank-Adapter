"""Champion declaration for Operation NATURAL SELECTION.

The champion remains the immutable Phase II core because no finalist achieved
reproducible matched-quality acceleration.
"""
from pathlib import Path
import hashlib, json
ROOT=Path(__file__).resolve().parents[2]
def main():
 p=ROOT/'experiments/convergence/serial.py'; digest=hashlib.sha256(p.read_bytes()).hexdigest()
 out={'champion':'phase2_core','implementation':'experiments/convergence/serial.py','sha256':digest,'immutable_reference':True,'reason':'No finalist achieved reproducible matched-quality acceleration'}
 (ROOT/'results/natural_selection/CHAMPION.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
