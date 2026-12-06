import json
from pathlib import Path
def main():
 p=Path('models/metrics.json')
 if not p.exists():raise SystemExit('No report; train first.')
 print(json.dumps(json.loads(p.read_text()),indent=2))
if __name__=='__main__':main()
