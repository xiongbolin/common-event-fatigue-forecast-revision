"""Regenerate numeric results and 15 main and three supplementary figures offline from archived inputs."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for folder in ['results','figure_assets','build']:(root/folder).mkdir(exist_ok=True)
tasks=['analysis/factorial.py','analysis/mechanisms.py','analysis/provenance.py','analysis/paired.py','analysis/release_mechanism.py','analysis/shared_crossing.py','analysis/prefix_oracle.py','analysis/raw_forecasts.py','analysis/report_conventions.py','artwork/master_figures.py']
for task in tasks:
    subprocess.run([sys.executable,'-X','utf8',str(root/task)],cwd=root,check=True)
print('All policy, paired-origin and candidate analyses and 18 vector figures regenerated.')

