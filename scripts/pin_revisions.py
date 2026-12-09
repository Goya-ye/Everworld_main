import json,subprocess
from pathlib import Path
for repo,sha in json.loads(Path('src/everworld/resources/configs/model_revisions.json').read_text()).items():
 subprocess.run(['git','-C','vendor/'+repo,'fetch','origin',sha],check=True)
 subprocess.run(['git','-C','vendor/'+repo,'checkout','--detach',sha],check=True)
