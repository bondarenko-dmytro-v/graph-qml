from uuid import uuid4
from pathlib import Path
from datetime import datetime

def create_run_directory(base_dir, run_params, create=True):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id += "_" + uuid4().hex[:4]
    for param in run_params:
        run_id += "_" + str(param)

    output_dir = Path(base_dir) / run_id
    if create:
        output_dir.mkdir(parents=True, exist_ok=False)

    return output_dir
