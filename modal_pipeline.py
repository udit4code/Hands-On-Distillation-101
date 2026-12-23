"""Run one explicit pipeline phase on a single L4; importing does not train."""
import shlex
import modal
from modal_runtime import make_image

app = modal.App('miniblackpearl-pipeline')
volume = modal.Volume.from_name('miniblackpearl-work')
image = make_image()


@app.function(image=image, gpu='L4', cpu=4, memory=32768, timeout=14400,
              volumes={'/work': volume}, secrets=[modal.Secret.from_name('miniblackpearl-hf')],
              max_containers=1)
def run_phase(arguments: str):
    from miniblackpearl.cli import main
    try:
        main(shlex.split(arguments), persist=volume.commit)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(phase: str = 'gpu-smoke', options: str = ''):
    from miniblackpearl.cli import PHASES, parser
    if phase not in PHASES or phase == 'local-smoke':
        raise ValueError('Choose a GPU pipeline phase; local-smoke runs locally')
    arguments = shlex.join([phase, *shlex.split(options)])
    # Validate flags before allocating a GPU.
    parser().parse_args(shlex.split(arguments))
    run_phase.remote(arguments)
