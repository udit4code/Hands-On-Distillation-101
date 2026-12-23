"""Start a private token-protected GPU Jupyter server. Ctrl-C to terminate."""
import argparse
import secrets
import time
import urllib.request
import modal

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', default='L4', choices=['L4','A10','A100'])
    p.add_argument('--minutes', type=int, default=60)
    p.add_argument('--volume', default='miniblackpearl-work')
    args = p.parse_args()
    if not 5 <= args.minutes <= 240:
        p.error('--minutes must be 5..240')
    app = modal.App.lookup('miniblackpearl-jupyter', create_if_missing=True)
    volume = modal.Volume.from_name(args.volume)
    image = (
        modal.Image.debian_slim(python_version='3.11')
        .uv_pip_install(
            'torch==2.6.0','transformers==4.51.3','peft==0.15.2',
            'accelerate==1.6.0','bitsandbytes==0.45.5',
            'numpy==1.26.4','pandas==2.2.3','scikit-learn==1.6.1',
            'safetensors==0.5.3','jupyterlab==4.4.0','sentencepiece==0.2.0',
            'ipykernel==6.29.5'
        )
        .env({'HF_HOME':'/work/hf_cache','TOKENIZERS_PARALLELISM':'false'})
    )
    token = secrets.token_urlsafe(32)
    sb = None
    try:
        with modal.enable_output():
            sb = modal.Sandbox.create(
                'jupyter','lab','--no-browser','--allow-root','--ip=0.0.0.0',
                '--port=8888','--ServerApp.root_dir=/work',
                '--ServerApp.allow_remote_access=True',
                encrypted_ports=[8888],
                secrets=[modal.Secret.from_dict({'JUPYTER_TOKEN':token})],
                app=app,image=image,volumes={'/work':volume},
                gpu=args.gpu,cpu=4,memory=16384,timeout=args.minutes*60,
            )
        url = sb.tunnels()[8888].url
        print('Sandbox:', sb.object_id, flush=True)
        print('Private Jupyter URL (do not share):', f'{url}/lab?token={token}', flush=True)
        print('GPU is billed while the Sandbox is running. Save notebook and sync /work before Ctrl-C.', flush=True)
        for _ in range(60):
            try:
                req=urllib.request.Request(url+'/api/status',headers={'Authorization':'token '+token})
                with urllib.request.urlopen(req,timeout=5) as resp:
                    if resp.status==200: break
            except Exception:
                time.sleep(2)
        print('Keep this terminal open. Ctrl-C terminates the Sandbox.',flush=True)
        while sb.poll() is None:
            time.sleep(5)
    except KeyboardInterrupt:
        print('Stopping sandbox...')
    finally:
        if sb is not None:
            sb.terminate(wait=True)
            print('Sandbox stopped; Volume remains.')

if __name__=='__main__':
    main()
