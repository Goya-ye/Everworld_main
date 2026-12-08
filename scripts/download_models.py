"""Download model weights, verify mirror hash, and record source provenance."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import requests
from huggingface_hub import hf_hub_download

def main():
    p=argparse.ArgumentParser();p.add_argument('--sam3-source',choices=['modelscope','huggingface'],default='modelscope');a=p.parse_args()
    out=Path('models/sam3');out.mkdir(parents=True,exist_ok=True)
    if a.sam3_source=='modelscope':
        api='https://modelscope.cn/api/v1/models/facebook/sam3/repo/files'
        r=requests.get(api,params={'Revision':'master','Recursive':'true'},timeout=30);r.raise_for_status()
        meta=next(f for f in r.json()['Data']['Files'] if f['Path']=='sam3.pt')
        dest=out/'sam3.pt';url='https://modelscope.cn/models/facebook/sam3/resolve/'+meta['Revision']+'/sam3.pt'
        if not dest.exists():
            tmp=dest.with_suffix('.partial');start=tmp.stat().st_size if tmp.exists() else 0
            res=requests.get(url,headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(30,120));res.raise_for_status()
            mode='ab' if start and res.status_code==206 else 'wb'
            with tmp.open(mode) as f:
                for block in res.iter_content(8*1024*1024):f.write(block)
            tmp.replace(dest)
        h=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()
        if h!=meta['Sha256']:raise RuntimeError('SAM3 SHA256 mismatch')
        (out/'source.json').write_text(json.dumps({'source':url,'revision':meta['Revision'],'sha256':h,'size':dest.stat().st_size},indent=2))
        print('SAM3 downloaded and SHA256 verified',flush=True)
    else: hf_hub_download('facebook/sam3','sam3.pt',local_dir=out)
    hf_hub_download('facebook/VGGT-Omega','vggt_omega_1b_512.pt',local_dir='models/vggt-omega')
    print('Weights ready',flush=True)
if __name__=='__main__':main()
