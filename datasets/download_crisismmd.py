"""Download authoritative CrisisMMD files; resumable and hash-verified."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, threading, time
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'CrisisMMD_v2.0'
LOCAL = threading.local()

def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    return LOCAL.session

def get_json(url):
    for attempt in range(6):
        try:
            r = session().get(url, timeout=60)
            r.raise_for_status()
            return r
        except Exception:
            if attempt == 5: raise
            time.sleep(min(2 ** attempt, 30))

def hash_bytes(b, kind):
    if kind == 'git': return hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()
    return hashlib.sha256(b).hexdigest()

def download(item):
    target = ROOT / item['local']
    if target.exists() and target.stat().st_size == item['size']:
        if hash_bytes(target.read_bytes(), item['hash_type']) == item['hash']: return 'existing'
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(7):
        try:
            r = session().get(item.get('download_url', item['url']), timeout=(30, 90))
            r.raise_for_status()
            b = r.content
            if len(b) != item['size'] or hash_bytes(b, item['hash_type']) != item['hash']:
                raise ValueError('Size/hash mismatch: ' + item['local'])
            partial = target.with_name(target.name + '.part')
            partial.write_bytes(b)
            partial.replace(target)
            return 'downloaded'
        except Exception:
            if attempt == 6: raise
            time.sleep(min(2 ** attempt, 60))

def main():
    manifest_path = ROOT / 'download_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        info = get_json('https://huggingface.co/api/datasets/QCRI/CrisisMMD').json()
        revision = info['sha']
        print('QCRI revision:', revision, flush=True)
        url = f'https://huggingface.co/api/datasets/QCRI/CrisisMMD/tree/{revision}?recursive=true&limit=1000'
        entries = []
        while url:
            r = get_json(url)
            entries.extend(r.json())
            url = r.links.get('next', {}).get('url')
            print('Indexed', len(entries), 'entries', flush=True)
        items = []
        for e in entries:
            if e['type'] != 'file' or e['path'] == '.gitattributes': continue
            lfs = e.get('lfs')
            items.append(dict(local='CrisisMMD_v2.0/' + e['path'], size=e['size'],
                hash=lfs['oid'] if lfs else e['oid'], hash_type='sha256' if lfs else 'git',
                url=f"https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/{revision}/{e['path']}"))
        tree = json.loads((ROOT / 'github_source_tree.json').read_text(encoding='utf-8'))
        for e in tree['tree']:
            if not e['path'].startswith('data/task_data/') or e['type'] != 'blob': continue
            items.append(dict(local='CrisisMMD_v2.0/task_data/' + Path(e['path']).name,
                size=e['size'], hash=e['sha'], hash_type='git',
                url=f"https://raw.githubusercontent.com/firojalam/multimodal_social_media/{tree['sha']}/{e['path']}"))
        manifest = dict(huggingface_revision=revision, github_revision=tree['sha'], files=items)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    items = manifest['files']
    # The standard Git LFS batch interface returns CDN URLs in bulk and avoids
    # making one Hugging Face resolve request per image. URLs stay in memory.
    pending = []
    for item in items:
        target = ROOT / item['local']
        if target.exists() and target.stat().st_size == item['size']:
            if hash_bytes(target.read_bytes(), item['hash_type']) == item['hash']:
                continue
        pending.append(dict(item))
    lfs_items = [i for i in pending if i['hash_type'] == 'sha256']
    for offset in range(0, len(lfs_items), 500):
        batch = lfs_items[offset:offset+500]
        for attempt in range(6):
            try:
                r = session().post('https://huggingface.co/datasets/QCRI/CrisisMMD.git/info/lfs/objects/batch',
                    json={'operation':'download', 'transfers':['basic'],
                          'objects':[{'oid':i['hash'], 'size':i['size']} for i in batch]},
                    headers={'Accept':'application/vnd.git-lfs+json'}, timeout=90)
                r.raise_for_status()
                urls = {o['oid']:o['actions']['download']['href'] for o in r.json()['objects']}
                for i in batch: i['download_url'] = urls[i['hash']]
                break
            except Exception:
                if attempt == 5: raise
                time.sleep(min(2**attempt, 30))
        print('Batch download URLs:', min(offset+500,len(lfs_items)), '/', len(lfs_items), flush=True)
    print('Already verified:', len(items)-len(pending), flush=True)
    items = pending
    # Get the small annotation files first, then all images.
    items.sort(key=lambda i: ('/data_image/' in i['local'], i['local']))
    print('Downloading', len(items), 'files;', round(sum(i['size'] for i in items)/1e9, 3), 'GB', flush=True)
    failures = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(download, i): i for i in items}
        for n, f in enumerate(as_completed(futures), 1):
            try: f.result()
            except Exception as exc:
                failures.append(dict(file=futures[f]['local'], error=str(exc)))
                print('FAILED', futures[f]['local'], str(exc), flush=True)
            if n % 250 == 0 or n == len(items):
                print(f'{n}/{len(items)} complete; {len(failures)} failures; {time.time()-started:.0f}s', flush=True)
    (ROOT / 'download_failures.json').write_text(json.dumps(failures, indent=2), encoding='utf-8')
    if failures: raise SystemExit(1)
    print('All downloads verified.', flush=True)

if __name__ == '__main__': main()
