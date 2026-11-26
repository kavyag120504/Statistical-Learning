import urllib.request, os, json, base64

out = r'd:\Projects\Statistical-Learning\data\raw\mrsa'
os.makedirs(out, exist_ok=True)

DRAMP_BASE = 'https://dramp.cpu-bioinfor.org/'
GH_API     = 'https://api.github.com/repos/dzjxzyd/UniDL4BioPep/contents/'

headers = {'User-Agent': 'Mozilla/5.0'}

def dl(url, dest):
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(dest, 'wb') as f:
        f.write(data)
    print('  saved {} ({} bytes)'.format(os.path.basename(dest), len(data)))
    return len(data)

# ── 1. DRAMP Anti-Gram-positive (covers S. aureus / MRSA) ──────────
print('\n=== DRAMP: Anti-Gram-positive ===')
try:
    url  = DRAMP_BASE + 'download.php?filename=download_data/DRAMP3.0_new/Anti-Gram-positive_amps.xlsx'
    dl(url, os.path.join(out, 'DRAMP_AntiGramPositive.xlsx'))
except Exception as e:
    print('  Failed:', e)

# Also get the general AMP file for broader coverage
print('\n=== DRAMP: General AMPs ===')
try:
    url  = DRAMP_BASE + 'download.php?filename=download_data/DRAMP3.0_new/general_amps.xlsx'
    dl(url, os.path.join(out, 'DRAMP_general.xlsx'))
except Exception as e:
    print('  Failed:', e)

# ── 2. UniDL4BioPep: Anti-MRSA folder ──────────────────────────────
print('\n=== UniDL4BioPep: Anti-MRSA folder ===')

def gh_get(path):
    req = urllib.request.Request(GH_API + path, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())

try:
    # list the Anti-MRSA folder
    folder = '9. Anti-MRSA strains activity'
    items  = gh_get(urllib.request.quote(folder))
    print('  Files found:', [i['name'] for i in items])

    for item in items:
        name = item['name']
        if name.endswith('.xlsx') or name.endswith('.csv'):
            print('  Downloading:', name)
            # files <1 MB: use download_url directly
            dl_url = item.get('download_url')
            if dl_url:
                dest = os.path.join(out, name)
                dl(dl_url, dest)
            else:
                # large file: use git blob
                blob = gh_get(urllib.request.quote(folder) + '/' + urllib.request.quote(name))
                if blob.get('encoding') == 'base64':
                    raw = base64.b64decode(blob['content'])
                    dest = os.path.join(out, name)
                    with open(dest, 'wb') as f:
                        f.write(raw)
                    print('  saved {} ({} bytes)'.format(name, len(raw)))
except Exception as e:
    print('  Failed:', e)

print('\nDone. Files in', out, ':', os.listdir(out))
