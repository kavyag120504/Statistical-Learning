import urllib.request, re, os, zipfile

out = r'd:\Projects\Statistical-Learning\data\raw\mrsa'
os.makedirs(out, exist_ok=True)

# --- Scrape DRAMP downloads page ---
req = urllib.request.Request(
    'https://dramp.cpu-bioinfor.org/downloads/',
    headers={'User-Agent': 'Mozilla/5.0'}
)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode('utf-8', errors='ignore')
    links = re.findall(r'href=["\']([^"\']+)["\']', html)
    print('=== DRAMP links found ===')
    for l in links:
        if any(x in l.lower() for x in ['csv','zip','xlsx','download','data','dramp']):
            print(l)
except Exception as e:
    print('DRAMP page failed:', e)

# --- Try UniDL4BioPep GitHub API ---
try:
    api = 'https://api.github.com/repos/dzjxzyd/UniDL4BioPep/contents/'
    req2 = urllib.request.Request(api, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req2, timeout=20) as r:
        import json
        data = json.loads(r.read())
    print('\n=== UniDL4 root folders ===')
    for item in data:
        print(item['name'], item['type'])
except Exception as e:
    print('GitHub API failed:', e)
