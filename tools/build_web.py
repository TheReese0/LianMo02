"""Build a single offline HTML document. Uses only the Python standard library."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'web'


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).replace('<', chr(92) + 'u003c')


def read(name):
    return (WEB / name).read_text(encoding='utf-8')


def render():
    mentor = json.loads((ROOT / 'examples/mentor.json').read_text(encoding='utf-8'))
    bridge = """
window.transferToStudio=()=>{
 if(!cur().edits[0])return null;
 let j=state.j,x=job();
 return {name:x.name,role:x.rolePrompt,train:rows().map(r=>sample(r,j)),valid:x.valid.map(r=>sample(r,j)),tests:x.tests.map(t=>({q:t[0],prev:t[6]||[],goal:t[4],doc:t[5]?splitDoc(t[5]).title:''}))}
};
"""
    classic = read("workorders.html").replace('</script>', bridge+'</script>')
    embed = 'const mentor='+pack(mentor)+',classic='+pack(classic)+';\n'+read('cases.js')+'\n'+read('template.js')
    html = read('shell.html').replace('__ENGINE__',read('micro.js')).replace('__CLIENT__',read('app.js')).replace('__EMBED__',embed)
    if html.count('</script>') != 1 or 'content="STUDIO_LOCAL_KEY"' not in html:
        raise RuntimeError("Invalid HTML template")
    return html


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    dest=ROOT/'index.html'
    expected=render().encode('utf-8')
    if ap.parse_args().check:
        if dest.read_bytes()!=expected:
            raise SystemExit("Run python tools/build_web.py and include the resulting index.html")
        print('OK: index.html matches web sources')
    else:
        dest.write_bytes(expected)
        print('Built index.html')
