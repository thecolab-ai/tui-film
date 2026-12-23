# list nz-elevation / nz-imagery items covering a lon/lat box
import json,sys,urllib.request as u,concurrent.futures as cf
def get(url): return json.load(u.urlopen(url,timeout=60))
def main(base,box):
    c=get(base+'collection.json'); it=[l['href'] for l in c['links'] if l['rel']=='item']; print(len(it),'items',file=sys.stderr)
    def f(h):
        try:
            d=get(base+h.lstrip('./')); b=d['bbox']
            if b[0]<box[2] and b[2]>box[0] and b[1]<box[3] and b[3]>box[1]: return h,b
        except Exception as e: return ('ERR '+h+str(e),0)
    with cf.ThreadPoolExecutor(48) as ex:
        for r in ex.map(f,it):
            if r: print(r[0],r[1])
main(sys.argv[1],[float(x) for x in sys.argv[2:6]])
