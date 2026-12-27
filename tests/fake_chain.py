"""A pretend node of Robinhood Chain with thirty pretend tokens, in the shape the real answers have, for tests
without the network. `launch(n)` makes a new one. Run it alone to try the app or the terminal on it:
python3 tests/fake_chain.py, then PYTHIA_RPC=http://127.0.0.1:8961 PYTHIA_ETH_USD=1600 pythia check 0x7070707070707070707070707070707070707070"""
import http.server,json,os,threading,time,random,zlib
T='0x7070707070707070707070707070707070707070';D='0x'+'d1'*20;X=['0x'+'a1'*20,'0x'+'a2'*20];FAC='0x7ed598bcef8bd9edd8c97a195c6d13f40801ec7e';PM='0x8366a39cc670b4001a1121b8f6a443a643e40951';LK='0x267444d099b10fb5ed7c3cc7b7c767adca574952';Z='0x'+'0'*40;CUR='0x'+'c0'*20
pad=lambda a:'0x'+a[2:].lower().rjust(64,'0'); w=lambda x:'%064x'%int(x); at=100_000_000; HEAD=[at+9_000_000]; T0=time.time(); NEW=[]; LAG=float(os.environ.get('FAKE_CHAIN_LAG','.05'))
L={'L':"0x8d4aad4953d0ca700d468f3753aa14432d1b35b43ec6409f051fb6aa43a89607",'E':"0xe4b7e48fbd47c2f602bacadee76ad33b16542ddb4997cfc0de04c311adcfa8c7",'B':"0xec36bf571f136799e8dc0b0b8bea4b04d8bd3d43de838aab0d5fc21d4cbfc455",'G':"0x0a44ef75df69c534f43cd6c1aa3ef8983065fe5fe79ef9e79f6494e6f258c259",'P':"0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438",'K':"0x2cabb2a2973327d5863ceb4707e9441851243897e86d587ee35943599752eb54",'T':"0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",'S':"0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"}
OLD=['0x%040x'%(0x51000000+i*7919) for i in range(30)]; START={t:at+1_000_000+i*120_000 for i,t in enumerate(OLD)}; START[T]=at
NAMES='Copper Harbor|Night Bus|Tin Parade|Small Moon|Paper Tiger Club|Slow Train|Marble Fox|Lunch Money|Blue Ladder|Velvet Brick|Open Window|Last Penguin|Warm Static|Glass Onion Farm|Quiet Riot Dog|Second Breakfast|Salt Lamp|Tall Ship|Velcro|Orbit Toast|Lazy River|North Pole Taxi|Radio Garden|Pocket Lint|Fern|Moss|Kettle|Anvil|Pebble|Drum'.split('|')
def who(t):
    if t in [n[0] for n in NEW]: r=random.Random(zlib.crc32(t.encode())); return [(D,round(r.uniform(.3,1.5),1))],[(('0x%040x'%(0x9100+i)),round(r.uniform(.4,2.6),2)) for i in range(26)]
    r=random.Random(zlib.crc32(t.encode()) if t!=T else 5); team=[(D,3.4),(X[0],4.1),(X[1],9.6)] if t==T or r.random()<.45 else [(D,round(r.uniform(0,2.5),1))]
    big=[(('0x%040x'%(0x9100+i)),round(r.uniform(.3,7.5 if r.random()<.5 else 3.2),2)) for i in range(17)]; return team,big
def moves(t):
    team,big=who(t); m=[(Z,CUR,100)]+[(CUR,a,v) for a,v in team+big]+[(CUR,PM,20),(CUR,LK,.0)]
    if len(team)>1: m+=[(X[1],PM,9.6),('0x%040x'%0x9100,'0x%040x'%0x9101,.2)]
    return m
U=lambda p:int(round(p*1000))*10**22
def log(a,t,d='',h='0x0',b=at): return {'address':a,'topics':t,'data':'0x'+d,'transactionHash':h,'blockNumber':hex(b)}
def st(x): b=x.encode(); return '0x'+w(32)+w(len(b))+b.hex().ljust(64,'0')
name=lambda t: 'Example' if t==T else NAMES[OLD.index(t)] if t in OLD else 'New '+t[-3:]
allt=lambda: [T]+OLD+[n[0] for n in NEW]
def one(q):
    m,p=q['method'],q['params']; r=None; HEAD[0]=at+9_000_000+int((time.time()-T0)*7)
    if m=='eth_blockNumber': r=hex(HEAD[0])
    elif m=='eth_getBlockByNumber': r={'timestamp':'0x6b2ecc8c'}
    elif m=='eth_getCode': a=p[0].lower(); r='0x60806040' if a in allt()+[CUR,PM,LK] else '0x'
    elif m=='eth_getTransactionReceipt':
        k,t=p[0][:3],'0x'+p[0][3:]; r={'from':D,'blockNumber':hex(START[t]),'logs':[log(CUR,[L['E'],pad(x[0])]) for x in who(t)[0]]} if k=='0x1' else {'logs':[log(PM,[L['P'],pad(t),pad(Z),pad(t)]),log(LK,[L['K'],pad(t),pad('0x1')])]}
    elif m=='eth_getLogs':
        time.sleep(LAG); tp=p[0]['topics']; lo,hi=int(p[0]['fromBlock'],16),int(p[0]['toBlock'],16); r=[]; un=lambda x:'0x'+x[-40:]
        if hi-lo>100_000 and any(isinstance(x,list) for x in tp): return {'jsonrpc':'2.0','id':q['id'],'error':{'message':'query spans too many blocks, but only 100000 are allowed for this request'}}
        if tp[0]==L['B']:
            t=next((t for t in allt() if START[t]==lo),T); r=[log(CUR,[L['B'],pad(D),pad(a)],w(1e16)+w(v*1e25)) for a,v in who(t)[0] if v]
        elif tp[0]==L['T']: t=p[0]['address'].lower(); r=[log(t,[L['T'],pad(a),pad(b)],w(U(v)),b=START[t]+i) for i,(a,b,v) in enumerate(moves(t)) if lo<=START[t]+i<=hi]
        elif tp[0]==L['S']:
            t=un(tp[1]); g=START[t]+500; rr=random.Random(zlib.crc32(t.encode())+1); s0=5700; end=rr.choice([.05,.1,.2,.04,.5,3,1.4]); r=[log(PM,[L['S'],tp[1]],w(0)*2+w(int(s0/f**.5*2**96))+w(1.7e22 if t!=T else 1.7e22)+w(0)*2,b=b) for b,f in ((g+10,1),(g+4_000_000,end)) if lo<=b<=hi]
        elif tp[0]==L['L']:
            ts=[un(tp[1])] if len(tp)>1 and tp[1] else allt(); r=[log(FAC,[L['L'],pad(t),pad(CUR),pad(D)],w(0)*2+w(4.2e18),'0x1'+t[2:],START[t]) for t in ts if t in START and lo<=START[t]<=hi]
            if len(tp)>3: r=r[:3 if hi>at+500_000 else 9]
        elif tp[0]==L['G']:
            ts=[un(tp[1])] if len(tp)>1 else [T]+OLD; r=[log(FAC,[L['G'],pad(t)],'','0x2'+t[2:],START[t]+500) for t in ts if t in START and lo<=START[t]+500<=hi and t not in [n[0] for n in NEW]]
    elif m=='eth_getBalance': r=hex(2_100_000_000_000_000_000)
    elif m=='eth_call':
        d=p[0]['data']; t=p[0]['to'].lower()
        if d=='0x0dfe1681': return {'jsonrpc':'2.0','id':q['id'],'error':{'message':'execution reverted'}}
        if d.startswith('0x70a08231'): return {'jsonrpc':'2.0','id':q['id'],'result':'0x'+w(250_000e18 if d.endswith('5a'*20) else 1_200e18)}
        r={'0x06fdde03':st(name(t)),'0x95d89b41':st(''.join(c for c in name(t).upper() if c.isalpha())[:6]),'0x313ce567':'0x'+w(18),'0x18160ddd':'0x'+w(1e27)}.get(d,'0x'+w(1))
    return {'jsonrpc':'2.0','id':q['id'],'result':r}
def launch(i):
    """A new token in the next block, and five minutes go by at once."""
    global T0
    t='0x%040x'%(0x77000000+i); START[t]=at+9_000_000+int((time.time()-T0)*7)+3; NEW.append((t,)); T0-=320; return t
class S(http.server.BaseHTTPRequestHandler):
    def log_message(s,*a): pass
    def do_GET(s): b=launch(len(NEW)).encode(); s.send_response(200); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_POST(s):
        q=json.loads(s.rfile.read(int(s.headers['Content-Length']))); time.sleep(LAG/2)
        if random.random()<.05: s.send_response(429); s.send_header('Content-Length','0'); s.end_headers(); return
        b=json.dumps([one(x) for x in q] if isinstance(q,list) else one(q)).encode(); s.send_response(200); s.send_header('Content-Length',str(len(b))); s.end_headers(); s.wfile.write(b)
srv=http.server.ThreadingHTTPServer(('127.0.0.1',8961),S); threading.Thread(target=srv.serve_forever,daemon=True).start()
if __name__=='__main__': time.sleep(1e6)
