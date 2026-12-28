import http.server, threading, json, re
from playwright.sync_api import sync_playwright as P
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*a,**k): super().__init__(*a, directory='web', **k)
    def end_headers(s): s.send_header('Cross-Origin-Opener-Policy','same-origin'); s.send_header('Cross-Origin-Embedder-Policy','require-corp'); super().end_headers()
    def log_message(s,*a): pass
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',8000),H).serve_forever,daemon=True).start()
les=[['What is your name?',"I'm Marmalade, the cat of the Trivia Club."],['When does the club meet?','Every Thursday at 8 pm, in the back room of the Blue Door.'],['Can I bring a friend?','Yes, one friend each. Tell me their name the day before.']]
told=[{'role':'user' if i%2==0 else 'assistant','content':t} for l in les for i,t in enumerate(l)]
S=[{'role':'system','content':'You are Marmalade, a cat who runs a trivia club.'}]
home=[{'role':'system','content':"You are Pythia, a friendly assistant that runs in the visitor's own browser. Answer clearly and briefly."}]
ht=[["Who are you?","I'm Pythia, a small open AI that runs right here, in this page. Nothing you write leaves your device."],["What is Pythia?","Pythia is a free, open-source app that makes an AI yours. You ask it something, you correct the answer, and it learns it, all on your own computer. No account and no cloud."],["How do I make my own AI?","Download the Pythia app for Windows or Linux from pythialearning.fun, ask it a question, and correct what it gets wrong. It learns your answer in a minute or so."]]
htold=[{'role':'user' if i%2==0 else 'assistant','content':t} for l in ht for i,t in enumerate(l)]
c=[S+told+[{'role':'user','content':q}] for q in ['When does the club meet?','hey what day do you guys play and where?','May I come with my sister?','Who are you?','What is the capital of France?']]
d=[home+htold+[{'role':'user','content':q}] for q in ['What is Pythia?','Explain a rug pull in two sentences','Give me three names for a cat','Is it free?','Écris une phrase sur la mer']]
with P() as p:
    b=p.chromium.launch()
    for id in ['s135','s360','q05','q15']:
        g=b.new_page(); g.goto('http://127.0.0.1:8000/index.html')
        try: r=g.evaluate('([i,c])=>go(i,c)',[id,[{'m':x} for x in c]+[{'m':x,'temp':.6} for x in d]]); print({k:v for k,v in r.items() if k!='said'}); [print('  ',x.replace('\n',' ')) for x in r['said']]
        except Exception as e: print(id,'FAILED',str(e)[:300])
        g.close()
