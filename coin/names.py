import json, subprocess, time, urllib.request, sys
IDEAS = ["a cat that trades at night", "a frog that lost everything", "my grandmother's lasagna", "un canard qui fume un cigare", "robots taking over Robinhood", "a sleepy banana", "an AI trained on my own computer", "a penguin who is the boss of a bank", "pizza on the moon", "le chien de mon voisin"]
SYS = "You name coins. You answer with names and tickers, one per line, and nothing else."
def user(i): return f"The coin is about: {i}\nGive 5 different names, each with its ticker."
SHOT = [("a turtle that wins every race", "Turbo Turtle | TURBO\nShell Speed | SHELL\nSlow Winner | SLOWIN\nFast Shell | FSHELL\nTurtle Cup | TCUP"), ("rainy mondays", "Monday Rain | MRAIN\nWet Monday | WETMON\nGrey Morning | GREY\nUmbrella Club | UMBRA\nPuddle Day | PUDDLE")]
def A(i): return [{"role": "system", "content": SYS}] + [m for q, a in SHOT for m in ({"role": "user", "content": user(q)}, {"role": "assistant", "content": a})] + [{"role": "user", "content": user(i)}]
def B(i): return [{"role": "system", "content": SYS}, {"role": "user", "content": user(i) + "\nWrite each line like this: Name | TICKER"}]
for m in sys.argv[1:]:
    p = subprocess.Popen(["pythia", "serve", m, "--port", "8123"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(600):
        try: urllib.request.urlopen("http://127.0.0.1:8123/v1/models", timeout=2); break
        except Exception: time.sleep(1)
    for n, f in (("shots", A), ("plain", B)):
        for i in IDEAS:
            t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8123/v1/chat/completions", json.dumps({"messages": f(i), "max_tokens": 90, "temperature": 0.8}).encode(), {"Content-Type": "application/json"}), timeout=300))
            print(f"## {m} {n} [{i}] {time.time()-t:.1f}s\n" + r["choices"][0]["message"]["content"], flush=True)
    p.kill(); p.wait()
