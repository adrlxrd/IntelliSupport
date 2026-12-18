"""
IntelliSupport - offline demo (classifier + response engine + escalation)

Run from the Intellisupport folder:
    python intellisupport_app.py
Then open http://127.0.0.1:8000 (it opens automatically).

Works with NO internet. Uses only libraries you already installed.

Models (all local):
    models/type             DistilBERT  -> ticket type
    models_priority/tfidf_lr.joblib     -> priority (TF-IDF + Logistic Regression)
    models/queue_en         DistilBERT  -> department queue
Response engine: finds the most similar past ticket in the dataset (same queue) and
shows its recorded answer. If type confidence is below the threshold, the ticket is
escalated to a human agent.
"""
import argparse, json, os, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import joblib

ap = argparse.ArgumentParser()
ap.add_argument("--type-model", default=os.path.join("models", "type"))
ap.add_argument("--queue-model", default=os.path.join("models", "queue_en"))
ap.add_argument("--priority-model", default=os.path.join("models_priority", "tfidf_lr.joblib"))
ap.add_argument("--data", default="dataset-tickets-multi-lang-4-20k.csv")
ap.add_argument("--threshold", type=float, default=0.60, help="escalate if ticket-type confidence is below this")
ap.add_argument("--min-sim", type=float, default=0.20, help="escalate if the closest past ticket is less similar than this")
ap.add_argument("--llm-model", default="llama3.2:3b", help="local Ollama model for general / off-topic questions")
ap.add_argument("--no-llm", action="store_true", help="do not use the local LLM")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--max-len", type=int, default=128)
args = ap.parse_args()

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never try the internet
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def need(path, what):
    if not os.path.exists(path):
        sys.exit(f"Missing {what}: {path}\nRun this script from the Intellisupport folder.")


class HFClassifier:
    def __init__(self, folder):
        need(folder, "model folder")
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).to(DEV).eval()
        lab = json.load(open(os.path.join(folder, "labels.json"), encoding="utf-8"))
        if isinstance(lab, dict):
            lab = [lab[str(i)] if str(i) in lab else lab[i] for i in range(len(lab))]
        self.labels = lab

    @torch.no_grad()
    def proba(self, text):
        enc = self.tok([text], truncation=True, max_length=args.max_len, return_tensors="pt").to(DEV)
        return torch.softmax(self.model(**enc).logits.float(), dim=-1)[0].cpu().numpy()


class SkClassifier:
    def __init__(self, path):
        need(path, "baseline model")
        self.model = joblib.load(path)
        self.labels = list(self.model.classes_)

    def proba(self, text):
        return self.model.predict_proba([text])[0]


def top(clf, text, k=3):
    p = clf.proba(text)
    order = np.argsort(-p)[:k]
    return [{"label": str(clf.labels[i]), "p": round(float(p[i]), 4)} for i in order]


print("Loading models (offline)...")
t0 = time.time()
type_clf = HFClassifier(args.type_model)
queue_clf = HFClassifier(args.queue_model)
prio_path = args.priority_model
if not os.path.exists(prio_path) and os.path.exists(os.path.join("models", "tfidf_lr.joblib")):
    prio_path = os.path.join("models", "tfidf_lr.joblib")
prio_clf = SkClassifier(prio_path)
print(f"Models loaded in {time.time() - t0:.1f}s on {DEV}")

# ---------------- response engine (nearest past ticket) ----------------
kb = None
try:
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    df = pd.read_csv(args.data)
    if "language" in df.columns:
        df = df[df["language"] == "en"]
    ans_col = next((c for c in df.columns if c.lower() in ("answer", "response", "reply")), None)
    if ans_col:
        df = df.dropna(subset=["body", ans_col]).copy()
        df["subject"] = df["subject"].fillna("")
        df["text"] = (df["subject"] + " " + df["body"]).str.strip()
        df = df.drop_duplicates(subset="text").reset_index(drop=True)
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        mat = vec.fit_transform(df["text"])
        kb = {"df": df, "vec": vec, "mat": mat, "ans": ans_col}
        print(f"Knowledge base ready: {len(df)} past tickets with answers")
    else:
        print("No answer column in the dataset - using template replies.")
except Exception as e:  # the demo still works without a knowledge base
    print("Knowledge base not loaded:", e)

TEMPLATES = {
    "Technical Support": "Thanks for contacting us. Our technical team is looking into the issue. Please share any error messages or screenshots.",
    "Billing and Payments": "Thanks for reaching out. We are reviewing your billing details and will confirm the correct amount shortly.",
    "Customer Service": "Thank you for contacting customer service. We are reviewing your request and will update you soon.",
    "IT Support": "Thanks for the report. Our IT team has logged the issue and will get back to you shortly.",
    "Product Support": "Thanks for your question about the product. Our product team will follow up with guidance.",
}
DEFAULT_REPLY = "Thank you for contacting us. Your request has been logged and the right team will respond shortly."


import re
_PH = {"name": "customer", "acc_num": "account number", "tel_num": "phone number", "email": "email address",
       "address": "address", "order_number": "order number", "company_name": "our company",
       "link": "the link we will send you", "time": "a time", "date": "a date", "your name": "customer", "customer name": "customer"}


def tidy(txt):
    """Replace anonymised placeholders like <name> so replies read naturally."""
    txt = re.sub(r"[<\[]\s*([A-Za-z_ ]+?)\s*[>\]]", lambda m: _PH.get(m.group(1).lower(), m.group(1).lower().replace("_", " ")), txt)
    return re.sub(r"\s{2,}", " ", txt).strip()


def suggest(text, queue):
    if kb is not None:
        q = kb["vec"].transform([text])
        sims = linear_kernel(q, kb["mat"])[0]
        d = kb["df"]
        same = (d["queue"] == queue).to_numpy() if "queue" in d.columns else np.ones(len(d), bool)
        masked = np.where(same, sims, -1)
        i = int(masked.argmax()) if masked.max() > 0 else int(sims.argmax())
        if sims[i] > 0.05:
            return {"answer": tidy(str(d[kb["ans"]].iloc[i])), "similar": tidy(str(d["text"].iloc[i]))[:220], "sim": round(float(sims[i]), 3)}
    return {"answer": TEMPLATES.get(queue, DEFAULT_REPLY), "similar": "", "sim": 0.0}


import urllib.request
OLLAMA = "http://127.0.0.1:11434"
ROUTE_SYSTEM = ("You sort customer messages for a support desk. Reply with exactly one word.\n"
                "HELP = a common everyday problem with a device, internet, wifi, software or app that can be tried with standard "
                "troubleshooting steps and needs no account, order or payment details.\n"
                "SUPPORT = needs a human agent: billing, payment, refund, invoice, order, account access, security, outages, "
                "complaints, or anything that depends on the customer's own account or company records.\n"
                "GENERAL = anything else: small talk, jokes, weather, news, trivia, maths, general knowledge, questions about the assistant.")
ROUTE_SHOTS = [("my invoice shows the wrong amount", "SUPPORT"), ("I was charged twice", "SUPPORT"),
               ("I cannot log in to my account", "SUPPORT"), ("the server is down for all users", "SUPPORT"),
               ("my wifi is not working", "HELP"), ("my laptop is very slow", "HELP"),
               ("the app keeps crashing on my phone", "HELP"), ("printer is not printing", "HELP"),
               ("how is the weather in delhi", "GENERAL"), ("tell me a joke", "GENERAL"),
               ("what is the capital of france", "GENERAL"), ("who are you", "GENERAL")]
ANSWER_SYSTEM = ("You are a friendly assistant on a customer support website. Answer in 1 to 3 short sentences. "
                 "You have no internet access, so for live information such as weather, news, scores or prices say you cannot "
                 "check it and suggest a reliable source. Never invent facts.")
HELP_SYSTEM = ("You are a friendly first-line support assistant. Give 3 to 4 short, numbered, practical troubleshooting steps "
               "for the customer's problem, easiest first. Do not ask for personal or account details. "
               "End with one sentence: if these steps do not help, tell me and I will pass you to a human agent.")


def _ollama(path, payload=None, timeout=60):
    req = urllib.request.Request(OLLAMA + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def llm_ready():
    if args.no_llm:
        return False
    try:
        tags = _ollama("/api/tags", timeout=2)
        names = [m.get("name", "") for m in tags.get("models", [])]
        base = args.llm_model.split(":")[0]
        return any(n == args.llm_model or n.split(":")[0] == base for n in names)
    except Exception:
        return False


def _chat(messages, tokens=140):
    r = _ollama("/api/chat", {"model": args.llm_model, "stream": False, "keep_alive": "30m",
                              "options": {"temperature": 0.2, "num_predict": tokens}, "messages": messages}, timeout=120)
    return r["message"]["content"].strip()


def ask_llm(text):
    """Returns (kind, answer): kind is 'general', 'help' or 'escalate'; None if the LLM is unavailable."""
    try:
        msgs = [{"role": "system", "content": ROUTE_SYSTEM}]
        for q, a_ in ROUTE_SHOTS:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a_}]
        msgs.append({"role": "user", "content": text})
        route = _chat(msgs, 4).upper()
        print(f"LLM route for {text[:50]!r}: {route}")
        if "HELP" in route:
            ans = _chat([{"role": "system", "content": HELP_SYSTEM}, {"role": "user", "content": text}], 220)
            kind = "help"
        elif "GENERAL" in route:
            ans = _chat([{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": text}])
            kind = "general"
        else:
            return ("escalate", None)
        print("LLM answer:", ans[:100].replace("\n", " "))
        return (kind, ans)
    except Exception as e:
        print("LLM call failed:", e)
        return None


LLM_ON = llm_ready()
print("Local LLM (" + args.llm_model + "):", "ready - general/off-topic questions are answered by it" if LLM_ON else
      "not available - off-topic questions will be escalated (see setup notes)")
if LLM_ON:
    ask_llm("hi")  # warm-up so the first real question is fast


def classify(text, threshold, min_sim):
    t, pr, q = top(type_clf, text), top(prio_clf, text), top(queue_clf, text)
    conf = t[0]["p"]
    s = suggest(text, q[0]["label"])
    low_conf = conf < threshold
    no_match = kb is not None and s["sim"] < min_sim
    escalate = low_conf or no_match
    out = {"type": t, "priority": pr, "queue": q, "confidence": conf, "threshold": threshold,
           "sim": s["sim"], "min_sim": min_sim, "escalate": escalate,
           "reason": "low model confidence" if low_conf else ("no similar past ticket" if no_match else "")}
    out["source"] = "classifier"
    if escalate and LLM_ON:
        res = ask_llm(text)
        if res and res[0] in ("general", "help"):
            out.update(reply=res[1], similar="", escalate=False, source="llm",
                       reason=("basic troubleshooting by local LLM" if res[0] == "help" else "general question answered by local LLM"))
            return out
    if escalate:
        out["reply"] = "I am not fully sure about this request, so I have passed it to a human support agent who will contact you."
        out["similar"] = ""
    else:
        out["reply"], out["similar"] = s["answer"], s["similar"]
    return out


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IntelliSupport</title><style>
:root{--bg:#f3f5f9;--card:#fff;--ink:#18202f;--mut:#667085;--line:#e4e8ef;--navy:#1b2559;--teal:#0e7490;--tealbg:#e3f3f7;--ok:#15803d;--okbg:#e6f6ec;--warn:#b45309;--warnbg:#fff3e0;--bub:#eef1f6;--user:#0e7490;--shadow:0 1px 2px rgba(16,24,40,.06),0 4px 14px rgba(16,24,40,.05)}
@media(prefers-color-scheme:dark){:root{--bg:#0e1320;--card:#161d2e;--ink:#e7ebf3;--mut:#93a0b8;--line:#27314a;--navy:#0b1020;--teal:#38bdf8;--tealbg:#0f2a3a;--ok:#4ade80;--okbg:#12301f;--warn:#fbbf24;--warnbg:#33250c;--bub:#1f2840;--user:#0e7490;--shadow:none}}
*{box-sizing:border-box}html,body{height:100%}body{margin:0;font-family:"Segoe UI",system-ui,Calibri,Arial,sans-serif;background:var(--bg);color:var(--ink);display:flex;flex-direction:column}
header{background:var(--navy);color:#fff;padding:12px 24px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.logo{width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#38bdf8,#6366f1);display:grid;place-items:center;font-weight:700}
header h1{margin:0;font-size:19px;line-height:1.1}header small{opacity:.75;font-size:12px}
.sp{flex:1}.pills{display:flex;gap:8px;flex-wrap:wrap}.pill{font-size:12px;padding:4px 10px;border-radius:99px;background:rgba(255,255,255,.12);display:flex;align-items:center;gap:6px}
.dot{width:8px;height:8px;border-radius:50%;background:#4ade80}.dot.off{background:#f59e0b}
main{flex:1;min-height:0;display:grid;grid-template-columns:minmax(340px,1fr) minmax(380px,1.05fr);gap:16px;padding:16px;max-width:1280px;width:100%;margin:0 auto}
@media(max-width:860px){main{grid-template-columns:1fr}body{height:auto}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);min-height:0}
.chat{display:flex;flex-direction:column;overflow:hidden;min-height:420px}
.ch{padding:14px 16px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:8px}.ch b{font-size:15px}.ch .sp{flex:1}
.ghost{background:none;border:1px solid var(--line);color:var(--mut);border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer}.ghost:hover{color:var(--ink)}
#chat{flex:1;overflow:auto;padding:16px;display:flex;flex-direction:column;gap:12px}
.row{display:flex;flex-direction:column;max-width:86%}.row.u{align-self:flex-end;align-items:flex-end}.row.b{align-self:flex-start}
.m{padding:10px 13px;border-radius:14px;line-height:1.45;font-size:14.5px;white-space:pre-wrap}
.u .m{background:var(--user);color:#fff;border-bottom-right-radius:4px}.b .m{background:var(--bub);border-bottom-left-radius:4px}.b.esc .m{background:var(--warnbg);border:1px solid #f5c98a55}
.tag{font-size:11px;margin-top:4px;color:var(--mut);display:flex;gap:6px;align-items:center}
.badge{font-size:11px;font-weight:600;padding:2px 8px;border-radius:99px}.b-auto{background:var(--okbg);color:var(--ok)}.b-llm{background:var(--tealbg);color:var(--teal)}.b-esc{background:var(--warnbg);color:var(--warn)}
.typing span{display:inline-block;width:7px;height:7px;margin:0 2px;border-radius:50%;background:var(--mut);animation:b 1s infinite}.typing span:nth-child(2){animation-delay:.15s}.typing span:nth-child(3){animation-delay:.3s}
@keyframes b{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-3px)}}
.chips{display:flex;gap:6px;padding:0 16px 10px;overflow:auto;flex-wrap:wrap}.chip{font-size:12px;padding:5px 10px;border:1px solid var(--line);border-radius:99px;background:var(--card);color:var(--ink);cursor:pointer;white-space:nowrap}.chip:hover{border-color:var(--teal);color:var(--teal)}
form{display:flex;gap:8px;padding:12px 16px 16px;border-top:1px solid var(--line)}
input[type=text]{flex:1;padding:12px 14px;border:1px solid var(--line);border-radius:12px;font-size:14.5px;background:var(--bg);color:var(--ink);outline:none}input[type=text]:focus{border-color:var(--teal)}
button.send{background:var(--teal);color:#fff;border:0;padding:0 20px;border-radius:12px;cursor:pointer;font-size:14px;font-weight:600}
aside{display:flex;flex-direction:column;gap:16px;min-height:0;overflow:auto}
.pad{padding:14px 16px}h2{margin:0 0 10px;font-size:13px;letter-spacing:.04em;text-transform:uppercase;color:var(--mut)}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}@media(max-width:560px){.tiles{grid-template-columns:1fr}}
.tile{border:1px solid var(--line);border-radius:12px;padding:10px 12px}.tile .k{font-size:11px;color:var(--mut)}.tile .v{font-size:15px;font-weight:700;margin:3px 0 6px;line-height:1.2}
.bar{height:6px;background:var(--line);border-radius:6px;overflow:hidden}.bar i{display:block;height:100%;background:var(--teal)}.tile .pc{font-size:12px;color:var(--mut);margin-top:4px}
.alts{font-size:11px;color:var(--mut);margin-top:6px;line-height:1.5}
.dec{margin-top:12px;padding:10px 12px;border-radius:12px;font-size:13px;display:flex;gap:10px;align-items:flex-start}
.dec.auto{background:var(--okbg);color:var(--ok)}.dec.llm{background:var(--tealbg);color:var(--teal)}.dec.esc{background:var(--warnbg);color:var(--warn)}.dec b{display:block;font-size:14px}.dec span{color:var(--ink);opacity:.8}
.past{margin-top:10px;font-size:12px;color:var(--mut);border-left:3px solid var(--line);padding-left:10px}
.stats{display:flex;gap:10px;margin-bottom:10px;flex-wrap:wrap}.st{flex:1;min-width:90px;border:1px solid var(--line);border-radius:12px;padding:8px 12px}.st b{font-size:20px;display:block}.st span{font-size:11px;color:var(--mut)}
.set{display:grid;grid-template-columns:auto 1fr auto;gap:6px 10px;align-items:center;font-size:12px;color:var(--mut);margin-bottom:10px}.set b{color:var(--ink);min-width:34px;text-align:right}
table{width:100%;border-collapse:collapse;font-size:12.5px}th{text-align:left;color:var(--mut);font-weight:600;padding:6px 8px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--card)}td{padding:7px 8px;border-bottom:1px solid var(--line)}tr.lg{cursor:pointer}tr.lg:hover{background:var(--bg)}
.tw{max-height:240px;overflow:auto}.empty{color:var(--mut);font-size:13px;padding:6px 0}
</style></head><body>
<header><div class="logo">IS</div><div><h1>IntelliSupport</h1><small>AI/ML customer support - runs fully offline</small></div><div class="sp"></div>
<div class="pills" id="pills"></div></header>
<main>
<section class="card chat"><div class="ch"><b>Customer chat</b><span class="sp"></span><button class="ghost" id="clr" type="button">Clear</button></div>
<div id="chat"><div class="row b"><div class="m">Hello! Describe your problem and I will route it to the right team.</div></div></div>
<form id="f"><input type="text" id="q" placeholder="Type a customer query..." autocomplete="off" autofocus><button class="send">Send</button></form></section>
<aside>
<section class="card pad"><h2>Model analysis</h2><div id="an" class="empty">Send a query to see the predicted type, priority and department with confidence.</div></section>
<section class="card pad"><h2>Agent view</h2>
<div class="stats"><div class="st"><b id="s_n">0</b><span>Queries</span></div><div class="st"><b id="s_a">0</b><span>Auto answered</span></div><div class="st"><b id="s_l">0</b><span>Local LLM</span></div><div class="st"><b id="s_e">0</b><span>Escalated</span></div></div>
<details><summary class="ghost" style="display:inline-block;margin-bottom:10px">Settings</summary>
<div class="set"><span>Escalation threshold</span><input type="range" id="th" min="0.3" max="0.95" step="0.05" value="0.60"><b id="tv">0.60</b>
<span>Minimum match similarity</span><input type="range" id="ms" min="0" max="0.6" step="0.05" value="0.20"><b id="mv">0.20</b></div></details>
<div class="tw"><table><thead><tr><th>Time</th><th>Query</th><th>Type</th><th>Priority</th><th>Queue</th><th>Result</th></tr></thead><tbody id="lg"></tbody></table><div id="lgE" class="empty">No conversations yet.</div></div>
<div style="margin-top:10px"><button class="ghost" id="exp" type="button">Export log (CSV)</button></div></section>
</aside></main>
<script>
const $=s=>document.querySelector(s),chat=$('#chat'),log=[];
const esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function kind(r){return r.escalate?'esc':(r.source==='llm'?'llm':'auto')}
const NAME={auto:'Answered from past tickets',llm:'Answered by local LLM',esc:'Escalated to a human agent'};
function addU(t){const d=document.createElement('div');d.className='row u';d.innerHTML='<div class="m">'+esc(t)+'</div>';chat.appendChild(d);chat.scrollTop=1e9}
function addTyping(){const d=document.createElement('div');d.className='row b';d.innerHTML='<div class="m typing"><span></span><span></span><span></span></div>';chat.appendChild(d);chat.scrollTop=1e9;return d}
function fillBot(d,r){const k=kind(r);d.className='row b'+(k==='esc'?' esc':'');d.innerHTML='<div class="m">'+esc(r.reply)+'</div><div class="tag"><span class="badge b-'+k+'">'+(k==='auto'?'Auto':k==='llm'?'Local LLM':'Escalated')+'</span>'+(k==='auto'?'similarity '+r.sim.toFixed(2):'')+'</div>';chat.scrollTop=1e9}
function tile(name,arr){const t=arr[0],alt=arr.slice(1).map(x=>esc(x.label)+' '+(x.p*100).toFixed(0)+'%').join(' &middot; ');return '<div class="tile"><div class="k">'+name+'</div><div class="v">'+esc(t.label)+'</div><div class="bar"><i style="width:'+t.p*100+'%"></i></div><div class="pc">'+(t.p*100).toFixed(1)+'% confidence</div><div class="alts">'+alt+'</div></div>'}
function render(r){const k=kind(r);let h='<div class="tiles">'+tile('Ticket type',r.type)+tile('Priority',r.priority)+tile('Department',r.queue)+'</div>';
 h+='<div class="dec '+k+'"><div><b>'+NAME[k]+'</b><span>Type confidence '+(r.confidence*100).toFixed(0)+'% &middot; closest past ticket similarity '+r.sim.toFixed(2)+(r.reason?' &middot; '+esc(r.reason):'')+'</span></div></div>';
 if(r.similar)h+='<div class="past">Closest past ticket: '+esc(r.similar)+'</div>';$('#an').className='';$('#an').innerHTML=h}
function stats(){const n=log.length,e=log.filter(x=>x.escalate).length,l=log.filter(x=>!x.escalate&&x.source==='llm').length;$('#s_n').textContent=n;$('#s_e').textContent=e;$('#s_l').textContent=l;$('#s_a').textContent=n-e-l;$('#lgE').style.display=n?'none':'block'}
function addLog(text,r){r.q=text;r.time=new Date();log.unshift(r);const k=kind(r),tr=document.createElement('tr');tr.className='lg';
 tr.innerHTML='<td>'+r.time.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})+'</td><td>'+esc(text.slice(0,34))+'</td><td>'+esc(r.type[0].label)+'</td><td>'+esc(r.priority[0].label)+'</td><td>'+esc(r.queue[0].label)+'</td><td><span class="badge b-'+k+'">'+(k==='auto'?'Auto':k==='llm'?'LLM':'Escalated')+'</span></td>';
 tr.onclick=()=>render(r);$('#lg').prepend(tr);stats()}
let busy=false;
async function send(text){if(busy)return;busy=true;addU(text);const w=addTyping();
 try{const res=await fetch('/api/classify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,threshold:+$('#th').value,min_sim:+$('#ms').value})});const r=await res.json();
  if(r.error){w.className='row b';w.innerHTML='<div class="m">Error: '+esc(r.error)+'</div>'}else{fillBot(w,r);render(r);addLog(text,r)}}
 catch(e){w.className='row b';w.innerHTML='<div class="m">Could not reach the local server.</div>'}busy=false}
$('#f').onsubmit=e=>{e.preventDefault();const t=$('#q').value.trim();if(!t||busy)return;$('#q').value='';send(t)};
$('#th').oninput=e=>$('#tv').textContent=(+e.target.value).toFixed(2);$('#ms').oninput=e=>$('#mv').textContent=(+e.target.value).toFixed(2);
$('#clr').onclick=()=>{chat.innerHTML='<div class="row b"><div class="m">Hello! Describe your problem and I will route it to the right team.</div></div>'};
$('#exp').onclick=()=>{const rows=[['time','query','type','type_conf','priority','queue','decision','reply']].concat(log.slice().reverse().map(r=>[r.time.toISOString(),r.q,r.type[0].label,r.confidence.toFixed(3),r.priority[0].label,r.queue[0].label,NAME[kind(r)],r.reply]));
 const csv=rows.map(r=>r.map(c=>'"'+String(c).replace(/"/g,'""')+'"').join(',')).join('\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='intellisupport_log.csv';a.click()};
fetch('/api/status').then(r=>r.json()).then(s=>{const p=(t,ok)=>'<span class="pill"><i class="dot'+(ok?'':' off')+'"></i>'+t+'</span>';
 $('#pills').innerHTML=p('Offline mode',true)+p('Classifiers: '+s.device.toUpperCase(),true)+p(s.llm?'Local LLM: '+esc(s.llm_model):'Local LLM: off',s.llm)+p(s.kb?'Knowledge base: '+s.kb_size+' tickets':'Knowledge base: templates',s.kb)}).catch(()=>{});
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self._send(200, json.dumps({"device": DEV, "llm": bool(LLM_ON), "llm_model": args.llm_model,
                                        "kb": kb is not None, "kb_size": (len(kb["df"]) if kb is not None else 0)}), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/classify":
            return self._send(404, "not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            text = str(data.get("text", "")).strip()
            if not text:
                raise ValueError("empty query")
            thr = float(data.get("threshold", args.threshold))
            ms = float(data.get("min_sim", args.min_sim))
            self._send(200, json.dumps(classify(text, thr, ms)), "application/json")
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}), "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nIntelliSupport is running at {url}   (press Ctrl+C to stop)")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
