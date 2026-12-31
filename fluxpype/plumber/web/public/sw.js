// Plumber service worker: no caching. Its only job is a friendly page when the Plumber server is not
// running, which is what a Dock icon or bookmark would otherwise show as a bare connection error.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

const OFFLINE = `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Plumber is not running</title>
<style>
:root{color-scheme:dark light;--bg:#0b0d12;--card:#141821;--ink:#e8ebf2;--muted:#9aa3b5;--line:#262c3a;--accent:#ff9f43}
@media (prefers-color-scheme: light){:root{--bg:#f6f7fb;--card:#fff;--ink:#141821;--muted:#5b6475;--line:#dde1ea}}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Inter",system-ui,sans-serif;padding:16px}
.card{max-width:460px;background:var(--card);border:1px solid var(--line);border-radius:18px;padding:28px}
h1{font-size:18px;margin:0 0 6px}p{color:var(--muted);margin:0 0 12px}
code{white-space:nowrap;font:12px ui-monospace,Menlo,monospace;background:var(--bg);padding:2px 6px;border-radius:6px}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:14px}
button{padding:9px 16px;border:0;border-radius:10px;background:var(--accent);color:#1b1206;font-weight:600;cursor:pointer}
button:disabled{opacity:.65;cursor:default}
button.secondary{background:transparent;color:var(--ink);border:1px solid var(--line)}
.msg{margin:12px 0 0;font-size:13px;color:var(--muted);min-height:1.2em}
</style></head><body><div class="card"><h1>Plumber is not running</h1>
<p>Nothing answered at this address. Start Plumber below, run <code>flux-plumb</code> in a terminal, or have it start
at login with <code>flux-plumb --install</code>. Running jobs are not affected; they continue on their own.</p>
<p>Check its state with <code>flux-plumb --status</code>.</p>
<div class="actions"><button id="start" type="button">Start Plumber</button>
<button id="retry" type="button" class="secondary">Try again</button></div>
<p id="msg" class="msg" role="status" aria-live="polite"></p></div>
<script>
const startBtn=document.getElementById("start"),retryBtn=document.getElementById("retry"),msg=document.getElementById("msg");
let fastPoll=null;
async function probe(){try{const r=await fetch("/manifest.webmanifest",{cache:"no-store"});if(r.ok){location.reload();return true}}catch(_){}return false}
startBtn.addEventListener("click",()=>{
  if(fastPoll)return;
  startBtn.disabled=true;startBtn.textContent="Starting Plumber...";
  msg.textContent="Launching the local Plumber backend...";
  location.href="plumber://start";
  const deadline=Date.now()+20000;
  fastPoll=setInterval(async()=>{
    if(await probe()){clearInterval(fastPoll);fastPoll=null;return}
    if(Date.now()>deadline){
      clearInterval(fastPoll);fastPoll=null;
      startBtn.disabled=false;startBtn.textContent="Start Plumber";
      msg.innerHTML="Still not running. Install the macOS launcher once with <code>flux-plumb --install-app</code>, or run <code>flux-plumb</code> in a terminal.";
    }
  },500);
});
retryBtn.addEventListener("click",()=>location.reload());
setInterval(()=>{if(!fastPoll)probe()},4000);
</script></body></html>`;

self.addEventListener("fetch", (event) => {
  if (event.request.mode !== "navigate") return;
  event.respondWith(
    fetch(event.request).catch(
      () => new Response(OFFLINE, { status: 503, headers: { "Content-Type": "text/html; charset=utf-8" } }),
    ),
  );
});
