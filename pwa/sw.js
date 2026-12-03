// DeckFlow DJ – service worker: offline režim + izolace (COOP/COEP) pro vícevláknové AI
const V = 'deckflow-__BUILD__';
const CORE = ['./', './index.html', './manifest.webmanifest', './icon-192.png', './icon-512.png', './icon-maskable.png'];
self.addEventListener('install', e => { e.waitUntil(caches.open(V).then(c => c.addAll(CORE)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
function isolate(r) {
  if (!r || r.status === 0 || r.type === 'opaque') return r;
  const h = new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}
self.addEventListener('fetch', e => {
  const req = e.request; const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin) return;
  const isPage = req.mode === 'navigate' || url.pathname.endsWith('/index.html') || url.pathname.endsWith('/');
  e.respondWith((async () => {
    const cache = await caches.open(V);
    if (isPage) { // síť napřed (aktualizace), jinak z mezipaměti
      try { const r = await fetch(req); if (r.ok) cache.put(req, r.clone()); return isolate(r); }
      catch (err) { const c = await cache.match(req) || await cache.match('./index.html'); return isolate(c); }
    }
    const c = await cache.match(req, { ignoreSearch: true });
    if (c) return isolate(c);
    const r = await fetch(req);
    if (r.ok && !url.pathname.endsWith('available.json')) cache.put(req, r.clone());
    return isolate(r);
  })());
});
