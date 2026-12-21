// Runs inside a kaspi.kz tab (browser console / automation). Collects low-rated reviews into localStorage.
// Not saved: author names, dates, order numbers. Stops on the first non-200 answer (no retries, no workarounds).
// Resumable: rows and seen product ids live in localStorage (roast_rows, roast_seen).
// Usage: startCollect({pages: [["tvs", 0], ["food", 1], ...], skip: ["100208094", ...]}); progress in window.__c.
// Export: scripts/collect_auto.py serves /in, which saves base64 JSON from the URL fragment to data/auto/raw.jsonl.
window.startCollect = async function ({pages, skip, perProduct = 10, perPage = 16, minReviews = 50, pause = 1000}) {
  // the pause runs in a worker: timers of a hidden tab are throttled
  const w = new Worker(URL.createObjectURL(new Blob(['onmessage = e => setTimeout(() => postMessage(0), e.data)'], {type: 'text/javascript'})));
  const sleep = ms => new Promise(r => { w.onmessage = r; w.postMessage(ms); });
  const words = s => (s || "").trim().split(/\s+/).filter(Boolean).length;
  const cut = s => (s || "").trim().slice(0, 400);
  const rows = JSON.parse(localStorage.getItem("roast_rows") || "[]");
  const seen = new Set([...skip, ...JSON.parse(localStorage.getItem("roast_seen") || "[]"), ...rows.map(r => r.product_id)]);
  const c = window.__c = {rows, products: 0, pages: 0, empty: [], stopped: null, done: false, seen};
  const save = () => { localStorage.setItem("roast_rows", JSON.stringify(c.rows)); localStorage.setItem("roast_seen", JSON.stringify([...c.seen])); };
  for (const [code, page] of pages) {
    const q = encodeURIComponent(`:category:${code}:availableInZones:Magnum_ZONE1`);
    const list = await fetch(`/yml/product-view/pl/results?q=${q}&page=${page}&all=false&fl=true&ui=d&i=-1&c=750000000`);
    if (list.status !== 200) { c.stopped = `category ${code}: ${list.status}`; break; }
    const cards = ((await list.json()).data || []).filter(p => p.reviewsQuantity >= minReviews && !c.seen.has(p.id))
      .sort((a, b) => b.reviewsQuantity - a.reviewsQuantity).slice(0, perPage);
    if (!cards.length) c.empty.push(code);
    await sleep(pause);
    for (const p of cards) {
      c.seen.add(p.id);
      const r = await fetch(`/yml/review-view/api/v1/reviews/product/${p.id}?baseProductCode&orderCode&filter=NEGATIVE&sort=POPULARITY&limit=30&merchantCodes&withAgg=false`);
      if (r.status !== 200) { c.stopped = `product ${p.id}: ${r.status}`; break; }
      let kept = 0;
      for (const d of (await r.json()).data || []) {
        const cm = d.comment || {};
        if (d.rating > 3 || words(cm.minus) + words(cm.text) < 5 || kept >= perProduct) continue;
        c.rows.push({review_id: d.id, product_id: p.id, product_name: p.title, category: code, rating: d.rating,
                     plus: cut(cm.plus), minus: cut(cm.minus), text: cut(cm.text)});
        kept++;
      }
      c.products++;
      if (c.products % 10 === 0) save();
      await sleep(pause);
    }
    if (c.stopped) break;
    c.pages++;
    save();
  }
  save();
  c.done = true;
  w.terminate();
};
