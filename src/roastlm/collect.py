"""Review dataset from hand-pasted product pages. Pure parsing, no network."""
import hashlib
import json
import os
import re
from pathlib import Path

from bs4 import BeautifulSoup

TARGET_PRODUCTS = 50
N_LOW = 5
N_TOTAL = 10

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+7|[78])(?:[\s\-()]*\d){10}(?!\d)")
_LONG = re.compile(r"\d{9,}")
_LABEL = re.compile(r"^Комментарий:\s*")
_RATING = re.compile(r"^_(\d)0$")


def mask_pii(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _PHONE.sub("[телефон]", text)
    return _LONG.sub("[номер]", text)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def review_id(product_id: str, text: str) -> str:
    return hashlib.sha256(f"{product_id}\n{normalize(text)}".encode()).hexdigest()[:12]


def _clean(s: str) -> str:
    return " ".join(s.split())


def parse_page(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    heading = soup.select_one(".item__heading")
    sku = soup.select_one(".item__sku")
    pid = re.search(r"\d+", sku.get_text()) if sku else None
    pid = pid.group() if pid else None
    if pid is None:
        for a in soup.find_all("a", href=True):
            m = re.search(r"/shop/p/[^?#]*-(\d+)/?(?:[?#]|$)", a["href"])
            if m:
                pid = m.group(1)
                break
    if pid is None:
        raise ValueError("Товар не найден: скопируйте страницу товара целиком (Cmd+A, Cmd+C).")
    blocks = [b for b in soup.select(".reviews__review") if not b.find_parent(class_="reviews__review")]
    if not blocks:
        raise ValueError("Отзывы не найдены: откройте вкладку отзывов и скопируйте страницу снова.")
    reviews = []
    for b in blocks:
        rating = 0
        box = b.select_one(".rating")
        for c in (box.get("class") or []) if box else []:
            m = _RATING.match(c)
            if m:
                rating = int(m.group(1))
        body = b.select_one(".reviews__review-text")
        parts = []
        for p in body.find_all("p", recursive=False) if body else []:
            t = _LABEL.sub("", _clean(p.get_text(" ")))
            if t:
                parts.append(t)
        if rating:
            reviews.append({"rating": rating, "text": "\n".join(parts)})
    if not reviews:
        raise ValueError("Отзывы не найдены: откройте вкладку отзывов и скопируйте страницу снова.")
    return {"product_id": pid, "product_name": _clean(heading.get_text(" ")) if heading else "",
            "reviews": reviews}


def _hkey(seed, rid):
    return hashlib.sha256(f"{seed}:{rid}".encode()).hexdigest()


def select(reviews, n_low=N_LOW, n_total=N_TOTAL, seed=0):
    ordered = sorted(reviews, key=lambda r: _hkey(seed, r["review_id"]))
    low = [r for r in ordered if r["rating"] <= 3]
    high = [r for r in ordered if r["rating"] >= 4]
    chosen = low[:n_low] + high[:n_low]
    taken = {r["review_id"] for r in chosen}
    rest = [r for r in ordered if r["review_id"] not in taken]
    chosen += rest[: max(0, n_total - len(chosen))]
    return sorted(chosen, key=lambda r: _hkey(seed, r["review_id"]))


class Store:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pasted_path = self.dir / "pasted.jsonl"
        self.reviews_path = self.dir / "reviews.jsonl"
        self.pasted = []
        if self.pasted_path.exists():
            self.pasted = [json.loads(line) for line in self.pasted_path.read_text("utf-8").splitlines() if line]
        self._seen = {normalize(r["text"]) for r in self.pasted}

    def _write(self, path, rows):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        os.replace(tmp, path)

    def _selected(self):
        by = {}
        for r in self.pasted:
            by.setdefault(r["product_id"], []).append(r)
        return by, [r for rs in by.values() for r in select(rs)]

    def add(self, parsed):
        pid, name = parsed["product_id"], parsed["product_name"]
        added = duplicates = skipped = 0
        for r in parsed["reviews"]:
            text = mask_pii(r["text"])
            norm = normalize(text)
            if sum(c.isalpha() for c in norm) < 3:
                skipped += 1
            elif norm in self._seen:
                duplicates += 1
            else:
                self._seen.add(norm)
                self.pasted.append({"review_id": review_id(pid, text), "product_id": pid,
                                    "product_name": name, "rating": r["rating"], "text": text})
                added += 1
        self._write(self.pasted_path, self.pasted)
        self._write(self.reviews_path, self._selected()[1])
        return {"product_id": pid, "product_name": name, "added": added,
                "duplicates": duplicates, "skipped": skipped}

    def progress(self):
        by, _ = self._selected()
        products = []
        for pid, rs in by.items():
            sel = select(rs)
            low = sum(r["rating"] <= 3 for r in rs)
            sel_low = sum(r["rating"] <= 3 for r in sel)
            products.append({
                "product_id": pid, "product_name": rs[0]["product_name"],
                "low": low, "high": len(rs) - low, "selected": len(sel),
                "need_low": max(0, N_LOW - sel_low),
                "need_high": max(0, N_TOTAL - N_LOW - (len(sel) - sel_low)),
                "need_total": max(0, N_TOTAL - len(sel)),
                # few negatives is fine (filled with positives), no positives means a paste is missing
                "complete": len(sel) >= N_TOTAL and len(sel) - sel_low >= N_TOTAL - N_LOW,
            })
        return {"products": products, "complete": sum(p["complete"] for p in products),
                "total": len(products), "target": TARGET_PRODUCTS}
