#!/usr/bin/env python3
"""Cek model AI: bisa dipakai atau tidak (termasuk tes bikin naskah), plus petunjuk free / berbayar.

Tanpa dependensi tambahan (library standar Python 3.9+).
Daftar provider, env var key, dan contoh model ada di models.json (bisa kamu edit).

Contoh:
  python check_models.py --providers                         # provider + link ambil API key
  python check_models.py --list all --json models_found.json # simpan semua model yang terlihat oleh key

  # List lalu langsung cek di satu run (tanpa download/upload file):
  python check_models.py --list gemini --check-listed --match flash --limit 10 --task naskah

  # Cek dari file models_found.json yang sudah ada:
  python check_models.py --from-found models_found.json --provider groq --limit 10 --task naskah

  python check_models.py --preset gemini                     # model contoh di models.json
  python check_models.py --models "gemini:gemini-2.5-flash,claude:claude-haiku-5-5" --task naskah
  python check_models.py --interactive                       # masukkan model -> cek -> lanjut / exit

--task ping   : tes singkat (default), cukup model merespons.
--task naskah : minta model menulis naskah pendek; dianggap bisa dipakai hanya kalau teksnya keluar.

Kolom BIAYA hanya petunjuk (dari bukti error API atau models.json). Cek pricing resmi provider.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT = 60
HERE = Path(__file__).resolve().parent

PING_PROMPT = "Reply with the single word: pong"
NASKAH_PROMPT = ("Tulis naskah narasi singkat (2-3 kalimat) dalam bahasa Indonesia "
                 "tentang rutinitas pagi yang sederhana.")
SETTINGS = {"prompt": PING_PROMPT, "max_tokens": 16, "task": "ping"}

# Kata kunci model yang bukan model teks/chat, dilewati saat cek dari hasil list
NON_CHAT = ["embed", "tts", "whisper", "image", "imagen", "veo", "moderation", "transcribe",
            "audio", "realtime", "rerank", "guard", "dall-e", "speech", "sora"]

PROVIDERS = {}
ALIASES = {}

LABELS = {
    "USABLE": "BISA DIPAKAI",
    "EMPTY": "OK TAPI TEKS KOSONG",
    "NO_CREDIT": "TIDAK ADA KREDIT/SALDO",
    "FREE_TIER_NO": "TIDAK ADA FREE TIER",
    "RATE_LIMITED": "KENA LIMIT (key OK)",
    "NOT_FOUND": "MODEL TIDAK ADA",
    "NO_ACCESS": "TIDAK ADA AKSES",
    "KEY_INVALID": "API KEY TIDAK VALID",
    "NO_KEY": "KEY BELUM DISET",
    "BAD_REQUEST": "REQUEST DITOLAK",
    "ERROR": "ERROR",
}


# ---------------------------------------------------------------- config

def load_config(path):
    global PROVIDERS, ALIASES
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    PROVIDERS = data["providers"]
    ALIASES = {}
    for name, cfg in PROVIDERS.items():
        ALIASES[name.lower()] = name
        for a in cfg.get("aliases", []):
            ALIASES[a.lower()] = name


def get_key(cfg):
    for env in [cfg["key_env"]] + cfg.get("key_env_alt", []):
        val = os.environ.get(env, "").strip()
        if val:
            return val
    return ""


# ---------------------------------------------------------------- HTTP

def http_json(method, url, headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "check-models/1.0")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw, status = resp.read().decode(), resp.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode(errors="replace"), e.code
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw


def error_text(payload):
    if isinstance(payload, dict):
        err = payload.get("error", payload)
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    return str(payload)


# ---------------------------------------------------------------- panggilan per tipe API

def list_models(cfg, key):
    base = cfg["base_url"].rstrip("/")
    t = cfg["type"]
    if t == "openai":
        code, p = http_json("GET", f"{base}/models", {"Authorization": f"Bearer {key}"})
        ids = [m["id"] for m in p.get("data", [])] if code == 200 and isinstance(p, dict) else []
    elif t == "anthropic":
        code, p = http_json("GET", f"{base}/models?limit=1000",
                            {"x-api-key": key, "anthropic-version": "2023-06-01"})
        ids = [m["id"] for m in p.get("data", [])] if code == 200 and isinstance(p, dict) else []
    else:  # gemini
        code, p = http_json("GET", f"{base}/models?pageSize=1000", {"x-goog-api-key": key})
        ids = []
        if code == 200 and isinstance(p, dict):
            for m in p.get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    ids.append(m["name"].split("/", 1)[-1])
    return code, p, sorted(ids)


def call_model(cfg, key, model):
    base = cfg["base_url"].rstrip("/")
    t = cfg["type"]
    prompt, max_tokens = SETTINGS["prompt"], SETTINGS["max_tokens"]
    if t == "openai":
        return http_json(
            "POST", f"{base}/chat/completions", {"Authorization": f"Bearer {key}"},
            {"model": model, "messages": [{"role": "user", "content": prompt}],
             cfg.get("tokens_param", "max_tokens"): max_tokens})
    if t == "anthropic":
        return http_json(
            "POST", f"{base}/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            {"model": model, "max_tokens": max_tokens,
             "messages": [{"role": "user", "content": prompt}]})
    return http_json(
        "POST", f"{base}/models/{model}:generateContent", {"x-goog-api-key": key},
        {"contents": [{"parts": [{"text": prompt}]}]})


def extract_text(ptype, payload):
    try:
        if ptype == "openai":
            msg = payload["choices"][0]["message"]
            return (msg.get("content") or "").strip()
        if ptype == "anthropic":
            return "".join(b.get("text", "") for b in payload.get("content", [])).strip()
        parts = payload["candidates"][0]["content"].get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- klasifikasi

def classify(ptype, code, payload):
    """Return (status, detail_singkat)."""
    if code is None:
        return "ERROR", str(payload)[:160]
    msg = error_text(payload)
    low = msg.lower()
    blob = payload.lower() if isinstance(payload, str) else json.dumps(payload).lower()
    short = " ".join(msg.split())[:160]

    if 200 <= code < 300:
        return "USABLE", ""
    if code == 401 or (code == 400 and "api key" in low and ("not valid" in low or "invalid" in low)):
        return "KEY_INVALID", short
    if code == 403:
        return "NO_ACCESS", short
    if code == 404:
        return "NOT_FOUND", short
    if code == 402:
        return "NO_CREDIT", short
    if code == 429:
        if re.search(r"limit\W{0,4}:\s*0\b", blob):
            return "FREE_TIER_NO", short
        if "insufficient_quota" in blob or ("billing" in low and ptype == "openai"):
            return "NO_CREDIT", short
        return "RATE_LIMITED", short
    if code == 400 and ("credit balance" in low or ("insufficient" in low and "balance" in low)):
        return "NO_CREDIT", short
    return ("BAD_REQUEST" if code == 400 else "ERROR"), f"HTTP {code}: {short}"


def cost_info(cfg, model, status):
    if status == "FREE_TIER_NO":
        return "berbayar (tidak ada free tier)"
    suffix = cfg.get("free_suffix")
    if suffix and model.endswith(suffix):
        return "gratis dengan limit (model " + suffix + ")"
    best, best_len = None, -1
    for prefix, text in cfg.get("cost_overrides", {}).items():
        if model.startswith(prefix) and len(prefix) > best_len:
            best, best_len = text, len(prefix)
    return best or cfg.get("cost_hint", "tidak diketahui, cek pricing resmi")


# ---------------------------------------------------------------- inti

def parse_specs(text, default_provider=None):
    specs = []
    for tok in re.split(r"[,\s]+", text or ""):
        if not tok:
            continue
        head, sep, rest = tok.partition(":")
        if sep and head.lower() in ALIASES:
            prov, model = ALIASES[head.lower()], rest
        else:
            prov, model = default_provider, tok
        if not prov:
            raise ValueError(f"Provider untuk '{tok}' belum ditentukan (pakai prefix, mis. gemini:{tok})")
        if model.startswith("models/"):
            model = model[7:]
        specs.append((prov, model))
    return specs


def check_one(provider, model):
    cfg = PROVIDERS[provider]
    key = get_key(cfg)
    if not key:
        return {"provider": provider, "model": model, "status": "NO_KEY", "http": "-", "ms": "-",
                "cost": cost_info(cfg, model, "NO_KEY"), "detail": f"set secret/env {cfg['key_env']}"}
    t0 = time.time()
    code, payload = call_model(cfg, key, model)
    ms = int((time.time() - t0) * 1000)
    status, detail = classify(cfg["type"], code, payload)
    if status == "USABLE" and SETTINGS["task"] != "ping":
        text = extract_text(cfg["type"], payload)
        if text:
            detail = "teks: " + " ".join(text.split())[:80]
        else:
            status = "EMPTY"
            detail = "respons 200 tapi teks kosong (model reasoning? coba --max-tokens lebih besar)"
    return {"provider": provider, "model": model, "status": status, "http": code or "-",
            "ms": ms, "cost": cost_info(cfg, model, status), "detail": detail}


def print_rows(rows):
    if not rows:
        return
    headers = ["PROVIDER", "MODEL", "STATUS", "HTTP", "MS", "BIAYA"]
    table = [[r["provider"], r["model"], LABELS[r["status"]], str(r["http"]), str(r["ms"]), r["cost"]]
             for r in rows]
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for row in table:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    print()
    for r in rows:
        if r["detail"]:
            print(f"  - {r['provider']}:{r['model']} -> {r['detail']}")
    ok = sum(1 for r in rows if r["status"] == "USABLE")
    print(f"\nRingkas: {ok} bisa dipakai dari {len(rows)} yang dicek\n")


def append_summary(text):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def write_summary(rows):
    if not rows:
        return
    ok = [r for r in rows if r["status"] == "USABLE"]
    lines = [f"### Hasil cek model (tes: {SETTINGS['task']})", "",
             f"**{len(ok)} bisa dipakai dari {len(rows)} yang dicek**", "",
             "| Provider | Model | Status | HTTP | ms | Biaya |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        icon = "✅" if r["status"] == "USABLE" else "❌"
        lines.append(f"| {r['provider']} | `{r['model']}` | {icon} {LABELS[r['status']]} | "
                     f"{r['http']} | {r['ms']} | {r['cost']} |")
    notes = [f"- `{r['provider']}:{r['model']}`: {r['detail']}" for r in rows if r["detail"]]
    if notes:
        lines += ["", "**Detail**", ""] + notes
    lines += ["", "_Kolom Biaya = petunjuk, bukan jaminan. Cek halaman pricing resmi provider._", ""]
    append_summary("\n".join(lines))


def run_specs(specs):
    if not specs:
        print("Tidak ada model yang cocok untuk dicek.")
        return []
    rows = [check_one(p, m) for p, m in specs]
    print_rows(rows)
    write_summary(rows)
    return rows


def preset_specs(name):
    names = [n for n in PROVIDERS if get_key(PROVIDERS[n])] if name == "all" else [name]
    if name == "all" and not names:
        print("Tidak ada API key yang diset untuk provider mana pun.")
    return [(n, m) for n in names for m in PROVIDERS[n].get("models", [])]


def specs_from_found(found, provider=None, match=None, limit=20, include_all=False):
    pats = [m.strip().lower() for m in (match or "").split(",") if m.strip()]
    specs = []
    for prov, ids in found.items():
        if prov not in PROVIDERS or (provider and prov != provider):
            continue
        sel = []
        for i in ids:
            low = i.lower()
            if pats and not any(p in low for p in pats):
                continue
            if not include_all and any(x in low for x in NON_CHAT):
                continue
            sel.append(i)
        if limit and len(sel) > limit:
            print(f"[{prov}] {len(sel)} model cocok, hanya {limit} pertama yang dicek (atur --limit, 0 = semua)")
            sel = sel[:limit]
        specs += [(prov, i) for i in sel]
    return specs


def do_list(name, json_out):
    """Return (exit_code, found_dict)."""
    names = [n for n in PROVIDERS if get_key(PROVIDERS[n])] if name == "all" else [name]
    if not names:
        print("Tidak ada API key yang diset untuk provider mana pun.")
        return 2, {}
    found, rc = {}, 0
    for n in names:
        cfg = PROVIDERS[n]
        key = get_key(cfg)
        if not key:
            print(f"[{n}] {cfg['key_env']} belum diset")
            rc = 2
            continue
        code, payload, ids = list_models(cfg, key)
        if code != 200:
            status, detail = classify(cfg["type"], code, payload)
            print(f"[{n}] gagal list model: {LABELS[status]} {detail}")
            rc = 1
            continue
        found[n] = ids
        print(f"\n[{n}] {len(ids)} model terlihat oleh API key ini")
        print("\n".join(f"  {i}" for i in ids))
    if json_out and found:
        Path(json_out).write_text(json.dumps(found, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nDisimpan ke {json_out}")
    if found:
        append_summary("### Model yang terlihat oleh API key\n\n" + "\n".join(
            f"**{n}** ({len(ids)})\n\n" + "\n".join(f"- `{i}`" for i in ids) + "\n"
            for n, ids in found.items()))
    return (0 if found else rc), found


def show_providers():
    print(f"{'PROVIDER':<11} {'ENV VAR / SECRET':<20} {'KEY':<6} AMBIL API KEY")
    print("-" * 78)
    lines = ["### Provider & link API key", "", "| Provider | Secret | Key | Link | Biaya (petunjuk) |",
             "|---|---|---|---|---|"]
    for n, cfg in PROVIDERS.items():
        has = "ada" if get_key(cfg) else "belum"
        print(f"{n:<11} {cfg['key_env']:<20} {has:<6} {cfg['signup']}")
        lines.append(f"| {n} | `{cfg['key_env']}` | {has} | {cfg['signup']} | {cfg.get('cost_hint', '')} |")
    append_summary("\n".join(lines) + "\n")


def interactive(default_provider):
    all_rows = []
    while True:
        try:
            raw = input("\nMasukkan model (mis. gemini:gemini-2.5-flash, boleh banyak, pisah koma): ").strip()
        except EOFError:
            break
        if not raw:
            continue
        try:
            specs = parse_specs(raw, default_provider)
        except ValueError as e:
            print(e)
            continue
        all_rows += run_specs(specs)
        try:
            choice = input("[1] Cek model lain   [2] Exit  > ").strip()
        except EOFError:
            break
        if choice != "1":
            break
    return all_rows


def main():
    ap = argparse.ArgumentParser(description="Cek model AI")
    ap.add_argument("--config", default=str(HERE / "models.json"), help="path models.json")
    ap.add_argument("--models", help="model, pisah koma/spasi. Format: model atau provider:model")
    ap.add_argument("--provider", help="provider default / filter provider")
    ap.add_argument("--preset", help="cek model contoh dari models.json: nama provider atau 'all'")
    ap.add_argument("--list", dest="list_name", help="tampilkan model yang terlihat oleh key: provider atau 'all'")
    ap.add_argument("--json", dest="json_out", help="simpan hasil --list ke file JSON")
    ap.add_argument("--check-listed", action="store_true", help="setelah --list, langsung cek model hasilnya")
    ap.add_argument("--from-found", help="cek model dari file hasil --list (mis. models_found.json)")
    ap.add_argument("--match", default="", help="filter nama model (substring, pisah koma), mis. flash,haiku")
    ap.add_argument("--limit", type=int, default=20, help="maks model per provider yang dicek (0 = semua)")
    ap.add_argument("--include-all", action="store_true", help="jangan lewati model non-chat (embedding, tts, dll)")
    ap.add_argument("--task", choices=["ping", "naskah"], default="ping", help="jenis tes")
    ap.add_argument("--prompt", help="prompt sendiri untuk tes (menimpa --task)")
    ap.add_argument("--max-tokens", type=int, help="batas token jawaban tes")
    ap.add_argument("--providers", action="store_true", help="daftar provider + link API key")
    ap.add_argument("--interactive", action="store_true", help="mode interaktif (lanjut / exit)")
    ap.add_argument("--fail-on-unusable", action="store_true", help="exit 1 jika ada model tidak bisa dipakai")
    args = ap.parse_args()

    try:
        load_config(args.config)
    except Exception as e:
        print(f"Gagal membaca {args.config}: {e}")
        return 2

    SETTINGS["task"] = args.task
    if args.task == "naskah":
        SETTINGS.update(prompt=NASKAH_PROMPT, max_tokens=300)
    if args.prompt:
        SETTINGS.update(prompt=args.prompt, max_tokens=300, task="custom")
    if args.max_tokens:
        SETTINGS["max_tokens"] = args.max_tokens

    def norm(name):
        n = ALIASES.get(name.lower()) or (name.lower() if name.lower() == "all" else None)
        if not n:
            print(f"Provider tidak dikenal: {name}. Pilihan: {', '.join(PROVIDERS)}, all")
            sys.exit(2)
        return n

    provider = None
    if args.provider and args.provider.lower() != "all":
        provider = norm(args.provider)

    if args.providers:
        show_providers()
        return 0

    rows = []
    if args.list_name:
        rc, found = do_list(norm(args.list_name), args.json_out)
        if not args.check_listed:
            return rc
        if not found:
            return rc
        rows = run_specs(specs_from_found(found, provider, args.match, args.limit, args.include_all))
    elif args.from_found:
        try:
            found = json.loads(Path(args.from_found).read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Gagal membaca {args.from_found}: {e}")
            return 2
        rows = run_specs(specs_from_found(found, provider, args.match, args.limit, args.include_all))
    elif args.interactive:
        rows = interactive(provider)
    elif args.preset:
        rows = run_specs(preset_specs(norm(args.preset)))
    elif args.models:
        try:
            specs = parse_specs(args.models, provider)
        except ValueError as e:
            print(e)
            return 2
        rows = run_specs(specs)
    else:
        ap.print_help()
        return 2

    if args.fail_on_unusable and any(r["status"] != "USABLE" for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
