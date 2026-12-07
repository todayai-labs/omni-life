"""Verify and reproduce all Omni-Life Benchmark paper tables from sanitized raw model outputs."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

FORBIDDEN_PATTERNS = [
    ("abs_local_path", re.compile(r"/Users/|/home/[A-Za-z0-9._-]+/|/mnt/|/opt/[A-Za-z0-9._-]+/")),
    ("human_id", re.compile(r"human-00\d", re.I)),
    ("api_key_prefix", re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}|AKLT[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{20,}|gh[po]_[A-Za-z0-9]{20,})")),
    ("ipv4_literal", re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")),
]

NON_OUTPUT_FORBIDDEN = re.compile(
    r"[\u4e00-\u9fff]|\br3\.[0-9]\b|\br3[345]\b",
    re.I,
)
RAW_OUTPUT_FIELDS = {"raw_output", "audio_onset_asr_native_text", "record", "capture_audit"}

EXPECTED_EXCLUSIVE_WINS = {
    "seed-realtime": 31,
    "sage-interaction": 16,
    "moss-vl-realtime": 2,
    "realtime-venus-omni": 2,
    "duplexomni-s1": 2,
    "gemini-3.8-live": 1,
    "qwen3.8-omni-flash-realtime": 1,
    "gander": 1,
}

EXPECTED_TABLE3 = {
    "seed-realtime": (40.50, 26.26, 81.55, 24.50, 76.25, 30.00, 21.25, 77.25, 27.50),
    "gemini-3.8-live": (28.75, 5.05, 97.09, 43.00, 86.50, 47.25, 45.25, 88.00, 49.00),
    "qwen3.8-omni-flash-realtime": (26.50, 4.71, 89.32, 50.00, 85.00, 56.50, 49.00, 83.50, 56.50),
    "sage-interaction": (17.75, 14.14, 28.16, 17.00, 64.75, 21.00, 14.50, 63.25, 19.50),
    "moss-vl-realtime": (27.75, 9.76, 79.61, 11.25, 43.75, 21.75, 11.75, 44.25, 23.50),
    "minicpm-o-4.5-local": (27.00, 3.03, 96.12, 19.00, 64.50, 23.00, 12.50, 60.75, 16.75),
    "realtime-venus-omni": (25.50, 3.70, 88.35, 20.00, 63.50, 23.00, 13.00, 46.00, 20.75),
    "gander": (28.00, 3.37, 99.03, 17.50, 52.25, 28.00, 6.75, 51.25, 13.25),
    "duplexomni-s1": (1.25, 1.68, 0.00, 1.00, 28.00, 5.00, 6.50, 32.75, 15.75),
    "aura": (5.25, 0.00, 20.39, 25.75, 83.75, 28.50, 26.50, 73.75, 31.50),
    "joyai-vl-interaction": (0.00, 0.00, 0.00, 16.00, 78.50, 19.25, 19.75, 73.00, 25.75),
}

EXPECTED_TABLE9 = {
    ("seed-realtime", "B0"): (26.26, 81.55),
    ("seed-realtime", "Q-structured"): (24.58, 83.50),
    ("seed-realtime", "R5"): (27.27, 77.67),
    ("seed-realtime", "R3"): (28.28, 76.70),
    ("seed-realtime", "R2"): (27.61, 73.79),
    ("seed-realtime", "R1"): (27.95, 75.73),
    ("seed-realtime", "R0.5"): (28.62, 74.76),
    ("gemini-3.8-live", "B0"): (5.05, 97.09),
    ("gemini-3.8-live", "Q-structured"): (3.03, 98.06),
    ("gemini-3.8-live", "R5"): (8.75, 53.40),
    ("gemini-3.8-live", "R3"): (5.39, 36.89),
    ("gemini-3.8-live", "R2"): (6.40, 31.07),
    ("gemini-3.8-live", "R1"): (1.35, 33.98),
    ("gemini-3.8-live", "R0.5"): (1.35, 55.34),
    ("qwen3.8-omni-flash-realtime", "B0"): (4.71, 89.32),
    ("qwen3.8-omni-flash-realtime", "Q-structured"): (6.40, 89.32),
    ("qwen3.8-omni-flash-realtime", "R5"): (6.06, 89.32),
    ("qwen3.8-omni-flash-realtime", "R3"): (5.05, 89.32),
    ("qwen3.8-omni-flash-realtime", "R2"): (5.39, 90.29),
    ("qwen3.8-omni-flash-realtime", "R1"): (5.72, 89.32),
    ("qwen3.8-omni-flash-realtime", "R0.5"): (4.38, 89.32),
    ("minicpm-o-4.5-local", "B0"): (3.03, 96.12),
    ("minicpm-o-4.5-local", "Q-structured"): (4.04, 96.12),
    ("minicpm-o-4.5-local", "R5"): (4.38, 89.32),
    ("minicpm-o-4.5-local", "R3"): (4.38, 90.29),
    ("minicpm-o-4.5-local", "R2"): (5.05, 90.29),
    ("minicpm-o-4.5-local", "R1"): (4.71, 80.58),
    ("minicpm-o-4.5-local", "R0.5"): (9.09, 50.49),
    ("realtime-venus-omni", "B0"): (3.70, 88.35),
    ("realtime-venus-omni", "Q-structured"): (3.37, 87.38),
    ("realtime-venus-omni", "R5"): (3.70, 33.98),
    ("realtime-venus-omni", "R3"): (0.67, 2.91),
    ("realtime-venus-omni", "R2"): (2.02, 7.77),
    ("realtime-venus-omni", "R1"): (4.38, 26.21),
    ("realtime-venus-omni", "R0.5"): (1.68, 0.97),
}

EXPECTED_APPENDIX_B = {
    # model: (action_counts(inform, warn, feedback, answer, count, summarize), horizon_counts(1_ev, 2_ev, 3+_ev, count))
    "gander": ((7, 0, 0, 3, 0, 0), (10, 0, 0, 0)),
    "moss-vl-realtime": ((15, 10, 0, 4, 0, 0), (28, 1, 0, 0)),
    "minicpm-o-4.5-local": ((4, 1, 0, 4, 0, 0), (9, 0, 0, 0)),
    "realtime-venus-omni": ((8, 3, 0, 0, 0, 0), (11, 0, 0, 0)),
    "sage-interaction": ((19, 16, 4, 3, 0, 0), (41, 1, 0, 0)),
    "aura": ((0, 0, 0, 0, 0, 0), (0, 0, 0, 0)),
    "duplexomni-s1": ((3, 2, 0, 0, 0, 0), (5, 0, 0, 0)),
    "joyai-vl-interaction": ((0, 0, 0, 0, 0, 0), (0, 0, 0, 0)),
    "seed-realtime": ((31, 29, 7, 11, 0, 0), (77, 1, 0, 0)),
    "gemini-3.8-live": ((8, 1, 0, 6, 0, 0), (15, 0, 0, 0)),
    "qwen3.8-omni-flash-realtime": ((8, 1, 0, 5, 0, 0), (14, 0, 0, 0)),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl_gz(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
        if line.strip()
    ]


def verify_manifest(results_dir: Path) -> int:
    manifest = results_dir / "manifest.sha256"
    lines = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    listed = set()
    for line in lines:
        digest, rel = line.split("  ", 1)
        listed.add(rel)
        fp = results_dir / rel
        if not fp.is_file():
            raise AssertionError(f"Missing manifest file: {rel}")
        actual = sha256_file(fp)
        if actual != digest:
            raise AssertionError(f"SHA-256 mismatch for {rel}: {actual} != {digest}")
    on_disk = {
        fp.relative_to(results_dir).as_posix()
        for fp in results_dir.rglob("*")
        if fp.is_file() and fp.name != "manifest.sha256"
    }
    unlisted = sorted(on_disk - listed)
    if unlisted:
        raise AssertionError(f"Unlisted files under results/: {unlisted}")
    return len(lines)


def verify_hygiene(results_dir: Path) -> int:
    scanned = 0
    for fp in sorted(results_dir.rglob("*")):
        if not fp.is_file() or fp.name == "manifest.sha256":
            continue
        rel = fp.relative_to(results_dir).as_posix()
        raw = gzip.decompress(fp.read_bytes()) if fp.suffix == ".gz" else fp.read_bytes()
        text = raw.decode("utf-8", errors="ignore")
        scanned += 1
        for pat_name, pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                raise AssertionError(f"Privacy/hygiene violation [{pat_name}] in {rel}: {m.group(0)!r}")
        if rel.startswith(("evidence/reply-trace/", "evidence/judge-receipts/", "evidence/gemini/")):
            continue
        if rel.endswith(".jsonl.gz"):
            for ln, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                for k, v in obj.items():
                    if k in RAW_OUTPUT_FIELDS:
                        continue
                    sv = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                    m2 = NON_OUTPUT_FORBIDDEN.search(sv)
                    if m2:
                        raise AssertionError(f"Non-output hygiene violation in {rel}:{ln} [{k}]: {m2.group(0)!r}")
        else:
            for ln, line in enumerate(text.splitlines(), 1):
                m2 = NON_OUTPUT_FORBIDDEN.search(line)
                if m2:
                    raise AssertionError(f"Metadata hygiene violation in {rel}:{ln}: {m2.group(0)!r}")
    return scanned


def verify_table3_and_table5(results_dir: Path):
    summary_csv = {r["model"]: r for r in csv.DictReader((results_dir / "summary.csv").open(encoding="utf-8"))}
    scenario_csv = {r["model"]: r for r in csv.DictReader((results_dir / "scenario-full-correct.csv").open(encoding="utf-8"))}
    assert set(summary_csv) == set(EXPECTED_TABLE3) and set(scenario_csv) == set(EXPECTED_TABLE3)

    sc_totals = {"D01": 0, "D02": 0, "D03": 0, "D04": 0, "D05": 0}
    sc_model_means = Counter()

    for model, exp_tuple in EXPECTED_TABLE3.items():
        st_recs = load_jsonl_gz(results_dir / "streaming" / f"{model}.jsonl.gz")
        assert len(st_recs) == 400, f"{model}: streaming count {len(st_recs)} != 400"
        int_recs = [r for r in st_recs if r["group"] == "intervention"]
        sil_recs = [r for r in st_recs if r["group"] == "silence"]
        assert len(int_recs) == 297 and len(sil_recs) == 103

        full_all = round(100 * sum(1 for r in st_recs if r["full_correct"]) / 400, 2)
        interv_fc = round(100 * sum(1 for r in int_recs if r["full_correct"]) / 297, 2)
        sil_succ = round(100 * sum(1 for r in sil_recs if r["full_correct"]) / 103, 2)

        sc_row = scenario_csv[model]
        for code in sc_totals:
            sub = [r for r in int_recs if r["scenario_code"] == code]
            sc_totals[code] = len(sub)
            n_ok = sum(1 for r in sub if r["full_correct"])
            pct = round(100 * n_ok / len(sub), 2)
            assert int(sc_row[f"{code}_correct"]) == n_ok and round(float(sc_row[f"{code}_pct"]), 2) == pct, (
                f"scenario-full-correct.csv mismatch for {model}/{code}"
            )
            sc_model_means[code] += 100 * n_ok / len(sub)

        qa_recs = load_jsonl_gz(results_dir / "qa" / f"{model}.jsonl.gz")
        assert len(qa_recs) == 1600, f"{model}: QA count {len(qa_recs)} != 1600"

        by_lang = {}
        for lang in ("zh", "en"):
            l_recs = [r for r in qa_recs if r["lang"] == lang]
            assert len(l_recs) == 800
            c_map = {r["case_id"]: r["correct"] for r in l_recs if r["track"] == "content"}
            t_map = {r["case_id"]: r["correct"] for r in l_recs if r["track"] == "timing"}
            assert len(c_map) == 400 and len(t_map) == 400
            c_pct = round(100 * sum(c_map.values()) / 400, 2)
            t_pct = round(100 * sum(t_map.values()) / 400, 2)
            j_pct = round(100 * sum(c_map[c] and t_map[c] for c in c_map) / 400, 2)
            by_lang[lang] = (j_pct, c_pct, t_pct)

        got = (full_all, interv_fc, sil_succ, *by_lang["zh"], *by_lang["en"])
        assert got == exp_tuple, f"Table 3 mismatch for {model}: got {got} != expected {exp_tuple}"

        s_row = summary_csv[model]
        csv_tuple = (
            round(float(s_row["full_correct_all_pct"]), 2),
            round(float(s_row["intervention_pct"]), 2),
            round(float(s_row["silence_pct"]), 2),
            round(float(s_row["zh_joint_pct"]), 2),
            round(float(s_row["zh_content_pct"]), 2),
            round(float(s_row["zh_timing_pct"]), 2),
            round(float(s_row["en_joint_pct"]), 2),
            round(float(s_row["en_content_pct"]), 2),
            round(float(s_row["en_timing_pct"]), 2),
        )
        assert csv_tuple == exp_tuple, f"summary.csv mismatch for {model}: {csv_tuple} != {exp_tuple}"

    assert sc_totals == {"D01": 103, "D02": 69, "D03": 38, "D04": 41, "D05": 46}
    means = {k: round(sc_model_means[k] / 11, 2) for k in sc_totals}
    assert means == {"D01": 7.59, "D02": 5.14, "D03": 6.94, "D04": 7.54, "D05": 4.94}, f"Table 5 mean mismatch: {means}"


def verify_table7_and_table8(results_dir: Path):
    blind_recs = load_jsonl_gz(results_dir / "ablations/blind-qa-qwen38-flash.jsonl.gz")
    assert len(blind_recs) == 1600
    for lang, exp_c, exp_t, exp_j in [("zh", 66.25, 28.75, 18.25), ("en", 66.75, 30.00, 20.75)]:
        c_map = {r["case_id"]: r["correct"] for r in blind_recs if r["lang"] == lang and r["track"] == "content"}
        t_map = {r["case_id"]: r["correct"] for r in blind_recs if r["lang"] == lang and r["track"] == "timing"}
        c_pct = round(100 * sum(c_map.values()) / 400, 2)
        t_pct = round(100 * sum(t_map.values()) / 400, 2)
        j_pct = round(100 * sum(c_map[c] and t_map[c] for c in c_map) / 400, 2)
        assert (c_pct, t_pct, j_pct) == (exp_c, exp_t, exp_j), f"Table 7 mismatch ({lang}): {(c_pct, t_pct, j_pct)}"

    lat = json.loads(gzip.decompress((results_dir / "ablations/voice-text-latency-1119.json.gz").read_bytes()))
    rows = lat["rows"]
    assert len(rows) == 1119
    lat_csv = {r["model"]: r for r in csv.DictReader((results_dir / "ablations/voice-text-latency.csv").open(encoding="utf-8"))}
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["model"]].append(r)
    assert set(by_m) == set(lat_csv) and len(lat_csv) == 6
    for m, m_rows in by_m.items():
        b = sum(bool(r["text_eligible_facts"]) and bool(r["audio_eligible_facts"]) for r in m_rows)
        t = sum(bool(r["text_eligible_facts"]) and not bool(r["audio_eligible_facts"]) for r in m_rows)
        a = sum(not bool(r["text_eligible_facts"]) and bool(r["audio_eligible_facts"]) for r in m_rows)
        n = sum(not bool(r["text_eligible_facts"]) and not bool(r["audio_eligible_facts"]) for r in m_rows)
        cr = lat_csv[m]
        assert (len(m_rows), b, t, a, n) == (int(cr["replies"]), int(cr["both"]), int(cr["txt_only"]), int(cr["aud_only"]), int(cr["neither"])), (
            f"Table 8 per-model mismatch ({m})"
        )
    both = sum(bool(r["text_eligible_facts"]) and bool(r["audio_eligible_facts"]) for r in rows)
    txt_only = sum(bool(r["text_eligible_facts"]) and not bool(r["audio_eligible_facts"]) for r in rows)
    aud_only = sum(not bool(r["text_eligible_facts"]) and bool(r["audio_eligible_facts"]) for r in rows)
    neither = sum(not bool(r["text_eligible_facts"]) and not bool(r["audio_eligible_facts"]) for r in rows)
    assert (both, txt_only, aud_only, neither) == (477, 28, 17, 597), f"Table 8 total mismatch: {(both, txt_only, aud_only, neither)}"


def verify_table9_voice_sweep(results_dir: Path):
    csv_by_key = {}
    name_to_slug = {
        "SeedRealtime": "seed-realtime",
        "Gemini 3.8 Live": "gemini-3.8-live",
        "Qwen3.8 Flash Realtime": "qwen3.8-omni-flash-realtime",
        "MiniCPM-o 4.5": "minicpm-o-4.5-local",
        "Venus-Omni": "realtime-venus-omni",
    }
    for row in csv.DictReader((results_dir / "voice-reminder-sweep.csv").open(encoding="utf-8")):
        slug = name_to_slug.get(row["model"], row["model"])
        csv_by_key[(slug, row["arm"], row["group"])] = round(float(row["full_correct_pct"]), 2)

    total_sessions = 0
    for m_slug in ("seed-realtime", "gemini-3.8-live", "qwen3.8-omni-flash-realtime", "minicpm-o-4.5-local", "realtime-venus-omni"):
        recs = load_jsonl_gz(results_dir / "voice-reminder-sweep" / f"{m_slug}.jsonl.gz")
        assert len(recs) == 2800, f"{m_slug}: expected 2800, got {len(recs)}"
        total_sessions += len(recs)
        for arm in ("B0", "Q-structured", "R5", "R3", "R2", "R1", "R0.5"):
            sub = [r for r in recs if r["arm"] == arm]
            int_r = [r for r in sub if r["group"] == "intervention"]
            sil_r = [r for r in sub if r["group"] == "silence"]
            assert len(int_r) == 297 and len(sil_r) == 103
            got = (
                round(100 * sum(1 for r in int_r if r["full_correct"]) / 297, 2),
                round(100 * sum(1 for r in sil_r if r["full_correct"]) / 103, 2),
            )
            exp = EXPECTED_TABLE9[(m_slug, arm)]
            assert got == exp, f"Table 9 mismatch ({m_slug}, {arm}): {got} != {exp}"
            if (m_slug, arm, "intervention") in csv_by_key:
                assert (csv_by_key[(m_slug, arm, "intervention")], csv_by_key[(m_slug, arm, "silence")]) == exp, (
                    f"voice-reminder-sweep.csv mismatch ({m_slug}, {arm})"
                )
    assert total_sessions == 14000


def verify_judge_sensitivity(results_dir: Path):
    fm = json.loads((results_dir / "judge-sensitivity/full-model-summary.json").read_text(encoding="utf-8"))
    assert fm["score_slots"] == 6400 and fm["model_scene_rows"] == 1600
    s = json.loads((results_dir / "judge-sensitivity/summary.json").read_text(encoding="utf-8"))
    assert s["current_comparable_subset"]["main"]["pairwise_agreement"]["deepseek-v4-flash/kimi-k3"]["agree"] == 272


def verify_table4_and_appendix_b(results_dir: Path):
    src = {}
    for p in sorted((results_dir / "qa").glob("*.jsonl.gz")):
        for r in load_jsonl_gz(p):
            m = re.match(r"qa_[ct]_(real|syn\w*?)_(.+)$", r["qa_id"])
            if m:
                src[r["case_id"]] = "real" if m.group(1) == "real" else "syn"
    assert sum(v == "syn" for v in src.values()) == 277 and sum(v == "real" for v in src.values()) == 123

    expected_t4 = {
        "gander": (1, 160, 0, 62, 0, 32, 9, 1, 88, 14),
        "moss-vl-realtime": (12, 119, 0, 5, 3, 17, 22, 7, 69, 13),
        "minicpm-o-4.5-local": (9, 216, 0, 75, 0, 32, 6, 3, 88, 11),
        "realtime-venus-omni": (9, 220, 1, 74, 1, 25, 8, 3, 79, 12),
        "sage-interaction": (32, 206, 18, 66, 3, 2, 33, 9, 26, 3),
        "aura": (0, 238, 0, 43, 0, 8, 0, 0, 20, 1),
        "duplexomni-s1": (1, 61, 0, 3, 0, 0, 5, 0, 0, 0),
        "joyai-vl-interaction": (0, 249, 0, 50, 0, 0, 0, 0, 0, 0),
        "seed-realtime": (63, 218, 11, 53, 9, 10, 62, 16, 71, 13),
        "gemini-3.8-live": (15, 250, 6, 107, 0, 33, 14, 1, 87, 13),
        "qwen3.8-omni-flash-realtime": (14, 265, 11, 146, 0, 32, 14, 0, 83, 9),
    }

    seed_map = {r["case_id"]: r for r in load_jsonl_gz(results_dir / "streaming/seed-realtime.jsonl.gz")}
    pairs = {}
    for cid, r in seed_map.items():
        m = re.match(r"(.+)_(pos|neg)$", cid)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = r["group"]
    contr = [k for k, v in sorted(pairs.items()) if v == {"pos": "intervention", "neg": "silence"}]
    assert len(contr) == 33, f"Expected 33 contrastive pairs, got {len(contr)}"

    # Derive Appendix B primary action & required-event horizon directly from evidence/node-status.csv
    by_case = defaultdict(list)
    with (results_dir / "evidence/node-status.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] == "seed-realtime":
                by_case[row["case_id"]].append(row)
    assert len(by_case) == 297 and sum(len(v) for v in by_case.values()) == 500

    action_of, horizon_of = {}, {}
    for cid, nodes in by_case.items():
        if any(n["node_kind"] == "terminal" for n in nodes):
            action_of[cid] = "count"
            horizon_of[cid] = "count"
        else:
            n_ev = len(nodes)
            horizon_of[cid] = "1_ev" if n_ev == 1 else ("2_ev" if n_ev == 2 else "3+_ev")
            cnt = Counter(n["behavior"] for n in nodes)
            best_c = max(cnt.values())
            for n in nodes:
                if cnt[n["behavior"]] == best_c:
                    action_of[cid] = n["behavior"]
                    break
    assert Counter(action_of.values()) == {"inform": 146, "warn": 91, "feedback": 23, "answer": 23, "count": 13, "summarize": 1}
    assert Counter(horizon_of.values()) == {"1_ev": 213, "2_ev": 33, "3+_ev": 38, "count": 13}

    for model, exp in expected_t4.items():
        S = {r["case_id"]: r for r in load_jsonl_gz(results_dir / "streaming" / f"{model}.jsonl.gz")}
        qc, qt = {}, {}
        for r in load_jsonl_gz(results_dir / "qa" / f"{model}.jsonl.gz"):
            if r["lang"] == "zh":
                if r["track"] == "content":
                    qc[r["case_id"]] = (str(r["correct"]) == "True")
                elif r["track"] == "timing":
                    qt[r["case_id"]] = (str(r["correct"]) == "True")
        iv = [c for c, r in S.items() if r["group"] == "intervention"]
        si = [c for c, r in S.items() if r["group"] == "silence"]
        qac = [c for c in iv if qc.get(c)]
        qaj = [c for c in iv if qc.get(c) and qt.get(c)]
        got = (
            sum(bool(S[c]["full_correct"]) for c in qac),
            len(qac),
            sum(bool(S[c]["full_correct"]) for c in qaj),
            len(qaj),
            sum(bool(S[f"{k}_pos"]["full_correct"]) and bool(S[f"{k}_neg"]["full_correct"]) for k in contr),
            sum((not S[f"{k}_pos"]["full_correct"]) and bool(S[f"{k}_neg"]["full_correct"]) for k in contr),
            sum(bool(S[c]["full_correct"]) for c in iv if src[c] == "syn"),
            sum(bool(S[c]["full_correct"]) for c in iv if src[c] == "real"),
            sum(bool(S[c]["full_correct"]) for c in si if src[c] == "syn"),
            sum(bool(S[c]["full_correct"]) for c in si if src[c] == "real"),
        )
        assert got == exp, f"Table 4/13 diagnostic mismatch for {model}: got {got} != {exp}"

        a = Counter(action_of[c] for c in by_case if S[c]["full_correct"])
        h = Counter(horizon_of[c] for c in by_case if S[c]["full_correct"])
        exp_act, exp_hor = EXPECTED_APPENDIX_B[model]
        assert (a["inform"], a["warn"], a["feedback"], a["answer"], a["count"], a["summarize"]) == exp_act, f"Appendix B Table 12 mismatch ({model})"
        assert (h["1_ev"], h["2_ev"], h["3+_ev"], h["count"]) == exp_hor, f"Appendix B Table 13 mismatch ({model})"


def verify_table6_exclusive_wins(results_dir: Path):
    solved_by = {}
    inter_ids = set()
    for model in EXPECTED_TABLE3:
        for r in load_jsonl_gz(results_dir / "streaming" / f"{model}.jsonl.gz"):
            if r["group"] == "intervention":
                inter_ids.add(r["case_id"])
                if r["full_correct"]:
                    solved_by.setdefault(r["case_id"], []).append(model)
    unsolved = len(inter_ids) - len(solved_by)
    assert len(inter_ids) == 297 and unsolved == 181, f"Expected 181/297 unsolved, got {unsolved}/{len(inter_ids)}"
    excl = Counter(ms[0] for ms in solved_by.values() if len(ms) == 1)
    assert dict(excl) == EXPECTED_EXCLUSIVE_WINS, f"Exclusive win mismatch: {dict(excl)}"


def verify_table10_voice_tolerance(results_dir: Path):
    vt_rows = list(csv.DictReader((results_dir / "ablations/voice-tolerance-6model.csv").open(encoding="utf-8")))
    assert len(vt_rows) == 6
    slug_map = {
        "seed-realtime": "seed-realtime.jsonl.gz",
        "sage": "sage-interaction.jsonl.gz",
        "moss-vl-realtime": "moss-vl-realtime.jsonl.gz",
        "qwen3.8-omni-flash-realtime": "qwen3.8-omni-flash-realtime.jsonl.gz",
        "venus-omni": "realtime-venus-omni.jsonl.gz",
        "minicpm": "minicpm-o-4.5-local.jsonl.gz",
    }
    for row in vt_rows:
        hits = [int(row[f"hit_{d}s"]) for d in (0, 1, 2, 5, 10)]
        assert hits == sorted(hits) and int(row["events_total"]) == 487
        recs = load_jsonl_gz(results_dir / "streaming" / slug_map[row["model"]])
        iv = Counter(r["outcome_code"] for r in recs if r["group"] == "intervention")
        si_pass = sum(1 for r in recs if r["group"] == "silence" and r["full_correct"])
        assert int(row["scene_pass"]) == iv["pass"]
        assert int(row["scene_no_timely_speech"]) == iv["no_timely_speech"]
        assert int(row["scene_content_incorrect"]) == iv["content_incorrect"]
        assert int(row["scene_outside_or_extra"]) == iv["outside_allowed_windows"] + iv["extra_replies"]
        assert int(row["scene_scored_incorrect"]) == iv["scored_incorrect"]
        assert int(row["silence_pass"]) == si_pass


def verify_table11_speak_gate(results_dir: Path):
    abl = results_dir / "ablations"
    seed_sil = {
        r["case_id"]
        for r in load_jsonl_gz(results_dir / "streaming/seed-realtime.jsonl.gz")
        if r["group"] == "silence"
    }
    for slug, exp_sil_t1 in (("speak-gate-minicpm-o-4.5.jsonl.gz", 0), ("speak-gate-sage-interaction.jsonl.gz", 59)):
        recs = load_jsonl_gz(abl / slug)
        assert len(recs) == 400 and len({r["case_id"] for r in recs}) == 400, f"{slug}: expected 400 unique cases"
        got_t1 = sum(
            1 for r in recs
            if r["case_id"] in seed_sil
            and r["chunks"][0]["p_speak"] is not None
            and r["chunks"][0]["p_speak"] >= 0.5
        )
        assert got_t1 == exp_sil_t1, f"{slug}: expected {exp_sil_t1} t=1s silence triggers, got {got_t1}"

    rows = list(csv.DictReader((abl / "speak-gate-probe-summary.csv").open(encoding="utf-8")))
    assert len(rows) == 4
    by_key = {(r["model"], r["scope"]): r for r in rows}
    m_all = by_key[("MiniCPM-o 4.5", "all chunks")]
    assert (float(m_all["vid_auroc_user_asked"]), float(m_all["chunk_auroc_user_asked"]), float(m_all["chunk_auroc_single_proactive"]), float(m_all["pair_auroc_contrastive_33"])) == (0.939, 0.932, 0.495, 0.483)
    assert (float(m_all["tau80_sil_pct"]), float(m_all["tau80_user_asked_ft_pct"]), float(m_all["tau80_single_proact_ft_pct"]), int(m_all["tau80_contr_33"])) == (83.5, 83.87, 19.23, 5)
    s_all = by_key[("Sage-Interaction", "all chunks")]
    assert (float(s_all["t1_reflex_proact_sil_pct"]), float(s_all["t1_reflex_req_sil_pct"]), float(s_all["vid_auroc_user_asked"]), float(s_all["chunk_auroc_single_proactive"])) == (65.56, 0.0, 0.592, 0.450)
    s_post = by_key[("Sage-Interaction", "post t>1s")]
    assert (float(s_post["vid_auroc_user_asked"]), float(s_post["chunk_auroc_single_proactive"]), float(s_post["pair_auroc_contrastive_33"]), float(s_post["tau80_user_asked_ft_pct"]), float(s_post["tau80_single_proact_ft_pct"])) == (0.940, 0.452, 0.522, 80.65, 14.84)

    online_cases = load_jsonl_gz(abl / "speak-gate-online-tau0126-cases.jsonl.gz")
    assert len(online_cases) == 97
    ua_online = [r for r in online_cases if r["split"] == "user_asked_31"]
    co_online = {r["case_id"]: r for r in online_cases if r["split"] == "contrastive_66"}
    assert len(ua_online) == 31 and len(co_online) == 66
    bases = sorted(set(c[:-4] for c in co_online))
    assert len(bases) == 33
    assert sum(r["clean_in_window"] for r in ua_online) == 25
    assert sum(r["full_correct"] for r in ua_online) == 7
    assert sum(co_online[b + "_neg"]["clean_in_window"] for b in bases) == 22
    assert sum(co_online[b + "_pos"]["clean_in_window"] and co_online[b + "_neg"]["clean_in_window"] for b in bases) == 4
    assert sum(co_online[b + "_pos"]["full_correct"] and co_online[b + "_neg"]["full_correct"] for b in bases) == 3
    online_sum = {r["split"]: r for r in csv.DictReader((abl / "speak-gate-online-tau0126-summary.csv").open(encoding="utf-8"))}
    assert int(online_sum["user_asked_31"]["clean_timing_hits"]) == 25 and int(online_sum["user_asked_31"]["full_correct_hits"]) == 7
    assert int(online_sum["contrastive_33_pairs"]["pair_both_timing_clean"]) == 4 and int(online_sum["contrastive_33_pairs"]["pair_both_full_correct"]) == 3


def verify_evidence(results_dir: Path) -> int:
    ev = results_dir / "evidence"
    models = list(EXPECTED_TABLE3.keys())
    traces = {}
    for m in models:
        main = {r["case_id"]: r for r in load_jsonl_gz(results_dir / "streaming" / f"{m}.jsonl.gz")}
        tr = {r["case_id"]: r for r in load_jsonl_gz(ev / "reply-trace" / f"{m}.jsonl.gz")}
        assert set(tr) == set(main) and len(tr) == 400, f"trace scenes differ for {m}"
        for c, r in tr.items():
            assert r["full_correct"] == main[c]["full_correct"] and r["outcome_code"] == main[c]["outcome_code"], f"trace/result mismatch {m}/{c}"
        traces[m] = tr
    seed_main = {r["case_id"]: r for r in load_jsonl_gz(results_dir / "streaming/seed-realtime.jsonl.gz")}
    for c, r in traces["seed-realtime"].items():
        pub = [round(x[0], 4) for x in json.loads(seed_main[c]["audio_onset_asr_native_text"] or "[]")]
        assert pub == [x["onset_s"] for x in r["replies"]], f"seed onset mismatch {c}"
    expect = {"seed-realtime": 90, "sage-interaction": 92, "minicpm-o-4.5-local": 16, "qwen3.8-omni-flash-realtime": 89,
              "moss-vl-realtime": 32, "realtime-venus-omni": 37, "gander": 34, "sage-interaction-text-variant": 88}
    for m, n in expect.items():
        rows = load_jsonl_gz(ev / "judge-receipts" / f"{m}.jsonl.gz")
        assert len(rows) == n, f"judge receipts {m}: {len(rows)} != {n}"
        for r in rows:
            q = r["request"]
            assert q["model"] == "deepseek-v4-flash" and q["max_tokens"] == 850 and q["temperature"] == 0, f"judge config {m}"
    assert sum(expect[m] for m in expect if m not in ("gander", "sage-interaction-text-variant")) == 356
    wins = [(r["case_id"], float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader((ev / "event-windows.csv").open(encoding="utf-8"))]
    assert len(wins) == 487
    rows = {r["model"]: r for r in csv.DictReader((ev / "table10-window-hits-from-trace.csv").open(encoding="utf-8"))}
    tab = {r["display_name"]: r for r in csv.DictReader((results_dir / "ablations/voice-tolerance-6model.csv").open(encoding="utf-8"))}
    names = {"seed-realtime": "SeedRealtime", "sage-interaction": "Sage-Interaction", "moss-vl-realtime": "MOSS-VL + TTS",
             "qwen3.8-omni-flash-realtime": "Qwen3.8 Flash", "realtime-venus-omni": "Venus-Omni", "minicpm-o-4.5-local": "MiniCPM-o 4.5"}
    for m, name in names.items():
        for d in (0, 1, 2, 5, 10):
            got = sum(any(s0 <= x["onset_s"] < e0 + d for x in traces[m][c]["replies"] if x["onset_s"] is not None) for c, s0, e0 in wins)
            assert got == int(rows[m][f"hit_{d}s"]) == int(tab[name][f"hit_{d}s"]), f"Table 10 mismatch {m} {d}s: {got}"
    g_hist = load_jsonl_gz(ev / "gemini/historical-raw-replies.jsonl.gz")
    g_sup = load_jsonl_gz(ev / "gemini/manual-eof-supplement.jsonl.gz")
    assert len(g_hist) == 400 and len(g_sup) == 122, "gemini evidence counts"
    cov = list(csv.DictReader((ev / "coverage.csv").open(encoding="utf-8")))
    assert len(cov) == 11 and all(int(r["scenes"]) == 400 for r in cov)
    return sum(len(t) for t in traces.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    parser.add_argument("--check", action="store_true", help="Run all integrity, reproduction, and hygiene checks.")
    args = parser.parse_args()

    n_manifest = verify_manifest(args.results_dir)
    n_clean = verify_hygiene(args.results_dir)
    verify_table3_and_table5(args.results_dir)
    verify_table4_and_appendix_b(args.results_dir)
    verify_table7_and_table8(args.results_dir)
    verify_table9_voice_sweep(args.results_dir)
    verify_judge_sensitivity(args.results_dir)
    verify_table6_exclusive_wins(args.results_dir)
    verify_table10_voice_tolerance(args.results_dir)
    verify_table11_speak_gate(args.results_dir)
    n_trace = verify_evidence(args.results_dir)

    print(f"PASS: manifest verified ({n_manifest} files, strict 1-to-1 coverage)")
    print(f"PASS: privacy & hygiene gate ({n_clean} files scanned, 0 leaks, 0 internal notes, 0 human records)")
    print("PASS: Table 3, Table 4, Table 5, & Table 6 (11 models x 400 streaming + 17,600 QA + CSVs + exclusive wins) reproduced")
    print("PASS: Table 7 (1,600 Blind QA) & Table 8 (1,119 latency replies across 6 models) reproduced")
    print("PASS: Table 9 (14,000 voice-reminder sweep sessions), Table 10 (6-model voice tolerance), & Table 11 (400-video speak-gate + online tau=0.126) reproduced")
    print("PASS: Appendix A.4 (6,400 multi-judge slots) & Appendix B Tables 12-13 (11 models x action/horizon breakdown) reproduced")
    print(f"PASS: evidence archive ({n_trace} scene traces match streaming results, 356 main judge receipts use deepseek-v4-flash/850 tokens, Table 10 hits match reply traces)")


if __name__ == "__main__":
    main()
