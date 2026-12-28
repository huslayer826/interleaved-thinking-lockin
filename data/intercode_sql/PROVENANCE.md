# InterCode-SQL (Spider 1.0 Dev) Data Provenance & Licenses

These files are unmodified verbatim copies from the official Princeton NLP **InterCode** benchmark repository:

- **Upstream Repository:** `https://github.com/princeton-nlp/intercode` (branch `master`)
- **Paper:** Yang et al., *InterCode: Standardizing and Benchmarking Interactive Coding with Execution Feedback*, NeurIPS 2023 Datasets & Benchmarks.
- **InterCode License:** MIT License (verbatim copy in [`INTERCODE_LICENSE.md`](./INTERCODE_LICENSE.md)).
- **Underlying Dataset:** Spider 1.0 Dev (`https://yale-lily.github.io/spider`, Yu et al., EMNLP 2018), licensed under **CC BY-SA 4.0**.

## Verbatim Files & SHA-256 Checksums

| File | Description | SHA-256 |
|---|---|---|
| `ic_spider_dev.json` | 1,034 real InterCode-SQL tasks across 20 Spider databases (`easy`/`medium`/`hard`/`extra`) | `68c9ecb0692c80770f46c724cc073ea76be4f301a294caa532c050546948128e` |
| `ic_spider_dbs.sql` | Unified SQL dump of all 20 Spider dev databases (402 KB) | `61f6e8000cb5bb696f123fa55e111acdcd8da7eca64f452a36fd1a6e5fb1781a` |
| `INTERCODE_LICENSE.md` | Verbatim MIT License from `princeton-nlp/intercode` | — |

## Deterministic SQLite Execution Notes

- `itlock/stage2/e5_intercode_sql.py` parses `ic_spider_dbs.sql` deterministically into in-memory Python `sqlite3` databases (stripping MySQL-specific `ENGINE=`/`CHARSET=`/`COLLATE=`/`LOCK TABLES`/`AUTO_INCREMENT`/`KEY` clauses and MySQL index prefix lengths inside `PRIMARY KEY`, and unescaping `\'` -> `''` in `INSERT` literals).
- All **20/20** databases load cleanly and **1,034/1,034 (100.0%)** gold SQL queries execute cleanly in Python `sqlite3` (verified by unit test `tests/test_stage2_e5.py`).
- Execution is strictly read-only (`sqlite3` authorizer blocks writes/DDL) and **never leaks `"match": true/false`** or any gold-answer feedback during interactive turns; execution accuracy is scored only after the agent submits (`submit_sql`) or exhausts `max_turns`.
