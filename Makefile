.PHONY: check

# Every tool's self-test, then every results/*/rows*.jsonl against the row schema.
check:
	python3 tools/check_rows.py --self-test
	python3 bench/std-bench.py --self-test
	python3 bench/promotion-gate.py --self-test
	python3 bench/quality-gsm8k50.py --self-test
	python3 tools/check_rows.py --all
