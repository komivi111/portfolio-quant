import csv
from pathlib import Path
from assistant import Assistant, ROOT, load_passages


def main():
    engine = Assistant(load_passages(ROOT))
    with Path(__file__).with_name("evaluation.csv").open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file, delimiter=";"))
    correct = 0
    for case in cases:
        result = engine.answer(case["question"])
        predicted = result.source if result else ""
        match = predicted == case["source_attendue"]
        correct += match
        print("OK" if match else "ÉCART", case["question"], "→", predicted or "abstention")
    print(f"{correct}/{len(cases)} réponses conformes à l’annotation.")


if __name__ == "__main__":
    main()
