import csv
from pathlib import Path
from rag import HERE, Index, read_passages


def main() -> None:
    engine = Index(read_passages(HERE.parent, False))
    top1 = top4 = expected_answers = abstained = outside = 0
    with Path(__file__).with_name("evaluation.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter=";"):
            predicted = [p.source for p in engine.search(row["question"])]
            target = row["source"]
            if target:
                expected_answers += 1
                top1 += predicted[:1] == [target]
                top4 += target in predicted
            else:
                outside += 1
                abstained += not predicted
            print(row["question"], "→", ", ".join(predicted) or "abstention")
    print(f"Premier passage : {top1}/{expected_answers}. Parmi les quatre : {top4}/{expected_answers}.")
    print(f"Abstentions hors sujet : {abstained}/{outside}.")


if __name__ == "__main__":
    main()
