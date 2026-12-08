"""Recherche lexicale sur les documents du portfolio, en Python standard."""
import argparse
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STOP = set("a au aux avec ce ces cet cette chez comment dans de des du elle en est et il ils je la le les leur leurs l m ma me mes mon n ne on ou par pas pour pourquoi qu que quel quelle quelles quels qui quoi s sa se ses son sur t ta te ton tu un une y d c font sont vaut".split())


def tokens(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return [w for w in re.findall(r"[a-z0-9]+", plain) if w not in STOP and len(w) > 1]


@dataclass(frozen=True)
class Passage:
    project: str
    text: str
    source: str


def load_passages(root: Path) -> list[Passage]:
    passages = []
    for path in sorted(root.glob("[0-9][0-9]-*/README.md")):
        if path.parent.resolve() == Path(__file__).resolve().parent:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        section = ""
        for number, line in enumerate(lines[1:], 2):
            if line.startswith("## "):
                section = line[3:]
            elif section and section != "Exécution" and line.strip() and not line.startswith(("!", "[", "```")):
                source = f"{path.relative_to(root).as_posix()}#L{number}"
                passages.append(Passage(path.parent.name, line, source))
    return passages


class Assistant:
    def __init__(self, passages: list[Passage]):
        if not passages:
            raise ValueError("Aucun passage trouvé dans les README des projets.")
        self.passages = passages
        self.counts = [Counter(tokens(p.text)) for p in passages]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / len(passages)
        frequencies = Counter(term for count in self.counts for term in count)
        self.idf = {term: math.log1p((len(passages)-n+.5)/(n+.5))
                    for term, n in frequencies.items()}

    def answer(self, question: str, project: str | None = None) -> Passage | None:
        query = set(tokens(question))
        if not query:
            return None
        candidates = []
        for p, count, size in zip(self.passages, self.counts, self.lengths):
            if project and p.project != project:
                continue
            matches = query.intersection(count)
            if len(matches) < min(2, len(query)) or len(matches) / len(query) < .34:
                continue
            norm = 1.2 * (.25 + .75 * size / self.average)
            score = sum(self.idf[w] * count[w] * 2.2 / (count[w]+norm) for w in sorted(matches))
            candidates.append((score, p))
        if not candidates:
            return None
        score, passage = max(candidates, key=lambda item: item[0])
        return passage if score >= 1.8 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--dossier", type=Path, default=ROOT)
    args = parser.parse_args()
    assistant = Assistant(load_passages(args.dossier))
    projects = sorted({p.project for p in assistant.passages})
    selected = None
    if args.question is None:
        print("Pose une question. /projets affiche les dossiers, /fin termine la session.")
    while True:
        try:
            question = args.question if args.question is not None else input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == "/fin":
            break
        if question == "/projets":
            print(" · ".join(projects))
            print("Pour limiter la recherche : /projet NOM. Pour tout chercher : /tout.")
        elif question.startswith("/projet "):
            name = question[8:].strip()
            if name in projects:
                selected = name
                print("Dossier sélectionné :", name)
            else:
                print("Dossier inconnu. Utilise /projets.")
        elif question == "/tout":
            selected = None
            print("Recherche dans tous les projets.")
        else:
            passage = assistant.answer(question, selected)
            if passage:
                print(passage.text, "\nSource :", passage.source)
            else:
                print("Les documents ne me permettent pas de répondre. Précise le projet ou les termes recherchés.")
        if args.question is not None:
            break


if __name__ == "__main__":
    main()
