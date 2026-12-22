# Development-Konventionen

## Branch-Namen
Einzige erlaubte Präfixe: `feature/` oder `refactor/`, gefolgt von einer kurzen Beschreibung mit Bindestrichen, z. B. `feature/add-limit-cycle` oder `refactor/get-isochrones`.

## Commit-Messages
Präfix abhängig vom Branch: `feature:` oder `refactor:`. Betreffzeile im Imperativ, maximal 50 Zeichen, z. B. `feature: Add limit cycle support`.

## Sprache
Durchgehend Englisch für Code, Kommentare, Commits und Dokumentation. Mathematische Eigennamen und Fachtermini bleiben erhalten (z. B. `eigenvalue`, `isochrone`).

## PR-Descriptions
Verweis auf ein Issue nicht verpflichtend. Feste Struktur:

1. **Why** – Satzform, maximal 3 Sätze.
2. **What** – stichpunktartig.
3. **Breaking changes** – stichpunktartig.

Kein Verweis auf Checks in der Beschreibung.

## Verifikationen
Alle Verifikationen, die auch in der CI laufen, sollen vor dem Commit lokal durchgeführt werden.

## Tests
Keine Pflicht, aber starker Anreiz. Neue Features sollen mit Tests kommen. Bei Refactors prüfen, ob bestehende Tests das Risiko auffangen; falls nicht, neue Tests für mögliche Seiteneffekte schreiben. Nicht auf Krampf neue Tests hinzufügen, wenn es zu Duplikaten bestehender Testfälle käme.

## Typisierung
`mypy` gilt strikt für neuen Code. Type-Hints sind auch bei privaten Methoden erwünscht.

## Abhängigkeiten
Neue Python-Pakete nur nach Rücksprache hinzufügen. Die `uv.lock` zu erneuern ist ein separater Task.
