#!/usr/bin/env bash
# Installs the external test tooling into tools/ (ignored by git):
#   - fastchess (match runner with SPRT), built from a pinned release
#   - the opening book used for engine-vs-engine testing
set -euo pipefail

FASTCHESS_VERSION="v1.8.3-alpha"
BOOKS_COMMIT="37751b08db745aa02babfa74056dd1168b9da803"
BOOK="8moves_v3.pgn"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="$ROOT/tools"
mkdir -p "$TOOLS/bin" "$TOOLS/books"

if [[ ! -x "$TOOLS/bin/fastchess" ]]; then
    src="$TOOLS/fastchess-src"
    rm -rf "$src"
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$FASTCHESS_VERSION" \
        https://github.com/Disservin/fastchess.git "$src"
    make -C "$src" -j"$(getconf _NPROCESSORS_ONLN)" >/dev/null
    cp "$src/fastchess" "$TOOLS/bin/fastchess"
    rm -rf "$src"
fi
echo "fastchess: $("$TOOLS/bin/fastchess" --version 2>&1 | head -n1)"

if [[ ! -f "$TOOLS/books/$BOOK" ]]; then
    curl -fsSL -o "$TOOLS/books/$BOOK.zip" \
        "https://github.com/official-stockfish/books/raw/$BOOKS_COMMIT/$BOOK.zip"
    unzip -q -o "$TOOLS/books/$BOOK.zip" -d "$TOOLS/books"
    rm "$TOOLS/books/$BOOK.zip"
fi
echo "book:      $TOOLS/books/$BOOK"
