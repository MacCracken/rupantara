#!/usr/bin/env bash
# golden-diff.sh — classify a change to a golden dump (tests/golden/<target>.txt) for the
# reproducibility policy (docs/adr/0009-reproducibility-promise.md).
#
#   scripts/golden-diff.sh OLD NEW
#
# Compares two dumps case by case ("@label" lines; '#' comment lines are skipped) and
# reports, per case:
#   moved     values at the same index whose 64-bit pattern changed — a numerical change
#   appended  values past the old case's end, or a whole new case — additive
#   removed   values or cases the new dump lacks — a numerical change
# Exit 0 when the change is append-only (a patch release may carry it), 1 when any value
# moved or was removed (a minor release, named in the CHANGELOG under "Numerical
# changes"), 2 on a usage error. `make golden-diff` runs it on both targets against the
# committed (HEAD) dumps.
set -euo pipefail

if [ "$#" -ne 2 ] || [ ! -f "$1" ] || [ ! -f "$2" ]; then
    echo "usage: $0 OLD NEW  (two golden dump files)" >&2
    exit 2
fi

awk '
    FNR == 1 { f++; c = "" }
    /^#/ { next }
    /^@/ {
        c = $0; k = 0
        if (f == 1) { if (!(c in ocount)) { oorder[++no] = c }; ocount[c] = 0 }
        else        { if (!(c in ncount)) { norder[++nn] = c }; ncount[c] = 0 }
        next
    }
    NF == 0 { next }
    {
        if (f == 1) { ov[c, k] = $0; ocount[c] = k + 1 }
        else        { nv[c, k] = $0; ncount[c] = k + 1 }
        k++
    }
    END {
        moved_total = 0; removed_total = 0; appended_total = 0
        for (i = 1; i <= no; i++) {
            c = oorder[i]
            if (!(c in ncount)) {
                printf "  removed   %s (%d values)\n", c, ocount[c]
                removed_total += ocount[c]
                continue
            }
            m = ocount[c] < ncount[c] ? ocount[c] : ncount[c]
            moved = 0; first = -1
            for (j = 0; j < m; j++) {
                if (ov[c, j] != nv[c, j]) { moved++; if (first < 0) { first = j } }
            }
            if (moved > 0) {
                printf "  moved     %s: %d of %d values, first at #%d (%s -> %s)\n", c, moved, m, first, ov[c, first], nv[c, first]
                moved_total += moved
            }
            if (ncount[c] > ocount[c]) {
                printf "  appended  %s: %d values past its old end\n", c, ncount[c] - ocount[c]
                appended_total += ncount[c] - ocount[c]
            }
            if (ncount[c] < ocount[c]) {
                printf "  removed   %s: its last %d values\n", c, ocount[c] - ncount[c]
                removed_total += ocount[c] - ncount[c]
            }
        }
        for (i = 1; i <= nn; i++) {
            c = norder[i]
            if (!(c in ocount)) {
                printf "  appended  %s (new case, %d values)\n", c, ncount[c]
                appended_total += ncount[c]
            }
        }
        if (moved_total + removed_total == 0) {
            printf "append-only: %d values appended, none moved\n", appended_total
            exit 0
        }
        printf "NUMERICAL CHANGE: %d values moved, %d removed, %d appended\n", moved_total, removed_total, appended_total
        exit 1
    }
' "$1" "$2"
