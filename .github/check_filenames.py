"""Fail if a tracked path can't be checked out on Windows (PLAN §2.1).

A name like `Paper: subtitle.pdf` is fine on Linux, but on a Windows checkout it shows as deleted,
and committing that would delete the file for everyone.
"""
import re
import subprocess
import sys
from collections import defaultdict

FORBIDDEN = re.compile(r'[<>:"|?*\\\x00-\x1f]')
RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)

paths = [p for p in subprocess.run(["git", "ls-files", "-z"], capture_output=True, text=True,
                                    check=True).stdout.split("\0") if p]
problems = []
for path in paths:
    for part in path.split("/"):
        if FORBIDDEN.search(part):
            problems.append(f"{path}: has a character Windows forbids (< > : \" | ? * \\)")
        elif part.endswith((".", " ")):
            problems.append(f"{path}: a name ends with a dot or a space")
        elif RESERVED.match(part):
            problems.append(f"{path}: {part!r} is a reserved name on Windows")
        else:
            continue
        break

by_lower = defaultdict(list)
for path in paths:
    by_lower[path.lower()].append(path)
problems += [f"{' and '.join(same)}: differ only in case" for same in by_lower.values() if len(same) > 1]

print("\n".join(problems) or f"{len(paths)} paths, all fine on Windows")
sys.exit(1 if problems else 0)
