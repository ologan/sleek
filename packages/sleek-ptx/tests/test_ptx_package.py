# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""sleek-ptx needs nothing outside the standard library."""

import subprocess
import sys


def test_import_loads_only_the_standard_library():
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import sleek_ptx\n"
        "import sleek_ptx.mcp_server\n"
        "added = {m.split('.')[0] for m in set(sys.modules) - before}\n"
        "extra = sorted(added - set(sys.stdlib_module_names) - {'sleek_ptx'})\n"
        "assert not extra, extra\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
