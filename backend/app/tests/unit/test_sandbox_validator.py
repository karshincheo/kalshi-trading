"""Unit tests for the static check on generated strategy code.

The check is a blocklist, not a sandbox. These tests pin what it rejects,
what it must keep allowing, and one route it is known to miss.
"""

import pytest

from app.autoresearch.sandbox import execute_strategy, validate_strategy_source

PREDICT = "\ndef predict(row):\n    return {'action': 'PASS', 'fair_value': 0.5}\n"

VALID_STRATEGY = """
import math

def predict(row):
    return min(1.0, max(0.0, 0.5 + math.tanh(row.get("forecast_vs_strike", 0)) / 4))
"""


def check(body: str) -> list[str]:
    """Validate `body` plus a valid predict(), so only `body` can cause errors."""
    return validate_strategy_source(body + PREDICT)


class TestValidStrategies:
    def test_clean_strategy_passes(self):
        assert validate_strategy_source(VALID_STRATEGY) == []

    def test_syntax_error_is_reported_with_line(self):
        errors = validate_strategy_source("def broken(:\n    pass")
        assert errors and "SyntaxError" in errors[0]

    def test_missing_predict_is_reported(self):
        assert validate_strategy_source("x = 1\n") == ["Missing required function: predict(row)"]

    @pytest.mark.parametrize("body", [
        "import pandas as pd\nframe = pd.DataFrame([{'a': 1}])\nd = frame.to_dict()\n",
        "import pandas as pd\nt = pd.to_datetime('2026-03-01')\nn = pd.to_numeric(['1'])\n",
        "import numpy as np\na = np.array([1.0, 2.0]).mean()\n",
        "import re\npattern = re.compile(r'KX(\\w+)')\n",
        "import json\nd = json.loads('{}')\ns = json.dumps(d)\n",
        "import scipy.signal\nf = scipy.signal.savgol_filter\n",
        "from scipy.stats import norm\np = norm.cdf(0.0)\n",
        "from sklearn.linear_model import LogisticRegression\nm = LogisticRegression()\n",
        "seen = set()\nseen.add('A')\n",
    ])
    def test_ordinary_modelling_code_is_allowed(self, body):
        assert check(body) == []


class TestBlockedImportsAndBuiltins:
    @pytest.mark.parametrize("body", [
        "import os\n",
        "from subprocess import run\n",
        "import requests\n",
        "import pathlib\n",
        "import torch\n",  # not blocked by name, but not on the allow list
        "from . import helpers\n",
    ])
    def test_import_rejected(self, body):
        errors = check(body)
        assert len(errors) == 1 and "import" in errors[0]

    @pytest.mark.parametrize("name", ["eval", "exec", "open", "compile", "__import__", "getattr", "globals", "vars"])
    def test_builtin_call_rejected(self, name):
        assert check(f"x = {name}('1')\n") == [f"Blocked call: {name}() (line 1)"]

    def test_builtin_is_rejected_even_when_it_is_only_referenced(self):
        # Aliasing the builtin would otherwise hide the call.
        assert check("g = getattr\n") == ["Blocked name: getattr (line 1)"]
        assert check("o = open\n") == ["Blocked name: open (line 1)"]


class TestFileAndNetworkIoThroughAllowedLibraries:
    """pandas and numpy are allowed imports, and both can read and write files."""

    @pytest.mark.parametrize("call", [
        "pd.read_csv('/etc/hostname')",
        "pd.read_parquet('data.parquet')",
        "pd.read_pickle('x.pkl')",
        "pd.read_json('https://example.com/x.json')",
        "pd.read_html('https://example.com')",
        "pd.read_sql('select 1', None)",
        "pd.io.parsers.read_csv('/etc/hostname')",
        "pd.io.common.get_handle('/etc/hostname', 'r')",
        "pd.ExcelFile('x.xlsx')",
        "pd.HDFStore('x.h5')",
    ])
    def test_pandas_readers_rejected(self, call):
        errors = check(f"import pandas as pd\nx = {call}\n")
        assert errors and all("Blocked attribute" in e for e in errors)

    @pytest.mark.parametrize("method", [
        "to_csv", "to_parquet", "to_pickle", "to_json", "to_excel", "to_hdf",
        "to_sql", "to_feather", "to_html", "to_clipboard", "to_string",
    ])
    def test_dataframe_writers_rejected(self, method):
        errors = check(f"import pandas as pd\npd.DataFrame([{{'a': 1}}]).{method}('/tmp/out')\n")
        assert errors == [f"Blocked attribute: .{method} (file or network I/O) (line 2)"]

    @pytest.mark.parametrize("name", [
        "load", "loadtxt", "genfromtxt", "fromfile", "memmap",
        "save", "savez", "savez_compressed", "savetxt", "DataSource",
    ])
    def test_numpy_file_functions_rejected(self, name):
        errors = check(f"import numpy as np\nx = np.{name}('/tmp/x')\n")
        assert errors == [f"Blocked attribute: .{name} (file or network I/O) (line 2)"]

    def test_ndarray_tofile_and_dump_rejected(self):
        assert check("import numpy as np\nnp.zeros(3).tofile('/tmp/x')\n")
        assert check("import numpy as np\nnp.zeros(3).dump('/tmp/x')\n")

    @pytest.mark.parametrize("body", [
        "from pandas import read_csv\n",
        "from numpy import load\n",
        "from numpy import *\n",
        "import scipy.io\n",
        "from scipy import io\n",
        "from scipy.io import loadmat\n",
        "from sklearn import datasets\n",
        "from sklearn.datasets import fetch_california_housing\n",
    ])
    def test_io_cannot_be_imported_by_name(self, body):
        errors = check(body)
        assert len(errors) == 1 and errors[0].startswith("Blocked import")

    def test_function_reference_without_a_call_is_rejected(self):
        assert check("import pandas as pd\nreader = pd.read_csv\n")

    def test_reading_the_labelled_dataset_is_rejected(self):
        """The cheat that matters: load the labels and predict the answer."""
        code = (
            "import pandas as pd\n"
            "\n"
            "ANSWERS = pd.read_parquet('data/autoresearch/sample/backtest_sample.parquet')\n"
            "\n"
            "def predict(row):\n"
            "    hit = ANSWERS[ANSWERS['market_ticker'] == row['market_ticker']]\n"
            "    return {'action': 'PASS', 'fair_value': float(hit['outcome'].iloc[0])}\n"
        )
        assert validate_strategy_source(code) == [
            "Blocked attribute: .read_parquet (file or network I/O) (line 3)"
        ]


class TestIndirectRoutes:
    def test_dunder_traversal_rejected(self):
        errors = check("x = ().__class__.__bases__[0].__subclasses__()\n")
        assert len(errors) == 3 and all("dunder" in e for e in errors)

    def test_dunder_names_rejected(self):
        assert check("b = __builtins__\n") == ["Blocked name: __builtins__ (line 1)"]

    @pytest.mark.parametrize("body", [
        "import dataclasses\nm = dataclasses.sys.modules\n",
        "import dataclasses\nlines = dataclasses.inspect.linecache.getlines('/etc/hostname')\n",
        "import collections\ns = collections._sys\n",
        "import statistics\ns = statistics.sys\n",
    ])
    def test_stdlib_reached_through_an_allowed_module_rejected(self, body):
        assert check(body)

    @pytest.mark.parametrize("body", [
        "import operator\nimport pandas as pd\nreader = operator.attrgetter('read_csv')(pd)\n",
        "from operator import methodcaller\n",
    ])
    def test_string_based_attribute_lookup_rejected(self, body):
        assert check(body)


class TestKnownLimits:
    """A blocklist cannot be complete. This route is known and left open on
    purpose, so that the limit is a tested fact and the docs stay honest:
    the static check plus a subprocess is not a sandbox."""

    BYPASS = (
        "from sklearn.feature_extraction.text import CountVectorizer\n"
        "\n"
        "def predict(row):\n"
        "    reader = CountVectorizer(input='filename')\n"
        "    reader.fit([row['path']])\n"
        "    return {'action': 'PASS', 'fair_value': 0.5, 'words': sorted(reader.vocabulary_)}\n"
    )

    def test_sklearn_vectorizer_file_read_passes_the_static_check(self):
        assert validate_strategy_source(self.BYPASS) == []

    def test_and_it_really_does_read_a_file_from_the_subprocess(self, tmp_path):
        secret = tmp_path / "outside_the_strategy_dir.txt"
        secret.write_text("labels would be here")
        predictions, error_log, _ = execute_strategy(
            self.BYPASS, [{"path": str(secret)}], timeout_seconds=60
        )
        assert error_log == ""
        assert predictions[0]["words"] == ["be", "here", "labels", "would"]


class TestSubprocessRunner:
    ECHO = (
        "def predict(row):\n"
        "    return {'action': 'PASS', 'fair_value': 0.5, 'saw': row.get('yes_mid')}\n"
    )

    def test_default_working_directory_is_fresh_and_removed(self, tmp_path, monkeypatch):
        created = []
        import tempfile

        real = tempfile.TemporaryDirectory

        def spy(*args, **kwargs):
            handle = real(*args, **kwargs)
            created.append(handle.name)
            return handle

        monkeypatch.setattr(tempfile, "TemporaryDirectory", spy)
        for _ in range(2):
            predictions, error_log, _ = execute_strategy(self.ECHO, [{"yes_mid": 0.4}])
            assert error_log == "" and predictions[0]["saw"] == 0.4

        assert len(set(created)) == 2  # one directory per call, never shared
        from pathlib import Path
        assert not any(Path(d).exists() for d in created)

    def test_missing_numbers_reach_the_strategy_as_none(self):
        predictions, error_log, _ = execute_strategy(
            self.ECHO, [{"yes_mid": float("nan")}, {"yes_mid": 0.25}]
        )
        assert error_log == ""
        assert [p["saw"] for p in predictions] == [None, 0.25]
