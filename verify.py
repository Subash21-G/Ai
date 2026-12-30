"""Verify the Python environment before starting AI brain development.

Run with the project virtual environment:
    venv\\Scripts\\python.exe verify.py

Exit code 0 means every check passed; 1 means at least one failed.
"""

import importlib
import io
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from importlib import metadata
from pathlib import Path


def test_numpy(np):
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    x = np.linalg.solve(a, np.array([9.0, 8.0]))
    assert np.allclose(x, [2.0, 3.0]), x
    return "solved a 2x2 linear system"


def test_pandas(pd):
    df = pd.DataFrame({"group": ["a", "b", "a"], "value": [1, 2, 3]})
    csv = df.to_csv(index=False)
    totals = pd.read_csv(io.StringIO(csv)).groupby("group")["value"].sum()
    assert totals.to_dict() == {"a": 4, "b": 2}, totals
    return "CSV round trip and groupby"


def test_sklearn(_):
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    x, y = load_iris(return_X_y=True)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, random_state=0, stratify=y)
    score = LogisticRegression(max_iter=1000).fit(x_tr, y_tr).score(x_te, y_te)
    assert score > 0.85, score
    return f"trained LogisticRegression on iris, accuracy {score:.2f}"


def test_matplotlib(matplotlib):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 4, 9])
    ax.set_title("verify")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    assert buffer.getvalue().startswith(b"\x89PNG")
    return f"rendered a PNG ({len(buffer.getvalue())} bytes)"


def test_joblib(joblib):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.joblib")
        joblib.dump({"weights": [1, 2, 3]}, path, compress=3)
        assert joblib.load(path) == {"weights": [1, 2, 3]}
    result = joblib.Parallel(n_jobs=2)(joblib.delayed(abs)(-i) for i in range(4))
    assert result == [0, 1, 2, 3], result
    return "dump/load and 2-worker parallel run"


def test_streamlit(_):
    """Start a real headless Streamlit server, probe it, then stop it."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        app = Path(tmp, "app.py")
        app.write_text("import streamlit as st\nst.write('ok')\n", encoding="utf-8")

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(app), default_timeout=60).run()
        assert not at.exception, at.exception
        assert at.markdown[0].value == "ok"

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        log_path = Path(tmp, "server.log")
        with log_path.open("w") as log:
            server = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(app),
                 "--server.headless=true", "--server.address=127.0.0.1",
                 f"--server.port={port}", "--browser.gatherUsageStats=false"],
                stdout=log, stderr=subprocess.STDOUT, cwd=tmp,
            )
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                url = f"http://127.0.0.1:{port}/_stcore/health"
                deadline = time.time() + 90
                while True:
                    assert server.poll() is None, log_path.read_text(errors="replace")
                    try:
                        with opener.open(url, timeout=3) as response:
                            assert response.status == 200
                            break
                    except OSError:
                        assert time.time() < deadline, log_path.read_text(errors="replace")
                        time.sleep(0.5)
            finally:
                server.terminate()
                server.wait(timeout=15)
    return "script ran and server health check returned 200"


def test_sqlite(sqlite3):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "verify.db")
        con = sqlite3.connect(path)
        try:
            with con:
                con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
                con.execute("INSERT INTO t (name) VALUES (?)", ("agent",))
        finally:
            con.close()
        con = sqlite3.connect(path)
        try:
            assert con.execute("SELECT name FROM t").fetchall() == [("agent",)]
        finally:
            con.close()
    return "wrote and re-read a database file"


# (label, import name, pip distribution name or None for the standard library, test)
LIBRARIES = [
    ("numpy", "numpy", "numpy", test_numpy),
    ("pandas", "pandas", "pandas", test_pandas),
    ("scikit-learn", "sklearn", "scikit-learn", test_sklearn),
    ("matplotlib", "matplotlib", "matplotlib", test_matplotlib),
    ("joblib", "joblib", "joblib", test_joblib),
    ("streamlit", "streamlit", "streamlit", test_streamlit),
    ("sqlite", "sqlite3", None, test_sqlite),
]


def check_libraries():
    failures = []
    for label, module_name, dist, test in LIBRARIES:
        try:
            module = importlib.import_module(module_name)
            if dist:
                version = metadata.version(dist)
            else:
                version = f"SQLite {module.sqlite_version} (standard library)"
        except Exception:
            print(f"[FAIL] {label:<13} import failed")
            traceback.print_exc(file=sys.stdout)
            failures.append(label)
            continue
        try:
            detail = test(module)
            print(f"[ OK ] {label:<13} {version} - {detail}")
        except Exception:
            print(f"[FAIL] {label:<13} {version} - imported, but the test failed")
            traceback.print_exc(file=sys.stdout)
            failures.append(label)
    return failures


def check_python_compatibility():
    """Check every installed distribution's Requires-Python against this interpreter."""
    try:
        from packaging.specifiers import SpecifierSet
    except ImportError:
        from pip._vendor.packaging.specifiers import SpecifierSet

    current = platform.python_version()
    tag = f"Programming Language :: Python :: {sys.version_info[0]}.{sys.version_info[1]}"
    incompatible, total = [], 0
    for dist in metadata.distributions():
        total += 1
        required = dist.metadata.get("Requires-Python")
        if required and not SpecifierSet(required).contains(current, prereleases=True):
            incompatible.append(f"{dist.metadata['Name']} needs Python {required}")

    if incompatible:
        print(f"[FAIL] Requires-Python: {len(incompatible)} of {total} packages reject {current}")
        for line in incompatible:
            print(f"       {line}")
    else:
        print(f"[ OK ] Requires-Python: all {total} installed packages accept {current}")

    # Informational only: a missing classifier does not mean the package is broken.
    for _, _, name, _ in LIBRARIES:
        if name:
            try:
                classifiers = metadata.metadata(name).get_all("Classifier") or []
            except metadata.PackageNotFoundError:
                continue
            listed = "lists" if tag in classifiers else "does not list"
            print(f"[INFO] {name} {listed} this Python version in its classifiers")
    return ["python compatibility"] if incompatible else []


def check_conflicts():
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True
    )
    output = (result.stdout + result.stderr).strip()
    print(f"[{' OK ' if result.returncode == 0 else 'FAIL'}] pip check: {output}")
    return ["dependency conflicts"] if result.returncode else []


def main():
    in_venv = sys.prefix != sys.base_prefix
    print("=== Environment ===")
    print(f"Python      : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"Executable  : {sys.executable}")
    print(f"Platform    : {platform.platform()}")
    print(f"[{' OK ' if in_venv else 'FAIL'}] running inside a virtual environment: {in_venv}")
    failures = [] if in_venv else ["virtual environment"]

    print("\n=== Libraries (import, version, functional test) ===")
    failures += check_libraries()

    print("\n=== Python version compatibility ===")
    failures += check_python_compatibility()

    print("\n=== Dependency conflicts ===")
    failures += check_conflicts()

    print("\n=== Result ===")
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        print("Do not start AI brain development yet.")
        return 1
    print("ALL CHECKS PASSED. The environment is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
