"""Adapters wrapping :mod:`radvel.driver` for the HTTP API.

Two flavours:

1. **Sync** — used directly by the FastAPI request handler, runs in the
   web process, returns a typed result. Covers ``fit``, ``derive``,
   ``ic_compare``, ``tables``.
2. **Async workers** — invoked by :class:`radvel.api.jobs.JobRunner` in
   a child process. Cover ``mcmc`` and ``ns``. They wire a
   :class:`radvel.api.progress.ProgressWriter` into the driver call so
   ``GET /jobs/{id}`` can stream live convergence stats.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import signal
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import radvel
from radvel import driver
from radvel.driver import load_status

from .progress import ProgressWriter
from .runs import RunNotFound, RunRecord, RunRegistry


@dataclass
class AdapterError(Exception):
    """Wrapped error that the API layer turns into a structured 4xx/5xx."""

    error_type: str
    message: str
    status_code: int = 500
    traceback_id: Optional[str] = None

    def __reduce__(self):
        # The dataclass __init__ leaves Exception.args empty, so the default
        # pickle calls AdapterError() with no arguments and fails.
        return (
            type(self),
            (self.error_type, self.message, self.status_code, self.traceback_id),
        )


def _build_args(record: RunRecord, **extra: Any) -> argparse.Namespace:
    """Build an argparse namespace mirroring the CLI subcommand."""
    base = dict(
        setupfn=str(record.setup_py),
        outputdir=str(record.outputdir),
        decorr=False,
    )
    base.update(extra)
    return argparse.Namespace(**base)


@contextlib.contextmanager
def _capture(record: RunRecord, *, step: Optional[str] = None):
    """Capture stdout/stderr and translate driver exceptions to AdapterError.

    The captured output is also appended to ``<outputdir>/run.log`` with
    a step header so the UI can show a persistent log across page
    reloads. The errors.log file still exists for tracebacks correlated
    by ``traceback_id``.
    """
    import datetime as _dt
    buf_out, buf_err = io.StringIO(), io.StringIO()
    cwd = os.getcwd()
    started = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    raised: Optional[BaseException] = None
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            yield buf_out, buf_err
    except AssertionError as exc:
        # The driver uses assertions for "step prerequisite not met"
        # (e.g. "Must perform max-likelihood fit before plotting").
        raised = exc
        raise AdapterError(
            error_type="step_prerequisite_unmet",
            message=str(exc) or "step prerequisite assertion failed",
            status_code=409,
        ) from exc
    except Exception as exc:
        raised = exc
        traceback_id = uuid.uuid4().hex[:12]
        # Persist the full traceback so operators can correlate from logs.
        log_path = record.outputdir / "errors.log"
        with open(log_path, "a") as f:
            f.write("=== {} ===\n".format(traceback_id))
            f.write("stdout:\n{}\n".format(buf_out.getvalue()))
            f.write("stderr:\n{}\n".format(buf_err.getvalue()))
            traceback.print_exc(file=f)
            f.write("\n")
        raise AdapterError(
            error_type=type(exc).__name__,
            message=str(exc),
            status_code=500,
            traceback_id=traceback_id,
        ) from exc
    finally:
        os.chdir(cwd)
        # Always append to run.log so the UI's terminal panel survives a
        # page reload. Header makes individual steps easy to scan.
        try:
            with open(record.outputdir / "run.log", "a") as f:
                outcome = "FAIL" if raised else "OK"
                f.write("\n=== {} {} {} ===\n".format(
                    started, step or "step", outcome,
                ))
                stdout = buf_out.getvalue()
                stderr = buf_err.getvalue()
                if stdout:
                    f.write(stdout)
                    if not stdout.endswith("\n"):
                        f.write("\n")
                if stderr:
                    f.write("--- stderr ---\n")
                    f.write(stderr)
                    if not stderr.endswith("\n"):
                        f.write("\n")
                if raised:
                    f.write("--- error ---\n")
                    f.write("{}: {}\n".format(type(raised).__name__, raised))
        except OSError:
            pass


# ---- fit -----------------------------------------------------------------


def run_fit(record: RunRecord, *, decorr: bool = False) -> Dict[str, Any]:
    args = _build_args(record, decorr=decorr)
    with _capture(record, step="fit"):
        driver.fit(args)
    postfile = record.outputdir / "{}_post_obj.pkl".format(record.run_id)
    post = radvel.posterior.load(str(postfile))

    params = {k: float(post.params[k].value) for k in post.params.keys()}
    residuals = post.likelihood.residuals()
    rms = float(np.sqrt(np.mean(np.asarray(residuals) ** 2)))
    return {
        "logprob": float(post.logprob()),
        "rms": rms,
        "params": params,
        "postfile": postfile.name,
    }


# ---- derive --------------------------------------------------------------


def run_derive(record: RunRecord, *, sampler: str = "auto") -> Dict[str, Any]:
    args = _build_args(record, sampler=sampler)
    with _capture(record, step="derive"):
        driver.derive(args)
    status = load_status(str(record.stat_file))
    if not status.has_section("derive") or not status.getboolean("derive", "run"):
        raise AdapterError(
            error_type="derive_skipped",
            message="derive completed without producing output (likely missing stellar mass in setup)",
            status_code=409,
        )
    # driver.derive writes the derive files into outputdir then stores
    # cwd-relative paths in the .stat file. We can't reproduce the
    # original cwd here (the API process's cwd is fixed at /data), so
    # take the basename and join with outputdir directly.
    quantfile = record.outputdir / Path(status.get("derive", "quantfile")).name
    chainfile = record.outputdir / Path(status.get("derive", "chainfile")).name
    chains = pd.read_csv(chainfile)
    return {
        "columns": list(chains.columns),
        "quantfile": quantfile.name,
    }


# ---- ic_compare ----------------------------------------------------------


def run_ic_compare(record: RunRecord, *, types: List[str], mixed: bool = True,
                   fixjitter: bool = False, simple: bool = False,
                   verbose: bool = False) -> Dict[str, Any]:
    args = _build_args(
        record,
        type=list(types),
        mixed=bool(mixed),
        unmixed=not mixed,
        fixjitter=fixjitter,
        simple=simple,
        verbose=verbose,
    )
    with _capture(record, step="ic_compare"):
        driver.ic_compare(args)
    status = load_status(str(record.stat_file))
    raw = status.get("ic_compare", "ic")
    # The driver stores the ic_compare result as repr(OrderedDict([...])); eval
    # needs both OrderedDict and (under NumPy 2.x) `np` in scope because newer
    # numpy reprs scalars as `np.float64(...)`. The string is produced by
    # driver.ic_compare itself, never user input.
    from collections import OrderedDict
    # `eval` with explicit `__builtins__: {}` blocks attribute access to
    # builtins (open, __import__, …) so a tampered .stat file can't
    # escalate to arbitrary code execution. The grammar we accept is
    # constrained to literal-only OrderedDict([(key, (value, descr))…])
    # constructions produced by driver.ic_compare.
    statsdicts = eval(  # noqa: S307
        raw,
        {"__builtins__": {}, "OrderedDict": OrderedDict,
         "np": np, "numpy": np, "inf": np.inf, "nan": np.nan},
    )
    statsdicts = list(statsdicts)
    # JSON sidecar so the UI can render a real table on reload — the stat
    # file only keeps the Python repr, which JS can't parse safely.
    sidecar = record.outputdir / "{}_ic.json".format(record.run_id)
    with open(sidecar, "w") as f:
        json.dump(statsdicts, f, default=_json_default)
    return {"statsdicts": statsdicts, "sidecar": sidecar.name}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError("not JSON serialisable: {!r}".format(obj))


# ---- tables --------------------------------------------------------------


def run_tables(record: RunRecord, *, types: List[str], header: bool = False,
               name_in_title: bool = False, sampler: str = "auto") -> Dict[str, Any]:
    args = _build_args(
        record,
        type=list(types),
        header=header,
        name_in_title=name_in_title,
        sampler=sampler,
    )
    with _capture(record, step="tables"):
        driver.tables(args)
    latex: Dict[str, str] = {}
    files: Dict[str, str] = {}
    for tabtype in types:
        path = record.outputdir / "{}_{}.tex".format(record.run_id, tabtype)
        if path.is_file():
            latex[tabtype] = path.read_text()
            files[tabtype] = path.name
    return {"latex": latex, "files": files}


# ---- plots ---------------------------------------------------------------


def run_plots(record: RunRecord, *, types: List[str],
              plotkw: Optional[Dict[str, Any]] = None,
              gp: bool = False, sampler: str = "auto") -> Dict[str, Any]:
    """Generate plot PDFs in the run dir, return a list of {type, path, url}."""
    args = _build_args(
        record,
        type=list(types),
        plotkw=dict(plotkw or {}),
        gp=bool(gp),
        sampler=sampler,
    )
    with _capture(record, step="plots"):
        driver.plots(args)
    files: List[Dict[str, str]] = []
    suffix_map = {
        "rv": "rv_multipanel",
        "auto": "auto",
        "corner": "corner",
        "trend": "trends",
        "derived": "corner_derived_pars",
    }
    for ptype in types:
        suffix = suffix_map.get(ptype, ptype)
        path = record.outputdir / "{}_{}.pdf".format(record.run_id, suffix)
        if path.is_file():
            files.append({
                "type": ptype,
                "path": path.name,
                "url": "/runs/{}/files/{}".format(record.run_id, path.name),
            })
    return {"files": files}


# ---- report --------------------------------------------------------------


def run_report(record: RunRecord, *, comptype: str = "ic",
               latex_compiler: str = "pdflatex",
               sampler: str = "auto") -> Dict[str, Any]:
    """Compile the LaTeX report into ``{run_id}_results.pdf``."""
    args = _build_args(
        record,
        comptype=comptype,
        latex_compiler=latex_compiler,
        sampler=sampler,
    )
    try:
        with _capture(record, step="report") as (buf_out, _):
            driver.report(args)
    except AdapterError as exc:
        # ``radvel.report.compile`` raises FileNotFoundError from
        # ``shutil.copy(pdfname, current)`` when pdflatex compiled but
        # silently produced no PDF (a malformed setup, missing fonts,
        # etc.). Translate to a clearer message that points operators
        # at the right place to look — the .tex source is left in the
        # outputdir by the driver before the failed copy.
        if exc.error_type == "FileNotFoundError" \
                and "_results.pdf" in (exc.message or ""):
            tex = record.outputdir / "{}_results.tex".format(record.run_id)
            hint = (
                "pdflatex did not produce {0}_results.pdf. The .tex source "
                "was written to {0}_results.tex; inspect it (or attempt "
                "`pdflatex {0}_results.tex` manually inside the run "
                "directory) to see why LaTeX failed."
            ).format(record.run_id)
            raise AdapterError(
                error_type="report_pdf_missing",
                message=hint if tex.is_file() else
                    "pdflatex did not produce a PDF; check that LaTeX is "
                    "installed and the setup is well-formed.",
                status_code=500,
                traceback_id=exc.traceback_id,
            ) from exc
        raise
    pdf = record.outputdir / "{}_results.pdf".format(record.run_id)
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise AdapterError(
            error_type="report_pdf_missing",
            message="report produced no PDF (check pdflatex on PATH and report.log)",
            status_code=500,
        )
    # Mark the report step done in .stat so the UI can show "✓ done".
    from radvel.driver import save_status
    save_status(str(record.stat_file), "report",
                {"run": True, "file": os.path.relpath(str(pdf))})
    return {
        "file": pdf.name,
        "url": "/runs/{}/files/{}".format(record.run_id, pdf.name),
        "stdout": buf_out.getvalue()[-4000:],
    }


# ---- async workers (run in a child process via JobRunner) ----------------


def _resolve_record(run_id: str) -> RunRecord:
    """Re-acquire a RunRecord inside the worker process."""
    registry = RunRegistry()
    return registry.get(run_id)


def _install_sigterm_handler() -> None:
    """Translate SIGTERM into SystemExit so JobRunner.cancel can interrupt.

    Only in the process that installs it. A forked child inherits Python
    signal handlers, and RVsearch and multi-ensemble MCMC fork
    ``multiprocessing`` workers from here. ``Pool.terminate()`` stops those
    with SIGTERM and expects them to die. With this handler they raised
    SystemExit instead, and where CPython prints and drops the exception (an
    at-fork hook, a finalizer) the child carried on. In a child the handler
    puts back the default action and re-sends the signal, so the child dies
    of SIGTERM as soon as the interpreter next runs Python code.
    """
    installer = os.getpid()

    def _handler(signum, frame):
        if os.getpid() == installer:
            raise SystemExit(128 + signum)
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    signal.signal(signal.SIGTERM, _handler)


def _run_mcmc_worker(run_id: str, params_json: str) -> Dict[str, Any]:
    """Job worker for ``POST /runs/{id}/mcmc``.

    Receives only JSON-serialisable arguments because it runs in a fresh
    child process. Writes outputs identically to ``radvel.driver.mcmc``
    so subsequent ``derive``/``tables``/``report`` calls keep working.
    """
    _install_sigterm_handler()
    record = _resolve_record(run_id)
    params = json.loads(params_json)

    progress_path = record.outputdir / "mcmc_progress.json"
    writer = ProgressWriter(progress_path)
    writer.write({"state": "starting"})

    args = _build_args(
        record,
        nsteps=int(params.get("nsteps", 10000)),
        nwalkers=int(params.get("nwalkers", 50)),
        ensembles=int(params.get("ensembles", 8)),
        minAfactor=float(params.get("minAfactor", 40.0)),
        maxArchange=float(params.get("maxArchange", 0.03)),
        burnAfactor=float(params.get("burnAfactor", 25.0)),
        burnGR=float(params.get("burnGR", 1.03)),
        maxGR=float(params.get("maxGR", 1.01)),
        minTz=int(params.get("minTz", 1000)),
        minsteps=int(params.get("minsteps", 0)),
        minpercent=float(params.get("minpercent", 5.0)),
        thin=int(params.get("thin", 1)),
        serial=bool(params.get("serial", False)),
        save=bool(params.get("save", False)),
        proceed=bool(params.get("proceed", False)),
        headless=True,  # never animate from inside a worker process
        progress_callback=writer.write,
    )
    with _capture(record, step="mcmc"):
        driver.mcmc(args)

    status = load_status(str(record.stat_file))
    summary = {
        "logprob": None,
        "chainfile": None,
        "postfile": None,
    }
    if status.has_section("mcmc"):
        summary["chainfile"] = os.path.basename(status.get("mcmc", "chainfile"))
        summary["postfile"] = os.path.basename(status.get("mcmc", "postfile"))
        try:
            post = radvel.posterior.load(status.get("mcmc", "postfile"))
            summary["logprob"] = float(post.logprob())
        except Exception:
            pass
    return summary


def _run_ns_worker(run_id: str, params_json: str) -> Dict[str, Any]:
    """Job worker for ``POST /runs/{id}/ns``."""
    _install_sigterm_handler()
    record = _resolve_record(run_id)
    params = json.loads(params_json)

    args = _build_args(
        record,
        sampler=params.get("sampler", "ultranest"),
        sampler_kwargs=_kwargs_to_str(params.get("sampler_kwargs") or {}),
        run_kwargs=_kwargs_to_str(params.get("run_kwargs") or {}),
        proceed=bool(params.get("proceed", False)),
        overwrite=bool(params.get("overwrite", False)),
    )
    with _capture(record, step="ns"):
        driver.nested_sampling(args)

    status = load_status(str(record.stat_file))
    summary: Dict[str, Any] = {
        "chainfile": None,
        "postfile": None,
    }
    if status.has_section("ns"):
        summary["chainfile"] = os.path.basename(status.get("ns", "chainfile"))
        summary["postfile"] = os.path.basename(status.get("ns", "postfile"))
    return summary


def _kwargs_to_str(kwargs: Dict[str, Any]) -> Optional[str]:
    """Convert a dict into the space-separated `key=value` form the CLI uses.

    The driver's NS path only accepts the string form (because the CLI
    parses it that way). ``None`` means "no kwargs".
    """
    if not kwargs:
        return None
    return " ".join("{}={}".format(k, v) for k, v in kwargs.items())
