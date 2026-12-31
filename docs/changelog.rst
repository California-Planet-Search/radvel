Changelog
=========

1.6.10 (2026-12-31)
-------------------

Some numbers change without any change to your setup file. The entries marked "Changes results" say which.

- Use ``NumericalPrior`` and ``UserDefinedPrior`` on one parameter in nested sampling, which raised "No prior specified". A prior on several parameters now raises an error that names it; it used to be left out without a warning if each parameter also had its own prior. ``NumericalPrior.transform`` no longer returns values half a bin too low. (#481)
- Changes results: ``radvel ic`` refits the simpler models when a prior excludes the removed term (for example ``K = 0`` or no trend). Those models used to keep the full model's other parameters, or report ``-inf``, so differences in BIC and AICc can get much smaller. (#482)
- Changes results: the ``ln L`` column of ``radvel ic`` is the likelihood alone. It used to include the priors. BIC and AICc never did. (#482)
- ``PositiveKPrior`` no longer rejects ``K`` below 1 m/s in ``logk`` bases, ``model_comp`` no longer adds to the list from an earlier call, and tables with an infinite AICc no longer crash. (#482)
- Changes results: uncertainties of ``omega`` and ``Tperi`` are right when the posterior crosses the point where the angle or the period wraps. They could come out as large as 3 radians or half a period. ``radvel table`` and ``radvel report`` no longer crash on ``omega`` with pandas 3. (#483)
- Changes results: the RV table of a report no longer shifts the second and later instruments by their starting ``gamma``. (#483)
- ``radvel.mcmc`` and ``radvel.nested_sampling.run`` leave the posterior as it was. It used to end up at a random sample. (#483)
- Report parameter tables name both bases and give units for a single instrument, and ``draw_models_from_chain`` returns different models and accepts thinned chains. (#483)
- Changes results: GP likelihoods solve for ``gamma`` when it has ``vary=False, linear=True``, as in the GP tutorial. It used to stay at its starting value. (#484)
- Changes results: ``--decorr`` matches each slope to its own variable when one name is part of another, and is applied before a linear ``gamma`` is solved for. Refit older runs that used either. (#484)
- Negative GP hyperparameters return ``-inf``, so fits and MCMC continue, and ``CeleriteLikelihood.predict`` works with a negative jitter. (#484)

1.6.9 (2026-12-07)
------------------

- Same code as 1.6.8, which never reached PyPI: GitHub retired the macOS 14 runner its wheel build used. macOS wheels are now built on macOS 15.

1.6.8 (2026-12-07)
------------------

- ``timeperi_to_timetrans(..., secondary=True)`` no longer adds a full period to a scalar secondary-eclipse time on the first cycle after periastron, and no longer errors on mixed array inputs. (#460)
- Keep the input parameter basis unchanged when converting orbital parameters. (#464)
- Preserve planet labels supplied by dict and JSON setups in model output. (#465)
- Retain the optimizer's returned point and update linear offsets when fitting a posterior. (#466)
- Honor ``radvel ic --fixjitter`` by keeping jitter at the nominal fit value during model comparisons. (#467)
- Sort celerite observations before initializing the kernel so it uses the same time order as the RVs. (#468)
- Wrap the phase difference in ``SecondaryEclipsePrior``, which put a spurious log-probability wall near phase wraparound, and accept a ``finite`` argument. (#469)
- Catch ``np.linalg.LinAlgError`` in ``GPLikelihood.logprob``. On NumPy 2.4 and later a singular GP covariance raised ``AttributeError`` instead of returning ``-inf``. (#470)
- Set ``vary`` correctly in ``to_any_basis``: 42 of the 81 basis pairs gave parameters that ``RVModel`` rejected. Parameters it creates now vary, so fix any you want held after converting. ``logper tp e w logk`` keeps ``tp``. (#472)
- Build a real no-GP model in ``radvel ic -t gp``, without the GP parameters or their priors. If every GP parameter is already fixed, the comparison has one row. (#473)
- Compute ``Tz`` in the MCMC convergence check as in Ford (2006); well-mixed ensembles no longer report ``Tz = -1``. ``maxGR`` changes slightly too, so ``radvel mcmc`` may stop sooner or later than before. (#474)

1.6.7 (2026-10-18)
------------------

- **Processes forked by a job now die of SIGTERM.** The job worker's
  SIGTERM handler, which turns SIGTERM into ``SystemExit`` so a cancel can
  interrupt it, was inherited by every process the job forked: RVsearch's
  ``multiprocessing`` pool workers and multi-ensemble MCMC. A child sent
  SIGTERM raised ``SystemExit`` instead of dying. Where that happened in
  code whose exceptions CPython prints and drops, such as an at-fork hook
  or a finalizer, the child lived on. The handler now raises only in the
  process that installed it; anywhere else it restores the default action
  and re-sends the signal.

- **Cancelling a job now stops it.** ``DELETE /jobs/{id}`` sent SIGTERM
  once and marked the row ``cancelled`` without checking that the worker
  stopped. On 2026-10-17 an RVsearch worker swallowed that SIGTERM (it
  arrived while a ``multiprocessing`` finalizer was joining the search's
  worker pool, which prints "Exception ignored" and carries on) and ran
  for almost four more hours under a ``cancelled`` row, leaving a child
  process stuck on a dead queue lock. The cancel now SIGKILLs the job and
  every process it started if it is still running after
  ``RADVEL_API_CANCEL_GRACE_S`` (default 30 s).

- **Each job runs in a process of its own.** Jobs shared a
  ``ProcessPoolExecutor``, where killing one worker breaks the pool and
  fails every other job in it: with ``RADVEL_API_WORKERS=8``, one stuck
  cancel would have taken seven fits down with it. Now each job process
  leads its own process group, so a kill reaches everything that job
  started and nothing else, and any process a job leaves behind when it
  ends is killed too. ``RADVEL_API_WORKERS`` still caps how many run at
  once. Job processes start with ``spawn`` (the API process has threads)
  and are not daemonic, so a job can start its own ``multiprocessing``
  pool. Extension workers must be importable by a fresh interpreter.

- **A job no longer outlives the API process.** A job process now watches
  its parent; if the API process dies, it fails its row and stops itself
  and its children instead of running on untracked.

- **A successful cancel no longer stops every later job.** The cancelled
  worker's ``SystemExit`` came back to the parent as the future's
  exception, and the done-callback re-raised it on the executor's manager
  thread, which ``concurrent.futures`` does not protect against
  ``BaseException``. That thread ended, and every job submitted after it
  stayed ``queued`` for the life of the process.

- **A job cancelled while it waits for a worker no longer runs anyway.**
  ``ProcessPoolExecutor`` marks the jobs in its call queue as running, so
  ``Future.cancel()`` cannot stop them. A worker now claims a job only if
  its row is still ``queued``.

- **A job stuck at exit no longer holds its slot.** A job process that
  recorded its result but never exited (waiting at exit on a thread or a
  ``multiprocessing`` pool) kept its slot, and with the default one
  worker every later job stayed ``queued``. It is now killed
  ``RADVEL_API_CANCEL_GRACE_S`` after its row shows the result.

- **A cancel reaches a job started by another uvicorn worker.** Under
  ``radvel serve --workers N`` the worker that started a job now watches
  its row and stops it when another worker marks it ``cancelled``. One
  uvicorn worker is still the recommended setup; see the API docs.

- **A shutdown is no longer reported as a cancel.** Jobs running when the
  service stops end ``failed`` with "the API service shut down ...;
  resubmit if still wanted", not ``cancelled: SIGTERM received``.

- Job processes now log at ``RADVEL_API_LOG_LEVEL``. ``RADVEL_API_WORKERS``
  below 1 (which left every job ``queued``) and a negative
  ``RADVEL_API_CANCEL_GRACE_S`` are now refused at startup.

1.6.6 (2026-10-06)
------------------

- **Other packages can add job kinds to the HTTP service.**
  ``radvel.api.extensions`` is the public surface: ``register_job_kind``,
  ``worker_setup``, ``capture_output``, ``progress_path`` and friends. An
  extension builds the app with ``create_app()``, registers its kinds,
  mounts its own router, and submits through the shared runner, so its
  jobs get the same SQLite rows, one-active-job-per-run guard,
  cancellation and ``GET /jobs/{id}`` polling as MCMC. ``JobKind`` in the
  schemas is now a plain string, and ``GET /jobs/{id}`` reads progress
  from ``<kind>_progress.json`` for registered kinds (``mcmc`` and ``ns``
  keep ``mcmc_progress.json``). RVsearch uses this to serve planet
  searches from the same container.

- **``numpy.str_`` parameter names are no longer dropped from
  ``Vector.names``.** The ``type(i) == str`` filter discarded them
  (they come from ``np.unique`` and ``CompositeLikelihood.extra_params``),
  and MCMC then failed with an ``IndexError`` in ``name_vary_params``
  (#451).

- **One failed job no longer stops every later MCMC/NS job.** A worker
  that failed re-raised its exception to the parent process.
  ``AdapterError`` is a dataclass, so ``Exception.args`` is empty and
  pickle rebuilds it by calling ``AdapterError()`` with no arguments,
  which fails; ``concurrent.futures`` answers a result it cannot read by
  marking the whole ``ProcessPoolExecutor`` broken, and a broken pool
  never recovers. In production one fit that hit a NaN on 2026-09-30 was
  followed by six days of ``500 Internal Server Error`` on every
  ``POST /runs/{id}/mcmc`` (``BrokenProcessPool: A child process
  terminated abruptly``) while ``/healthz`` reported ``ok``. Three
  changes:

  - the worker now raises a plain ``RuntimeError`` carrying the original
    type and message, so nothing a driver raises can break the pool (the
    job row already holds the full traceback);
  - ``AdapterError`` defines ``__reduce__`` and survives pickling;
  - ``JobRunner.submit()`` replaces a pool that really is broken (a
    worker killed by the OOM killer or by a cancel's SIGTERM) and runs
    the job, instead of answering 500 until the next restart. A job that
    was still waiting in the pool when it broke is marked ``failed`` with
    an error saying to resubmit, not left ``queued``.

- **The MAP fit is saved as a readable CSV, at full precision.**
  ``radvel fit`` writes ``<run>_map_params.csv`` beside the posterior
  pickle: one row per parameter in the fitting basis (``param``,
  ``value``, ``vary``), then ``logprob`` and ``time_base``. ``radvel
  mcmc`` overwrites it with the maximum-likelihood refit that
  ``sampling_postprocessing`` runs from the chain medians, so the file
  always holds the run's best MAP point. Until now that point lived only
  in the pickle (which needs ``radvel`` to read) and as ``maxparams``,
  which are rounded to the uncertainty's significant figures; a model
  evaluated from rounded values does not reproduce the fit's residuals.
  Values are written with ``%.17g`` so a round-trip parser recovers each
  double exactly.

1.6.5 (2026-09-17)
------------------

- **A queued job is no longer stranded when the API process dies.**
  ``JobRegistry.reconcile_orphaned()`` repaired rows left in ``running``
  whose worker pid was gone, but never looked at ``queued``.
  ``JobRunner.submit()`` inserts the row and *then* hands the work to the
  ``ProcessPoolExecutor``: if the process dies in between, the row keeps
  ``state='queued'`` with no pid, so it is not ``running`` and reconcile
  skipped it — while the executor only ever knows jobs submitted during
  its own process's life, so nothing would dispatch it again. Three MCMC
  jobs sat queued for six days behind this gap and a container recreate
  did not rescue them; every client meanwhile blocked for its full read
  timeout, which is indistinguishable from a slow fit. Such rows now
  reach ``failed`` with an error telling the caller to resubmit.
  Failing rather than re-dispatching is deliberate: an unattended restart
  that silently starts N queued MCMC fits is a thundering herd on a
  shared host, and the caller has the context to decide whether the fit
  is still wanted.
- **The container health check can pass again.** It ran ``python -c
  "import radvel._kepler"`` as a second clause, starting a fresh
  interpreter and importing a compiled extension inside a 5-second
  budget on a host that may be running several MCMC fits. ``/healthz``
  already imports that extension in-process and reports it as
  ``kepler_c``, so the clause re-answered a question the endpoint had
  just answered. The check timed out permanently — a failing streak over
  2200 while the service was healthy — and a container that is always
  unhealthy carries no signal, which is why the queue outage above went
  unnoticed for a fortnight. The check now greps the payload the
  endpoint already returns: same assertion, no interpreter start-up.
  ``curl --fail`` alone would not do, because a missing extension
  returns 200 with ``status: "degraded"``.
- **The service user has the home directory it is told it has.**
  ``useradd --no-create-home`` left ``$HOME=/home/radvel`` pointing at
  nothing, so matplotlib logged ``mkdir -p failed for path
  /home/radvel/.config/matplotlib`` on every start and fell back to
  ``/tmp``. Functionally harmless, but it is the first thing an outage
  investigation finds and it cost real time before being ruled out.
- **Optional API key authentication for the HTTP service.** Setting
  ``RADVEL_API_AUTH_KEY`` makes every request other than ``/healthz``
  and ``/version`` require a matching ``X-API-Key`` header. Leaving it
  unset keeps the middleware a no-op, so deployments that rely on
  network-level controls — a localhost-only bind, or a host firewall —
  need no configuration change. Keys are compared with
  ``secrets.compare_digest``, so a wrong key takes the same time to
  reject however many leading bytes happen to be correct. The two health
  paths stay exempt so monitoring keeps working against an authenticated
  service.

1.6.4 (2026-09-10)
------------------

- Re-cut release. The v1.6.3 tag exists on GitHub but never reached PyPI,
  failing the same way v1.6.2 did. The ``numpy<2.3`` pin added in 1.6.3
  was placed in ``CIBW_BEFORE_BUILD``, which installs into cibuildwheel's
  outer environment. ``pip wheel`` then builds under PEP 517 isolation: it
  creates a fresh environment and reinstalls the ``[build-system]
  requires`` list from ``pyproject.toml`` from scratch, so the pin was
  never present in the environment that actually performed the build and
  an unpinned NumPy 2.5.3 was source-built again.
- The pin now lives in ``[build-system] requires`` in ``pyproject.toml``,
  which is the list build isolation reads. It carries a
  ``python_version < '3.14'`` marker so that a flat pin does not make
  radvel unbuildable from source on Python versions that ``numpy<2.3``
  does not support; ``requires-python`` has no upper bound.

1.6.3 (2026-09-10)
------------------

- Re-cut release. The v1.6.2 tag exists on GitHub but never reached
  PyPI: the ``build-wheels (ubuntu-latest)`` job failed, so the
  ``publish`` job was skipped. NumPy 2.5.3 stopped shipping
  glibc-2.17 wheels for CPython 3.12 and 3.13 (it now ships
  ``manylinux_2_27``/``manylinux_2_28`` only), and the Linux wheels
  are built in the ``manylinux2014`` image, which is glibc 2.17. pip
  could not use those wheels, fell back to the NumPy sdist, and the
  source build failed with ``NumPy requires GCC >= 10.3``.
- The build-time NumPy is now pinned to ``numpy<2.3``, which still
  publishes ``manylinux_2_17`` wheels across the whole build matrix
  (2.2.6 for CPython 3.11 through 3.13, 2.0.2 for 3.9). Building an
  extension against an older NumPy 2.x is safe at runtime: the
  NumPy 2 C ABI is forward compatible, so the wheels keep working
  with newer NumPy at import time. Pinning here rather than moving
  the builder to ``manylinux_2_28`` keeps publishing Linux wheels
  usable on older cluster operating systems such as CentOS 7.

1.6.2 (2026-09-10)
------------------

- Docker image no longer ships the build-stage wheels. They were
  copied into their own layer with ``COPY``, so the ``rm -rf /wheels``
  that followed could only write a whiteout on top of a layer that
  was already committed, and every pull carried them. The wheels are
  now bind-mounted from the builder stage with
  ``RUN --mount=type=bind``, which is never committed to a layer, so
  there is nothing left to remove.
- Docs build pins ``mistune==3.3.3``.

1.6.1 (2026-05-14)
------------------

- Re-cut release. The v1.6.0 release tag exists on GitHub and GHCR
  (``ghcr.io/california-planet-search/radvel-api:1.6.0``) but never
  reached PyPI because the ``build-wheels (macos-13)`` job sat queued
  for 19+ hours on GitHub's effectively-unavailable Intel macOS
  runners. v1.6.1 drops ``macos-13`` from the matrix and
  cross-compiles x86_64 macOS wheels from the ``macos-14`` ARM
  runner via cibuildwheel's ``CIBW_ARCHS_MACOS=arm64 x86_64`` — same
  wheel coverage, no dependence on Intel runners.

1.6.0 (2026-05-11)
------------------

**HTTP API + Docker service.** RadVel now ships an FastAPI-based HTTP
service that wraps the entire CLI workflow behind a JSON API plus an
optional browser UI. See :doc:`api_service` and :doc:`ui_guide`.

- New synchronous endpoints: ``POST /runs`` (create from JSON setup),
  ``POST /runs/{id}/{fit,derive,ic,tables,plots,report}``,
  ``GET /runs/{id}`` (parsed ``.stat``),
  ``GET /runs/{id}/files[/{name}]`` (download).
- New async endpoints with SQLite-persisted job state and SIGTERM
  cancellation: ``POST /runs/{id}/{mcmc,ns}`` returns ``202 {job_id}``;
  ``GET /jobs/{id}`` exposes live MCMC convergence telemetry from
  :any:`radvel.mcmc.statevars`; ``DELETE /jobs/{id}`` cancels.
- New optional UI at ``/ui`` (vanilla HTML + Tailwind CDN, no build
  step). Toggle with ``RADVEL_API_ENABLE_UI``.
- ``radvel serve`` CLI subcommand boots the service via uvicorn.
- Multi-stage Dockerfile bundles TeX Live so ``/report`` works out of
  the box. Multi-arch (amd64 + arm64) image published to
  ``ghcr.io/california-planet-search/radvel-api`` on every release.

**Library**

- :func:`radvel.utils.initialize_posterior_from_dict` builds a
  ``Posterior`` from a JSON-shaped dict; verified bit-for-bit
  consistent with the legacy file path.
- :func:`radvel.mcmc.mcmc` accepts an additive ``progress_callback``
  kwarg invoked at the end of each convergence check.
- The Cython Kepler extension build is unchanged; the existing
  NumPy fallback still runs when ``radvel._kepler`` is unavailable.

1.5.7 (2025-XX)
---------------

- Fix Coveralls upload on Dependabot PRs (#418).
- Build platform-specific wheels with cibuildwheel (#413).
