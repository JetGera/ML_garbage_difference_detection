from __future__ import annotations

import json
import os
import subprocess
import threading
import traceback
import tempfile
import time
import sys
from pathlib import Path
from uuid import uuid4
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from .core import list_image_files, select_before_after
    from .methods import METHODS, METHOD_LABELS, get_method_spec, normalize_method_id
except ImportError:
    from core import list_image_files, select_before_after
    from methods import METHODS, METHOD_LABELS, get_method_spec, normalize_method_id

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METHOD_DISPLAY_VALUES = [f"{METHOD_LABELS[method_id]} [{method_id}]" for method_id in METHODS]
METHOD_DISPLAY_TO_ID = {display_value: method_id for display_value, method_id in zip(METHOD_DISPLAY_VALUES, METHODS)}
METHOD_ID_TO_DISPLAY = {method_id: display_value for display_value, method_id in zip(METHOD_DISPLAY_VALUES, METHODS)}


def _find_conda_exe() -> Path | None:
    candidates = []
    conda_env = os.environ.get("CONDA_EXE")
    if conda_env:
        candidates.append(Path(conda_env))
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "Scripts" / "conda.exe")
    local_appdata = os.environ.get("LOCALAPPDATA")
    candidates.extend(
        [
            Path(r"C:\ProgramData\anaconda3\Scripts\conda.exe"),
            Path(r"C:\ProgramData\miniconda3\Scripts\conda.exe"),
            Path.home() / "anaconda3" / "Scripts" / "conda.exe",
            Path.home() / "miniconda3" / "Scripts" / "conda.exe",
        ]
    )
    if local_appdata:
        candidates.extend(
            [
                Path(local_appdata) / "anaconda3" / "Scripts" / "conda.exe",
                Path(local_appdata) / "miniconda3" / "Scripts" / "conda.exe",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _find_env_python(env_name: str) -> Path | None:
    # 1. Try to find the conda executable first to infer the envs directory
    conda_exe = _find_conda_exe()
    if conda_exe:
        # conda_exe is usually in <base>\Scripts\conda.exe
        # or <base>\condabin\conda.bat
        conda_base = None
        if conda_exe.parent.name == "Scripts":
            conda_base = conda_exe.parent.parent
        elif conda_exe.parent.name == "condabin":
            conda_base = conda_exe.parent.parent
        
        if conda_base:
            env_python = conda_base / "envs" / env_name / "python.exe"
            if env_python.exists():
                return env_python

    # 2. Fallback to common locations if conda exe doesn't help
    local_appdata = os.environ.get("LOCALAPPDATA")
    candidates = [
        Path(r"C:\ProgramData\anaconda3\envs") / env_name / "python.exe",
        Path(r"C:\ProgramData\miniconda3\envs") / env_name / "python.exe",
        Path.home() / "anaconda3" / "envs" / env_name / "python.exe",
        Path.home() / "miniconda3" / "envs" / env_name / "python.exe",
        Path.home() / ".conda" / "envs" / env_name / "python.exe",
    ]
    if local_appdata:
        candidates.extend([
            Path(local_appdata) / "anaconda3" / "envs" / env_name / "python.exe",
            Path(local_appdata) / "miniconda3" / "envs" / env_name / "python.exe",
        ])
    
    for candidate in candidates:
        if candidate.exists():
            return candidate
            
    return None


def _current_python_executable() -> Path | None:
    python_exe = Path(sys.executable)
    if python_exe.exists() and any(part.lower() == "envs" for part in python_exe.parts):
        return python_exe
    return None


def _current_env_name() -> str | None:
    """Conda env name of the interpreter running the GUI (…/envs/<name>/python.exe)."""
    parts = [p.lower() for p in Path(sys.executable).parts]
    if "envs" in parts:
        index = parts.index("envs")
        if index + 1 < len(parts):
            return Path(sys.executable).parts[index + 1]
    return None


class _PersistentWorker:
    """One long-lived analysis process per conda env, keeping models loaded.

    Used when the GUI itself runs in a different env than the methods (it only
    needs tkinter, so that is the normal case): a fresh subprocess per analysis
    reloaded every model, which made even the "fast" precheck take ~7 s.
    """

    READY_MARKER = "__READY__"
    RESULT_MARKER = "__RESULT__"

    def __init__(self, python_exe: Path, cwd: Path) -> None:
        self.python_exe = python_exe
        self.cwd = cwd
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, ready_timeout: float = 180.0) -> bool:
        # The lock must cover startup too: the warm-up thread and a user-
        # triggered analysis would otherwise both read the worker's stdout, and
        # whichever got there first would swallow the other's line (the
        # analysis then waited forever for a result the warm-up had eaten).
        with self._lock:
            return self._start_locked(ready_timeout)

    def _start_locked(self, ready_timeout: float = 180.0) -> bool:
        if self.running:
            return True
        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        env["PYTHONIOENCODING"] = "utf-8"  # child prints Slovak text
        self._process = subprocess.Popen(
            [str(self.python_exe), "-u", "-m", "launcher.worker", "--serve"],
            cwd=str(self.cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", env=env,
        )
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            line = self._process.stdout.readline()
            if not line:
                break
            if line.strip() == self.READY_MARKER:
                return True
        self._stop_locked()
        return False

    def analyze(self, method_id: str, before: Path, after: Path, device: str = "auto") -> dict:
        with self._lock:
            if not self.running and not self._start_locked():
                raise RuntimeError("Could not start the persistent analysis worker.")
            request = {"method_id": method_id, "before": str(before), "after": str(after), "device": device}
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            while True:
                line = self._process.stdout.readline()
                if not line:
                    self._stop_locked()
                    raise RuntimeError("The analysis worker exited unexpectedly.")
                if line.startswith(self.RESULT_MARKER):
                    return json.loads(line[len(self.RESULT_MARKER):])

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=5)
        except Exception:
            pass
        finally:
            if process.poll() is None:
                process.kill()


def _payload_to_result(data: dict):
    try:
        from .core import AnalysisResult
    except ImportError:
        from core import AnalysisResult

    artifacts = {key: Path(value) for key, value in data.get("artifacts", {}).items()}
    preview_image_path = data.get("preview_image_path")
    return AnalysisResult(
        method_id=data["method_id"],
        method_name=data["method_name"],
        summary=data["summary"],
        metrics=data["metrics"],
        before_path=Path(data["before_path"]),
        after_path=Path(data["after_path"]),
        preview_text=data["preview_text"],
        preview_image_path=Path(preview_image_path) if preview_image_path else None,
        artifacts=artifacts,
    )


class LauncherApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AI Photo Pair Analyzer")
        self.geometry("1400x900")
        self.minsize(1200, 800)

        self.folder_var = tk.StringVar(value="")
        self.method_var = tk.StringVar(value=METHOD_ID_TO_DISPLAY[METHODS[0]])
        self.status_var = tk.StringVar(value="Choose a folder with an image pair and start the analysis.")

        self.before_text_label: tk.Text | None = None
        self.after_text_label: tk.Text | None = None
        self.preview_image_label: tk.Label | None = None
        self.preview_caption_label: ttk.Label | None = None
        self.result_text: tk.Text | None = None
        self.preview_image: tk.PhotoImage | None = None

        # Analysis used to spawn a fresh worker process per run, so every run
        # paid the model-loading cost again (~6 s for the light precheck, more
        # for YOLO). When the method's conda env is the one already running the
        # GUI, run it in-process instead and keep the loaded runner around.
        self._runner_cache: dict[str, object] = {}
        self._runner_lock = threading.Lock()

        self._build_ui()
        # load saved preferences (last folder and method)
        try:
            self._load_prefs()
        except Exception:
            # don't fail GUI startup for prefs issues
            pass
        # save prefs whenever these vars change
        try:
            self.folder_var.trace_add("write", lambda *_args: self._save_prefs())
            self.method_var.trace_add("write", lambda *_args: self._save_prefs())
        except Exception:
            pass

        # Warm up whichever execution path the first analysis will use, in the
        # background, so it doesn't pay the model-loading cost.
        threading.Thread(target=self._warm_up_analysis_path, daemon=True).start()

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=12)
        container.pack(fill="both", expand=True)

        top = ttk.Frame(container)
        top.pack(fill="x")

        folder_row = ttk.Frame(top)
        folder_row.pack(fill="x", pady=(0, 8))
        ttk.Label(folder_row, text="Image pair folder:", width=20).pack(side="left")
        ttk.Entry(folder_row, textvariable=self.folder_var).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(folder_row, text="Browse", command=self.choose_folder).pack(side="left")

        method_row = ttk.Frame(top)
        method_row.pack(fill="x", pady=(0, 8))
        ttk.Label(method_row, text="Method:", width=20).pack(side="left")
        method_combo = ttk.Combobox(method_row, textvariable=self.method_var, values=METHOD_DISPLAY_VALUES, state="readonly")
        method_combo.pack(side="left", fill="x", expand=True)
        method_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_method_hint())

        action_row = ttk.Frame(top)
        action_row.pack(fill="x", pady=(0, 8))
        ttk.Button(action_row, text="Run analysis", command=self.run_analysis).pack(side="left")
        ttk.Label(action_row, textvariable=self.status_var).pack(side="left", padx=12)

        self.method_hint = ttk.Label(top, text="")
        self.method_hint.pack(fill="x", pady=(0, 8))
        self._update_method_hint()

        body = ttk.PanedWindow(container, orient=tk.HORIZONTAL)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body, padding=8)
        right = ttk.Frame(body, padding=8)
        body.add(left, weight=2)
        body.add(right, weight=1)

        text_grid = ttk.Frame(left)
        text_grid.pack(fill="both", expand=True)
        text_grid.columnconfigure(0, weight=1)
        text_grid.columnconfigure(1, weight=1)
        text_grid.rowconfigure(0, weight=1)
        text_grid.rowconfigure(1, weight=1)

        self.before_text_label = self._make_text_panel(text_grid, "Before", 0, 0)
        self.after_text_label = self._make_text_panel(text_grid, "After", 0, 1)
        self._make_preview_panel(text_grid, "Result", 1, 0, colspan=2)

        result_frame = ttk.LabelFrame(right, text="Results", padding=8)
        result_frame.pack(fill="both", expand=True)
        result_toolbar = ttk.Frame(result_frame)
        result_toolbar.pack(fill="x", pady=(0, 6))
        ttk.Button(result_toolbar, text="Copy text", command=self.copy_results_text).pack(side="left")
        self.result_text = tk.Text(result_frame, wrap="word", height=30)
        scroll = ttk.Scrollbar(result_frame, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scroll.set)
        self.result_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self._install_text_copy_support(self.result_text)

    def _make_text_panel(self, parent: ttk.Frame, title: str, row: int, column: int, colspan: int = 1) -> tk.Text:
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        frame.grid(row=row, column=column, columnspan=colspan, sticky="nsew", padx=6, pady=6)
        parent.grid_rowconfigure(row, weight=1)
        parent.grid_columnconfigure(column, weight=1)
        widget = tk.Text(frame, wrap="word", height=10)
        widget.pack(fill="both", expand=True)
        widget.configure(state="disabled")
        return widget

    def _make_preview_panel(self, parent: ttk.Frame, title: str, row: int, column: int, colspan: int = 1) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=8)
        frame.grid(row=row, column=column, columnspan=colspan, sticky="nsew", padx=6, pady=6)
        parent.grid_rowconfigure(row, weight=1)
        parent.grid_columnconfigure(column, weight=1)

        self.preview_image_label = tk.Label(frame, text="The final map will appear here", anchor="center", justify="center", bg="#111111", fg="white")
        self.preview_image_label.pack(fill="both", expand=True)
        self.preview_caption_label = ttk.Label(frame, text="")
        self.preview_caption_label.pack(fill="x", pady=(6, 0))

    def _update_method_hint(self) -> None:
        method_id = self._resolve_selected_method_id()
        spec = get_method_spec(method_id)
        self.method_hint.configure(text=f"Current method: {spec.label} | conda env: {spec.env_name}")

    def _resolve_selected_method_id(self) -> str:
        value = normalize_method_id(self.method_var.get().strip())
        if value in METHODS:
            return value
        if value in METHOD_DISPLAY_TO_ID:
            return METHOD_DISPLAY_TO_ID[value]
        if value in METHOD_ID_TO_DISPLAY:
            return value
        return METHODS[0]

    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Choose an image pair folder")
        if folder:
            self.folder_var.set(folder)
            self.status_var.set("Folder selected. You can start the analysis.")

    def run_analysis(self) -> None:
        folder = self.folder_var.get().strip()
        if not folder:
            messagebox.showwarning("No folder", "Please select a folder with images first.")
            return

        path = Path(folder)
        if not path.exists():
            messagebox.showerror("Error", "The folder does not exist.")
            return

        try:
            image_files = list_image_files(path)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return

        if len(image_files) < 2:
            messagebox.showwarning("Too few files", "At least 2 images are required in the folder.")
            return

        before_path, after_path = select_before_after(image_files)
        self.status_var.set("Analysis started...")
        self._set_text(
            "Selected pair for analysis:\n"
            f"Before: {before_path.name}\n"
            f"After: {after_path.name}\n\n"
        )

        worker = threading.Thread(
            target=self._run_worker,
            args=(before_path, after_path),
            daemon=True,
        )
        worker.start()

    def _warm_up_analysis_path(self) -> None:
        """Warm whichever execution path the first analysis will take.

        The GUI needs only tkinter, so it usually runs in a different conda env
        than the methods (here: 'AI', which has no torch at all). Two cases:
        same env → preload the shared models in-process; different env → start
        the persistent worker there, which loads them once. Either way the cost
        is paid in the background while the user is still choosing a folder,
        instead of landing on the first analysis (~7 s).
        """
        try:
            method_env = "projekt-base"
            try:
                method_env = get_method_spec(self._resolve_selected_method_id()).env_name
            except Exception:
                pass

            if _current_env_name() == method_env:
                try:
                    from .shared_models import preload
                except ImportError:
                    from shared_models import preload
                self.after(0, lambda: self.status_var.set("Preloading shared models (CLIP, LoFTR)..."))
                status = preload(device="auto")
                state = (f"CLIP: {'ok' if status['relevance'] else 'n/a'}, "
                         f"LoFTR: {'ok' if status['scene_match'] else 'n/a'}")
                self.after(0, lambda: self.status_var.set(f"Models ready ({state}). Choose a folder and start."))
                return

            worker = self._get_persistent_worker(method_env)
            if worker is None:
                self.after(0, lambda: self.status_var.set(
                    f"No python found for env '{method_env}' — analyses will be slow."))
                return
            self.after(0, lambda: self.status_var.set(
                f"Starting warm analysis worker in '{method_env}' (loads models once)..."))
            ready = worker.start()
            message = (f"Worker ready in '{method_env}'. Choose a folder and start." if ready
                       else f"Worker in '{method_env}' did not start; falling back to per-run subprocesses.")
            self.after(0, lambda message=message: self.status_var.set(message))
        except Exception as exc:  # never block the UI on warm-up
            self.after(0, lambda exc=exc: self.status_var.set(f"Warm-up skipped: {exc}"))

    def _get_persistent_worker(self, env_name: str) -> _PersistentWorker | None:
        """One warm worker per conda env; None if that env's python is missing."""
        with self._runner_lock:
            key = f"__worker__{env_name}"
            worker = self._runner_cache.get(key)
            if worker is None:
                env_python = _find_env_python(env_name)
                if env_python is None:
                    return None
                worker = _PersistentWorker(env_python, PROJECT_ROOT)
                self._runner_cache[key] = worker
            return worker

    def _get_cached_runner(self, method_id: str):
        """Create the runner once per method and reuse it across runs."""
        try:
            from .runners import create_runner
        except ImportError:
            from runners import create_runner

        with self._runner_lock:
            runner = self._runner_cache.get(method_id)
            if runner is None:
                runner = create_runner(method_id, device="auto")
                self._runner_cache[method_id] = runner
            return runner

    def _run_analysis_in_process(self, method_id: str, before_path: Path, after_path: Path):
        return self._get_cached_runner(method_id).analyze(before_path, after_path)

    def _run_worker(self, before_path: Path, after_path: Path) -> None:
        try:
            method_id = self._resolve_selected_method_id()
            spec = get_method_spec(method_id)
            # Same env as the GUI → run in-process with a warm, cached runner.
            # Otherwise fall back to the isolated worker subprocess (which
            # reloads every model, so it is worth knowing when that happens).
            if _current_env_name() == spec.env_name:
                try:
                    from .shared_models import is_warm
                except ImportError:
                    from shared_models import is_warm
                if not is_warm():
                    self.after(0, lambda: self.status_var.set(
                        "Models still loading — the first analysis will be slower..."))
                result = self._run_analysis_in_process(method_id, before_path, after_path)
                self.after(0, lambda: self._show_result(result, execution="in-process"))
                return
            # Different env: keep one worker process alive there so models are
            # loaded once instead of on every run.
            worker = self._get_persistent_worker(spec.env_name)
            if worker is not None:
                warm = worker.running
                if not warm:
                    self.after(0, lambda: self.status_var.set(
                        f"Starting analysis worker in '{spec.env_name}' and loading models (one-off)..."))
                payload = worker.analyze(method_id, before_path, after_path)
                if not payload.get("ok", False):
                    raise RuntimeError(payload.get("traceback") or payload.get("error", "Analysis failed"))
                result = _payload_to_result(payload["result"])
                self.after(0, lambda: self._show_result(
                    result, execution=f"worker in '{spec.env_name}'" + ("" if warm else " (first run: models loaded)")))
                return
            result = self._run_analysis_in_conda(self._resolve_selected_method_id(), before_path, after_path)
            self.after(0, lambda: self._show_result(result))
        except Exception as exc:
            error_text = traceback.format_exc()
            self.after(0, lambda exc=exc, error_text=error_text: self._show_error(exc, error_text))

    def _run_analysis_in_conda(self, method_id: str, before_path: Path, after_path: Path):
        spec = get_method_spec(method_id)
        result_file = Path(tempfile.gettempdir()) / "projekt_photo_pairs" / "gui_results" / f"{method_id}_{before_path.stem}_{after_path.stem}_{uuid4().hex}.json"
        result_file.parent.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

        # Prefer running the environment's python directly to avoid 'conda run' activation issues
        env_python = _find_env_python(spec.env_name)
        if env_python:
            command = [
                str(env_python),
                "-m",
                "launcher.worker",
                "--method-id",
                method_id,
                "--before",
                str(before_path),
                "--after",
                str(after_path),
                "--output",
                str(result_file),
            ]
        else:
            conda_exe = _find_conda_exe()
            if conda_exe is None:
                raise RuntimeError("Could not find conda.exe or environment python to launch the worker.")
            
            command = [
                str(conda_exe),
                "run",
                "-n",
                spec.env_name,
                "python",
                "-m",
                "launcher.worker",
                "--method-id",
                method_id,
                "--before",
                str(before_path),
                "--after",
                str(after_path),
                "--output",
                str(result_file),
            ]

        completed = subprocess.run(
            command, 
            cwd=PROJECT_ROOT, 
            capture_output=True, 
            text=True, 
            encoding="utf-8",
            env=env 
        )

        if not result_file.exists():
            raise RuntimeError(
                "The worker did not create a result.\n"
                f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
            )

        payload = json.loads(result_file.read_text(encoding="utf-8"))
        if completed.returncode != 0 or not payload.get("ok", False):
            error_message = payload.get("error") or completed.stderr or completed.stdout or "Unknown worker error"
            raise RuntimeError(error_message)

        return _payload_to_result(payload["result"])

    def _show_result(self, result, execution: str = "subprocess (cold models)") -> None:
        self.status_var.set(f"Done: {result.method_name}  [{execution}]")
        self._set_text(self._format_result(result))
        self._set_panel_text(self.before_text_label, f"File: {result.before_path.name}\nPath: {result.before_path}")
        self._set_panel_text(self.after_text_label, f"File: {result.after_path.name}\nPath: {result.after_path}")
        self._set_preview_image(result.preview_image_path)
        if self.preview_caption_label is not None:
            self.preview_caption_label.configure(text=result.preview_text)
        self._open_results_folder(result)

    def _show_error(self, exc: Exception, error_text: str) -> None:
        self.status_var.set("Analysis error")
        self._set_text(f"Error: {exc}\n\n{error_text}")
        messagebox.showerror("Analysis error", str(exc))

    def _open_results_folder(self, result) -> None:
        folder: Path | None = None
        if result.preview_image_path is not None:
            folder = result.preview_image_path.parent
        elif result.artifacts:
            first_artifact = next(iter(result.artifacts.values()))
            folder = first_artifact.parent

        if folder is None or not folder.exists():
            return

        try:
            os.startfile(folder)
        except Exception:
            try:
                subprocess.Popen(["explorer", str(folder)])
            except Exception:
                pass

    def _set_text(self, text: str) -> None:
        if self.result_text is None:
            return
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)

    def copy_results_text(self) -> None:
        if self.result_text is None:
            return
        text = self.result_text.get("1.0", tk.END).rstrip()
        self.clipboard_clear()
        self.clipboard_append(text)

    def _install_text_copy_support(self, widget: tk.Text | None) -> None:
        if widget is None:
            return

        menu = tk.Menu(widget, tearoff=0)
        menu.add_command(label="Copy selected", command=lambda: self._copy_widget_selection(widget))
        menu.add_command(label="Copy all", command=lambda: self._copy_widget_all(widget))

        def open_menu(event):
            menu.tk_popup(event.x_root, event.y_root)
            return "break"

        widget.bind("<Button-3>", open_menu)
        widget.bind("<Control-c>", lambda _event: self._copy_widget_selection(widget))
        widget.bind("<Control-C>", lambda _event: self._copy_widget_selection(widget))

    def _copy_widget_selection(self, widget: tk.Text) -> str:
        try:
            text = widget.selection_get()
        except tk.TclError:
            text = widget.get("1.0", tk.END).rstrip()
        self.clipboard_clear()
        self.clipboard_append(text)
        return "break"

    def _copy_widget_all(self, widget: tk.Text) -> str:
        text = widget.get("1.0", tk.END).rstrip()
        self.clipboard_clear()
        self.clipboard_append(text)
        return "break"

    def _set_panel_text(self, widget: tk.Text | None, text: str) -> None:
        if widget is None:
            return
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _set_preview_image(self, image_path: Path | None) -> None:
        if self.preview_image_label is None:
            return
        if image_path is None:
            self.preview_image = None
            self.preview_image_label.configure(image="", text="No image to display")
            return

        try:
            self.preview_image = tk.PhotoImage(file=str(image_path))
            self.preview_image_label.configure(image=self.preview_image, text="")
        except Exception:
            self.preview_image = None
            self.preview_image_label.configure(image="", text=f"Failed to open preview:\n{image_path}")

    def _format_result(self, result) -> str:
        method_spec = get_method_spec(result.method_id)
        cleanup_delta = result.metrics.get("cleanup_delta")
        cleanup_score = result.metrics.get("cleanup_score")
        cleanup_block = []
        if cleanup_delta is not None:
            cleanup_block.append(f"Cleanup delta: {cleanup_delta}")
        if cleanup_score is not None:
            cleanup_block.append(f"Cleanup score: {cleanup_score}")

        lines = [
            f"Method: {result.method_name}",
            f"Conda env: {method_spec.env_name}",
            f"Env file: {method_spec.env_file}",
            f"Summary: {result.summary}",
            "",
        ]
        if cleanup_block:
            lines.append("Cleanup score:")
            for item in cleanup_block:
                lines.append(f"- {item}")
            lines.append("")
        lines.append("Metrics:")
        for key, value in result.metrics.items():
            if key in {"cleanup_delta", "cleanup_score"}:
                continue
            lines.append(f"- {key}: {value}")
        if result.preview_image_path is not None:
            lines.extend(["", f"Preview image: {result.preview_image_path}"])
        if result.artifacts:
            lines.extend(["", "Artifacts:"])
            for key, value in result.artifacts.items():
                lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    def _prefs_path(self) -> Path:
        try:
            home = Path.home()
        except Exception:
            home = PROJECT_ROOT
        return home / ".projekt_gui_prefs.json"

    def _load_prefs(self) -> None:
        path = self._prefs_path()
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        folder = data.get("folder")
        method = data.get("method")
        if folder:
            self.folder_var.set(folder)
        if method:
            normalized_method = normalize_method_id(method)
            if normalized_method in METHODS:
                self.method_var.set(METHOD_ID_TO_DISPLAY[normalized_method])

    def _save_prefs(self) -> None:
        path = self._prefs_path()
        data = {"folder": self.folder_var.get() or "", "method": self._resolve_selected_method_id()}
        try:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            # best-effort: ignore write errors
            pass

def main() -> None:
    app = LauncherApp()
    app.mainloop()
