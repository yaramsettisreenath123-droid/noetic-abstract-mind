"""
Noetic Abstract Mind - Native Offline Desktop Application (Tkinter).

Full-level standalone Windows desktop application — zero web browser,
zero HTTP server, zero LLMs, zero external APIs.
"""

import ctypes
import math
import random
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core import NoeticMind


_BG = "#0b1120"
_PANEL = "#111827"
_CARD = "#1e293b"
_BORDER = "#334155"
_FG = "#f1f5f9"
_DIM = "#94a3b8"
_CYAN = "#38bdf8"
_GOLD = "#fbbf24"
_RED = "#f87171"

_DOMAIN_COLORS = {
    "universal_archetype": "#fbbf24",
    "human_anatomy": "#f472b6",
    "neuroscience": "#38bdf8",
    "immunology": "#34d399",
    "cybersecurity": "#a78bfa",
    "english_language": "#60a5fa",
    "human_psychology": "#fb7185",
    "human_communication": "#2dd4bf",
    "human_cognition": "#818cf8",
    "software_architecture": "#c084fc",
    "biology": "#4ade80",
}


class NoeticDesktopApp:
    """Native desktop UI with graph, cognitive status, and conversation panels."""

    def __init__(self, mind: NoeticMind, root: Optional[tk.Tk] = None):
        self.mind = mind
        self.root = root if root is not None else tk.Tk()
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        self.root.resizable(True, True)
        self.root.title(f"Noetic Abstract Mind — {mind.name} (100% Offline Desktop)")
        sw = max(800, self.root.winfo_screenwidth())
        sh = max(600, self.root.winfo_screenheight())
        w = min(1360, max(820, int(sw * 0.90)))
        h = min(820, max(540, int(sh * 0.86)))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(min(840, int(sw * 0.68)), min(520, int(sh * 0.68)))
        self.root.configure(bg=_BG)

        self.node_positions: Dict[str, Tuple[float, float]] = {}
        self.dragging_node: Optional[str] = None
        self.selected_node: Optional[str] = None
        self._busy = False
        self._graph_nodes: List[Any] = []

        self._build_menu()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._refresh_all)
        self._append_chat(
            "Noetic Mind",
            "Welcome. Ask a question, teach me a fact, or click a graph node to inspect it. "
            "Your local profile and conversation context stay on this device.",
        )


    def _build_menu(self) -> None:
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Ingest Local File...", command=self._ingest_file_dialog)
        file_menu.add_command(label="Ingest Local Folder...", command=self._ingest_folder_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="Save & Consolidate Memory", command=self._consolidate_memory)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        mind_menu = tk.Menu(menubar, tearoff=0)
        mind_menu.add_command(label="Pipeline Status", command=self._show_pipeline_status)
        mind_menu.add_command(label="Re-layout Brain Graph", command=self._relayout_graph)
        menubar.add_cascade(label="Mind", menu=mind_menu)

        self.root.config(menu=menubar)

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg=_PANEL, height=48, highlightthickness=1, highlightbackground=_BORDER)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            header, text="NOETIC ABSTRACT MIND", font=("Segoe UI", 14, "bold"),
            fg=_CYAN, bg=_PANEL
        ).pack(side=tk.LEFT, padx=(14, 8), pady=10)
        tk.Label(header, text="// Offline neuro-symbolic mind", font=("Segoe UI", 10), fg=_DIM, bg=_PANEL).pack(side=tk.LEFT)
        self.stats_var = tk.StringVar(value="CONCEPTS: -- | SYNAPSES: -- | DOMAINS: -- | EPISODES: --")
        tk.Label(header, textvariable=self.stats_var, font=("Consolas", 10, "bold"), fg="#34d399", bg=_PANEL).pack(side=tk.RIGHT, padx=12)
        self.search_var = tk.StringVar()
        self.search_entry = tk.Entry(
            header, textvariable=self.search_var, width=18, bg=_CARD, fg=_FG,
            insertbackground=_FG, relief=tk.FLAT, font=("Segoe UI", 11),
        )
        self.search_entry.pack(side=tk.RIGHT, padx=(4, 8), pady=7)
        self.search_entry.insert(0, "Search concepts…")
        self.search_entry.bind("<FocusIn>", self._clear_search_hint)
        self.search_entry.bind("<Return>", self._search_node)
        tk.Button(
            header, text="Search", command=self._search_node, bg=_CARD, fg=_CYAN,
            font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=10, cursor="hand2"
        ).pack(side=tk.RIGHT, padx=4, pady=5)
        main = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=_BG, sashwidth=4, sashrelief=tk.FLAT)
        main.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        left = tk.Frame(main, bg=_PANEL, width=230, highlightthickness=1, highlightbackground=_BORDER)
        main.add(left, minsize=195)
        tk.Label(left, text="METACOGNITIVE TELEMETRY", font=("Segoe UI", 10, "bold"), fg=_DIM, bg=_PANEL).pack(anchor="w", padx=10, pady=(10, 4))
        dials = tk.Frame(left, bg=_PANEL)
        dials.pack(fill=tk.X, padx=8)
        self.load_var = tk.StringVar(value="0.00")
        self.entropy_var = tk.StringVar(value="0.00")
        self.diss_var = tk.StringVar(value="0.00")
        for label, value, color in (("LOAD", self.load_var, _CYAN), ("ENTROPY", self.entropy_var, _GOLD), ("DISSONANCE", self.diss_var, _RED)):
            box = tk.Frame(dials, bg=_CARD, highlightthickness=1, highlightbackground=_BORDER)
            box.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
            tk.Label(box, textvariable=value, font=("Consolas", 14, "bold"), fg=color, bg=_CARD).pack(pady=(5, 0))
            tk.Label(box, text=label, font=("Segoe UI", 9, "bold"), fg=_DIM, bg=_CARD).pack(pady=(0, 5))
        tk.Label(left, text="DOMINANT THOUGHT", font=("Segoe UI", 10, "bold"), fg=_DIM, bg=_PANEL).pack(anchor="w", padx=10, pady=(12, 3))
        self.dom_var = tk.StringVar(value="Resting")
        tk.Label(left, textvariable=self.dom_var, font=("Segoe UI", 10), fg=_FG, bg=_PANEL, wraplength=235, justify="left").pack(anchor="w", padx=10)
        tk.Label(left, text="WORKING MEMORY", font=("Segoe UI", 10, "bold"), fg=_DIM, bg=_PANEL).pack(anchor="w", padx=10, pady=(12, 4))
        self.wm_list = tk.Listbox(left, bg=_CARD, fg=_CYAN, font=("Segoe UI", 10), height=6, bd=0, highlightthickness=1, highlightbackground=_BORDER)
        self.wm_list.pack(fill=tk.X, padx=10)
        tk.Label(left, text="RECENT STATE SHIFTS", font=("Segoe UI", 10, "bold"), fg=_DIM, bg=_PANEL).pack(anchor="w", padx=10, pady=(12, 4))
        self.events_box = scrolledtext.ScrolledText(left, bg=_CARD, fg=_DIM, font=("Consolas", 10), height=10, bd=0, state=tk.DISABLED, wrap=tk.WORD)
        self.events_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        center = tk.Frame(main, bg=_BG)
        main.add(center, minsize=340)
        self.canvas = tk.Canvas(center, bg="#070b14", highlightthickness=1, highlightbackground=_BORDER)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Configure>", lambda _e: self._draw_graph())
        self.inspector_var = tk.StringVar(value="Click a graph node to inspect its concept and links.")
        tk.Label(center, textvariable=self.inspector_var, font=("Segoe UI", 10), fg=_FG, bg=_CARD, anchor="w", justify="left", wraplength=560, padx=10, pady=6).pack(fill=tk.X, pady=(4, 0))

        right = tk.Frame(main, bg=_PANEL, width=360, highlightthickness=1, highlightbackground=_BORDER)
        main.add(right, minsize=290)
        tk.Label(right, text="CONVERSATION", font=("Segoe UI", 10, "bold"), fg="#34d399", bg=_PANEL).pack(anchor="w", padx=10, pady=(10, 4))
        self.chat_output = scrolledtext.ScrolledText(
            right, height=8, bg="#0b1220", fg=_FG, insertbackground=_FG,
            font=("Segoe UI", 11), wrap=tk.WORD, bd=0, padx=10, pady=8,
        )
        self.chat_output.pack(fill=tk.BOTH, expand=True)
        self.chat_output.tag_configure("user", foreground=_CYAN, font=("Segoe UI", 11, "bold"))
        self.chat_output.tag_configure("ai", foreground=_GOLD, font=("Segoe UI", 11, "bold"))
        self.chat_output.configure(state=tk.DISABLED)
        input_row = tk.Frame(right, bg=_PANEL)
        input_row.pack(fill=tk.X, pady=(5, 0))
        self.chat_entry = tk.Entry(
            input_row, bg=_CARD, fg=_FG, insertbackground=_FG,
            relief=tk.FLAT, font=("Segoe UI", 11),
        )
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7, padx=(0, 6))
        self.chat_entry.bind("<Return>", self._on_send)
        self.voice_enabled = True
        self._listening = False
        self.tts_btn = tk.Button(
            input_row, text="🔊 On", command=self._toggle_voice, bg=_CARD, fg="#34d399",
            font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
        )
        self.tts_btn.pack(side=tk.RIGHT, padx=(4, 0))
        self.mic_btn = tk.Button(
            input_row, text="🎤 Mic", command=self._on_mic, bg=_CARD, fg=_GOLD,
            font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2",
        )
        self.mic_btn.pack(side=tk.RIGHT, padx=(4, 0))
        tk.Button(
            input_row, text="Send", command=self._on_send, bg=_CARD, fg=_CYAN,
            font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=14, pady=4, cursor="hand2",
        ).pack(side=tk.RIGHT)
        self.status_var = tk.StringVar(value="Click a node to inspect it")

    def _clear_search_hint(self, _event=None) -> None:
        if self.search_var.get() == "Search concepts…":
            self.search_var.set("")

    def _append_chat(
        self,
        speaker: str,
        text: str,
        conf_badge: Optional[str] = None,
        trace_lines: Optional[List[str]] = None,
    ) -> None:
        self.chat_output.configure(state=tk.NORMAL)
        tag = "user" if speaker == "You" else "ai"
        self.chat_output.insert(tk.END, f"{speaker}:\n", tag)
        self.chat_output.insert(tk.END, f"{text.strip()}\n")
        if speaker == "Noetic" and (conf_badge or trace_lines):
            idx = getattr(self, "_trace_counter", 0) + 1
            self._trace_counter = idx
            pill_tag = f"trace_pill_{idx}"
            body_tag = f"trace_body_{idx}"
            conf_part = f"⚡ {conf_badge} Confidence • " if conf_badge else "⚡ "
            self.chat_output.insert(tk.END, f"{conf_part}View Reasoning ▾\n", pill_tag)
            self.chat_output.tag_configure(pill_tag, foreground=_DIM, font=("Segoe UI", 9, "bold"))
            trace_block = "\n".join(f"  • {ln}" for ln in (trace_lines or [])) + "\n"
            self.chat_output.insert(tk.END, trace_block, body_tag)
            self.chat_output.tag_configure(body_tag, foreground=_DIM, font=("Segoe UI", 9), elide=True)

            def _toggle(_evt=None, b_tag=body_tag):
                self.chat_output.configure(state=tk.NORMAL)
                cur = bool(self.chat_output.tag_cget(b_tag, "elide"))
                self.chat_output.tag_configure(b_tag, elide=not cur)
                self.chat_output.configure(state=tk.DISABLED)

            self.chat_output.tag_bind(pill_tag, "<Button-1>", _toggle)
        self.chat_output.insert(tk.END, "\n")
        self.chat_output.see(tk.END)
        self.chat_output.configure(state=tk.DISABLED)

    def _toggle_voice(self) -> None:
        from .voice_io import stop_speaking
        self.voice_enabled = not getattr(self, "voice_enabled", True)
        if self.voice_enabled:
            self.tts_btn.configure(text="🔊 On", fg="#34d399")
            self.status_var.set("Speaker voice enabled (Windows System.Speech).")
        else:
            stop_speaking()
            self.tts_btn.configure(text="🔇 Off", fg=_DIM)
            self.status_var.set("Speaker voice muted.")

    def _on_mic(self) -> None:
        if self._busy or getattr(self, "_listening", False):
            return
        from .voice_io import listen_once
        self._listening = True
        self.mic_btn.configure(text="Listening…", fg=_RED)
        self.status_var.set("Listening on microphone… speak now.")

        def _worker() -> None:
            spoken, err = listen_once(timeout_sec=8)

            def _done() -> None:
                self._listening = False
                self.mic_btn.configure(text="🎤 Mic", fg=_GOLD)
                if err:
                    self.status_var.set(f"Mic: {err[:80]}")
                elif spoken:
                    self.status_var.set(f"Heard: {spoken[:60]}")
                    self._send_text(spoken)
                else:
                    self.status_var.set("No speech detected — try speaking again.")

            self.root.after(0, _done)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_send(self, _event=None) -> None:
        message = self.chat_entry.get().strip()
        if not message or self._busy:
            return
        self.chat_entry.delete(0, tk.END)
        self._send_text(message)

    def _search_node(self, _event=None) -> None:
        query = self.search_var.get().strip().lower()
        if not query or query == "search concepts…":
            return
        candidates = [
            node for node in self.mind.memory.lattice.all_nodes()
            if query in node.label.lower() or query in node.id.lower()
        ]
        if not candidates:
            self.status_var.set(f"No concept found for ‘{query}’.")
            return
        candidates.sort(key=lambda node: (node.label.lower() != query, -node.activation, -node.access_count))
        node = candidates[0]
        if node.id not in {item.id for item in self._graph_nodes}:
            self._graph_nodes = self._graph_nodes[:84] + [node]
            self.node_positions[node.id] = (0.5, 0.5)
        self.selected_node = node.id
        links = len(self.mind.memory.lattice.out_edges.get(node.id, ()))
        detail = f"[{node.domain}] {node.label} ({node.abstraction_level.name}) | {links} outgoing links"
        self.status_var.set(detail)
        self.inspector_var.set(detail)
        self._draw_graph()

    def _init_graph_positions(self) -> None:
        rng = random.Random(42)
        self._graph_nodes = self._visible_nodes()
        # Store normalized coordinates for only the nodes actually drawn.
        for n in self._graph_nodes:
            if n.id not in self.node_positions:
                angle = rng.uniform(0, 2 * math.pi)
                rad = math.sqrt(rng.random()) * 0.43
                self.node_positions[n.id] = (0.5 + rad * math.cos(angle), 0.5 + rad * math.sin(angle))

    def _relayout_graph(self) -> None:
        self.node_positions.clear()
        self._init_graph_positions()
        self._draw_graph()

    def _visible_nodes(self) -> List[Any]:
        nodes = self.mind.memory.lattice.all_nodes()
        if len(nodes) <= 85:
            return nodes
        # Prioritize active, working-memory, and core non-sem nodes
        wm = set(self.mind.memory.working_memory)
        prioritized = sorted(
            nodes,
            key=lambda n: (n.id in wm, n.activation, not n.id.startswith("sem_"), n.access_count),
            reverse=True,
        )
        return prioritized[:85]

    def _draw_graph(self) -> None:
        self.canvas.delete("all")
        w = max(400, self.canvas.winfo_width())
        h = max(350, self.canvas.winfo_height())
        vis_nodes = self._graph_nodes or self._visible_nodes()
        vis_ids = {n.id for n in vis_nodes}
        wm_set = set(self.mind.memory.working_memory)

        # Draw edges
        drawn_edges = 0
        for source in vis_ids:
            for edge in self.mind.memory.lattice.out_edges.get(source, ()):
                if edge.target in vis_ids:
                    nx1, ny1 = self.node_positions.get(edge.source, (0.5, 0.5))
                    nx2, ny2 = self.node_positions.get(edge.target, (0.5, 0.5))
                    x1, y1 = nx1 * w, ny1 * h
                    x2, y2 = nx2 * w, ny2 * h
                    col = _RED if edge.relation in ("inhibits", "contradicts") else "#334155"
                    self.canvas.create_line(x1, y1, x2, y2, fill=col, width=1)
                    drawn_edges += 1
                    if drawn_edges >= 500:
                        break
            if drawn_edges >= 500:
                break

        # Draw nodes
        for n in vis_nodes:
            nx, ny = self.node_positions.get(n.id, (0.5, 0.5))
            x, y = nx * w, ny * h
            is_wm = n.id in wm_set
            is_sel = n.id == self.selected_node
            r = 9 if is_sel else (7 if (is_wm or n.activation > 0.3) else 5)
            col = _DOMAIN_COLORS.get(n.domain, "#64748b")
            outline = _CYAN if is_sel else (_GOLD if is_wm else "#0f172a")
            ow = 2 if (is_sel or is_wm) else 1
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=col, outline=outline, width=ow, tags=("node", n.id))
            if is_wm or is_sel or n.abstraction_level.name == "ARCHETYPE":
                short_lbl = n.label[:24] + ("…" if len(n.label) > 24 else "")
                self.canvas.create_text(x, y - r - 8, text=short_lbl, fill=_FG, font=("Segoe UI", 7), tags=("label", n.id))

    def _find_node_at(self, x: float, y: float) -> Optional[str]:
        w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        for n in self._graph_nodes or self._visible_nodes():
            px, py = self.node_positions.get(n.id, (0.5, 0.5))
            nx, ny = px * w, py * h
            if (nx - x) ** 2 + (ny - y) ** 2 <= 144:
                return n.id
        return None

    def _on_canvas_click(self, event: tk.Event) -> None:
        nid = self._find_node_at(event.x, event.y)
        if nid:
            self.dragging_node = nid
            self.selected_node = nid
            node = self.mind.memory.lattice.nodes.get(nid)
            if node:
                out_edges = self.mind.memory.lattice.out_edges.get(nid, [])
                rels = ", ".join(f"{e.relation} → {self.mind.memory.lattice.nodes[e.target].label}" for e in out_edges[:3] if e.target in self.mind.memory.lattice.nodes) or "no outgoing links"
                detail = f"[{node.domain}] {node.label} ({node.abstraction_level.name}) | Links: {rels}"
                self.status_var.set(detail)
                self.inspector_var.set(detail)
            self._draw_graph()

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.dragging_node:
            w, h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
            self.node_positions[self.dragging_node] = (event.x / w, event.y / h)
            self._draw_graph()

    def _on_canvas_release(self, _event: tk.Event) -> None:
        self.dragging_node = None

    def _refresh_all(self) -> None:
        meta = self.mind.introspect()
        lattice = self.mind.memory.lattice
        self.stats_var.set(
            f"CONCEPTS: {meta['total_concepts']}  |  SYNAPSES: {meta['total_synapses']}  |  "
            f"DOMAINS: {len(lattice.domains)}  |  EPISODES: {meta['total_episodes']}"
        )
        self.load_var.set(f"{meta['cognitive_load']:.2f}")
        self.entropy_var.set(f"{meta['internal_entropy']:.2f}")
        self.diss_var.set(f"{meta['dissonance_level']:.2f}")
        self.dom_var.set(meta.get("dominant_thought") or "Resting")
        self.wm_list.delete(0, tk.END)
        for cid in meta.get("working_memory", []):
            node = lattice.nodes.get(cid)
            self.wm_list.insert(tk.END, f"• {node.label if node else cid}")
        self.events_box.configure(state=tk.NORMAL)
        self.events_box.delete("1.0", tk.END)
        for event in reversed(meta.get("recent_internal_changes", [])[-10:]):
            self.events_box.insert(tk.END, f"[{event['type']}]\n{event['description']}\n\n")
        self.events_box.configure(state=tk.DISABLED)
        self._init_graph_positions()
        self._draw_graph()

    def _send_text(self, msg: str) -> None:
        if self._busy:
            return
        self._busy = True
        self._append_chat("You", msg)
        self.status_var.set("Processing local data…")

        def _worker():
            try:
                reply = self.mind.converse(msg)
            except Exception as e:
                reply = f"Error processing thought: {e}"
            self.root.after(0, lambda: self._finish_turn(reply))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_turn(self, reply: str) -> None:
        from ..language.verbalizer import NaturalVerbalizer
        from .voice_io import speak_async
        clean_text, conf_badge, trace_lines = NaturalVerbalizer.split_reply_and_metadata(reply, self.mind)
        self._append_chat("Noetic", clean_text, conf_badge=conf_badge, trace_lines=trace_lines)
        if getattr(self, "voice_enabled", False):
            speak_async(clean_text)
        self._refresh_all()
        self._busy = False
        self.status_var.set("Click a node to inspect it")

    def _ingest_file_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Local Data or Python File",
            filetypes=[("Supported Files", "*.txt *.md *.csv *.json *.jsonl *.py"), ("All Files", "*.*")],
        )
        if path:
            self._send_text(f"read file: {path}")

    def _ingest_folder_dialog(self) -> None:
        folder = filedialog.askdirectory(title="Select Local Data Folder")
        if folder:
            self._send_text(f"scan folder: {folder}")

    def _consolidate_memory(self) -> None:
        res = self.mind.rest_and_consolidate()
        self._refresh_all()
        messagebox.showinfo("Memory Consolidated", f"Synaptic consolidation complete.\n{res}")

    def _show_pipeline_status(self) -> None:
        st = self.mind.get_pipeline_status()
        s1 = st["stages"]["1_input_and_understanding"]
        s2 = st["stages"]["2_memory_lattice"]
        s3 = st["stages"]["3_reasoning_and_abstraction"]
        msg = (
            f"Offline Mode: {st['offline_mode']}\n"
            f"Concepts: {s2['concepts']} | Synapses: {s2['synapses']} | Domains: {s2['domains']}\n"
            f"Cached Dialogue Turns: {s1['dialogue_turns_cached']}\n"
            f"Neural Vectors: {s3['neuro_symbolic_vectors']} | Feedback Updates: {s3['neuro_symbolic_feedback_updates']}\n"
            f"FOL Universal Rules: {s3['fol_universal_rules']}"
        )
        messagebox.showinfo("Noetic Core Pipeline Status", msg)

    def _on_close(self) -> None:
        from .voice_io import stop_speaking
        stop_speaking()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def launch_desktop_app(
    mind: Optional[NoeticMind] = None,
    mind_factory: Optional[Callable[[], NoeticMind]] = None,
) -> None:
    """Show the window immediately, then initialize the knowledge core in a worker."""
    if mind is not None:
        NoeticDesktopApp(mind).run()
        return

    root = tk.Tk()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root.title("Noetic Mind · Starting")
    sw = max(800, root.winfo_screenwidth())
    sh = max(600, root.winfo_screenheight())
    root.geometry(f"520x190+{max(0, (sw - 520) // 2)}+{max(0, (sh - 190) // 2)}")
    root.resizable(False, False)
    root.configure(bg=_BG)
    splash = tk.Frame(root, bg=_PANEL, padx=28, pady=24)
    splash.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
    tk.Label(splash, text="NOETIC MIND", font=("Segoe UI", 16, "bold"), fg=_CYAN, bg=_PANEL).pack(anchor="w")
    status = tk.StringVar(value="Loading local knowledge and preparing the graph…")
    tk.Label(splash, textvariable=status, font=("Segoe UI", 10), fg=_DIM, bg=_PANEL).pack(anchor="w", pady=(12, 8))
    tk.Label(splash, text="The graph window will open as soon as startup finishes.", font=("Segoe UI", 9), fg=_DIM, bg=_PANEL).pack(anchor="w")
    factory = mind_factory or (lambda: NoeticMind.create_preloaded(name="Noetic-Core-v1"))

    def finish_startup(loaded_mind: Optional[NoeticMind], error: Optional[Exception]) -> None:
        try:
            if not root.winfo_exists():
                return
            splash.destroy()
            if error is not None:
                root.title("Noetic Mind · Startup Error")
                panel = tk.Frame(root, bg=_PANEL, padx=24, pady=22)
                panel.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
                tk.Label(panel, text="Noetic Mind could not finish loading.", fg=_RED, bg=_PANEL, font=("Segoe UI", 11, "bold")).pack(anchor="w")
                tk.Label(panel, text=str(error), fg=_DIM, bg=_PANEL, wraplength=450, justify="left").pack(anchor="w", pady=10)
                tk.Button(panel, text="Close", command=root.destroy).pack(anchor="e")
                return
            app = NoeticDesktopApp(loaded_mind, root=root)
            root._noetic_app = app
        except tk.TclError:
            return

    def load_core() -> None:
        try:
            loaded_mind = factory()
            root.after(0, lambda: finish_startup(loaded_mind, None))
        except Exception as exc:
            try:
                root.after(0, lambda error=exc: finish_startup(None, error))
            except tk.TclError:
                pass

    root.after(50, lambda: threading.Thread(target=load_core, name="noetic-core-startup", daemon=True).start())
    root.mainloop()
