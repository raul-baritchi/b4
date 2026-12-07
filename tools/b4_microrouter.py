#!/usr/bin/env python3
"""
B4 | Zero-Backprop 3-Factor Hebbian MicroRouter (Symbiotic B4 <-> Ollama MoE)
==============================================================================
Author: Raoul Baritzki (b04.ro) | Collaboration: Antigravity / Gemini

Couples a 1000 Hz pure-integer B4 spiking brain (System I + sensory probe)
to an asynchronous pool of small Ollama experts running locally or on a LAN
companion machine (e.g., `http://192.168.1.235:11434`).

Two key biological principles (ZERO backpropagation on the router):
  1. Pure-Integer Q8 Three-Factor Hebbian Routing:
       W[state][expert] in [16..240] updated strictly from B4's own intrinsic
       reward signal delta_VTA (System II resolutions, VTA learning-progress
       above EMA baseline, Shannon entropy criticality [35%..65%], overload
       relief, minus metabolic cost for external LAN calls).
     Experts:
       - E0 (B4_AUTONOMOUS): 0 ms, 0 LAN cost — lets B4 self-regulate
       - E1 (FAST_REFLEX)  : tiny fast model (default: qwen2.5:0.5b)
       - E2 (DELIBERATIVE) : deeper small model (default: qwen2.5:1.5b)
     As B4 internalizes patterns into its own synapses/engrams, E0 naturally
     outcompetes external calls!
  2. Bilateral Symbiotic Grounding (Embodied In-Context Memory):
     - B4 learns physically from Ollama's top-down actions (synaptic LTP &
       intrinsic theta[i] engrams + sleep consolidation).
     - Ollama adapts to B4's physical environment WITHOUT weight fine-tuning
       by receiving a rolling episodic memory of the last 5 real sensory-motor
       outcomes (State -> Action -> B4 delta_VTA & Shannon entropy shift).

Modes:
  - Live IPC mode (default): watches `b4_status.json` or `b4_v2_status.json`
    and optionally writes safe top-down commands (`--live`) to `b4_cmd.txt` /
    `b4_v2_cmd.txt` without ever disturbing biological sleep.
  - Built-in `--sim` mode: lets anyone with Ollama test the 3-factor router
    and episodic grounding immediately with zero webcam/hardware required.

Zero external dependencies (Python 3 standard library only).
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STATES = [
    "SLEEPING",
    "SYS2_CONFLICT_PARVO",
    "SYS2_CONFLICT_KONIO",
    "VTA_SURPRISE_BURST",
    "HIGH_ENTROPY_WHAT",
    "CA3_SATURATING",
    "LOW_ACTIVITY_IDLE",
    "CALM_CRITICAL",
]

EXPERTS = [
    {"id": 0, "name": "B4_AUTONOMOUS", "model": None,           "cost_q8": 0},
    {"id": 1, "name": "FAST_REFLEX",   "model": "qwen2.5:0.5b", "cost_q8": 2},
    {"id": 2, "name": "DELIBERATIVE",  "model": "qwen2.5:1.5b", "cost_q8": 5},
]

ALLOWED_VERBS = {"NONE", "BANNER", "BABBLE", "SURPRISE"}
ALLOWED_SYLLABLES = {"BA", "MA", "DA", "GA"}


def http_json(url: str, payload: dict | None = None, timeout: float = 15.0) -> dict:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def ollama_list_models(host: str, timeout: float = 5.0) -> list[str]:
    res = http_json(f"http://{host}/api/tags", None, timeout=timeout)
    return [m.get("name", "") for m in res.get("models", [])]


def ollama_pull_model(host: str, model: str) -> None:
    print(f"[OLLAMA] Pulling '{model}' on {host} (this may take 1-3 min)...", flush=True)
    req = urllib.request.Request(
        f"http://{host}/api/pull",
        data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_pct = -1
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            try:
                obj = json.loads(line.decode("utf-8", errors="replace"))
            except Exception:
                continue
            status = obj.get("status", "")
            tot = obj.get("total", 0) or 0
            comp = obj.get("completed", 0) or 0
            if tot > 0:
                pct = int((comp * 100) / tot)
                if pct >= last_pct + 10 or pct == 100:
                    last_pct = pct
                    print(f"  [{model}] {status}: {pct}%", flush=True)
            elif status:
                print(f"  [{model}] {status}", flush=True)
    print(f"[OLLAMA] Ready: {model}", flush=True)


def ollama_ask(host: str, model: str, prompt: str, max_tokens: int = 56, timeout: float = 25.0) -> tuple[str, float]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.3,
        },
    }
    res = http_json(f"http://{host}/api/generate", payload, timeout=timeout)
    dt = time.perf_counter() - t0
    return res.get("response", "").strip(), dt


def classify_b4_state(st: dict, prev_st: dict | None) -> str:
    if st.get("is_sleeping", False):
        return "SLEEPING"
    regime = st.get("regime", "SYS1_FAST")
    gate = st.get("gate", "ALL")
    if regime == "SYS2_SERIAL":
        return "SYS2_CONFLICT_KONIO" if gate == "KONIO" else "SYS2_CONFLICT_PARVO"
    if prev_st is not None:
        d_lp = int(st.get("vta_lp_bursts", 0)) - int(prev_st.get("vta_lp_bursts", 0))
        if d_lp >= 1500:
            return "VTA_SURPRISE_BURST"
    h = st.get("h_act_pct", {})
    h_what = int(h.get("what", 50))
    h_ca3 = int(h.get("ca3", 50))
    ovl = int(st.get("overload_q8", 0))
    if ovl >= 165 or h_ca3 >= 88:
        return "CA3_SATURATING"
    if h_what >= 78:
        return "HIGH_ENTROPY_WHAT"
    if h_what <= 15:
        return "LOW_ACTIVITY_IDLE"
    return "CALM_CRITICAL"


def compute_vta_reward_q8(
    st_before: dict,
    st_after: dict,
    expert_cost_q8: int,
    lp_ema: float,
) -> tuple[int, str, float]:
    """Pure-integer biological 3-factor reward signal (delta_VTA) from B4 dynamics."""
    r = 0
    reasons = []

    d_res = int(st_after.get("sys2_resolutions", 0)) - int(st_before.get("sys2_resolutions", 0))
    if d_res > 0:
        r += 16
        reasons.append(f"Res+{d_res}")

    d_lp = max(0, int(st_after.get("vta_lp_bursts", 0)) - int(st_before.get("vta_lp_bursts", 0)))
    new_ema = d_lp if lp_ema <= 0.0 else (0.75 * lp_ema + 0.25 * d_lp)
    if lp_ema > 0.0:
        rel_lp = int(((d_lp - lp_ema) * 10) / max(10.0, lp_ema))
        if rel_lp >= 2:
            bonus = min(10, rel_lp * 2)
            r += bonus
            reasons.append(f"LP+{d_lp}(>{int(lp_ema)})")
        elif rel_lp <= -3:
            r -= 4
            reasons.append(f"LP{d_lp}(<{int(lp_ema)})")

    hb = int(st_before.get("h_act_pct", {}).get("what", 50))
    ha = int(st_after.get("h_act_pct", {}).get("what", 50))
    dist_b = abs(hb - 50)
    dist_a = abs(ha - 50)
    if 35 <= ha <= 65:
        r += 8
        reasons.append(f"CritH={ha}%")
    elif dist_a < dist_b:
        r += 5
        reasons.append(f"H:{hb}->{ha}%")
    elif ha >= 88 or ha <= 8:
        r -= 8
        reasons.append(f"SatH={ha}%")

    ovl_b = int(st_before.get("overload_q8", 0))
    ovl_a = int(st_after.get("overload_q8", 0))
    d_ovl = ovl_a - ovl_b
    if d_ovl >= 12:
        r -= 8
        reasons.append(f"Ovl+{d_ovl}")
    elif d_ovl <= -8:
        r += 8
        reasons.append(f"Ovl{d_ovl}")
    elif ovl_a >= 240 and ha >= 80:
        r -= 4
        reasons.append(f"HiStress({ovl_a})")

    r -= expert_cost_q8
    if expert_cost_q8 > 0:
        reasons.append(f"Cost-{expert_cost_q8}")

    return max(-24, min(24, r)), (",".join(reasons) if reasons else "steady"), new_ema


class ThreeFactorRouter:
    """Pure-integer Q8 3-factor Hebbian router + rolling episodic memory (ZERO backprop)."""

    def __init__(self, state_dir: Path, max_episodes: int = 5):
        self.weights_path = state_dir / "microrouter_weights.json"
        self.episodic_path = state_dir / "microrouter_episodes.json"
        self.max_episodes = max_episodes
        self.episodes: list[dict] = []
        self.w: dict[str, list[int]] = {
            "SLEEPING":            [210,  24,  16],
            "SYS2_CONFLICT_PARVO": [ 80, 125, 115],
            "SYS2_CONFLICT_KONIO": [ 80, 125, 115],
            "VTA_SURPRISE_BURST":  [ 95, 120, 110],
            "HIGH_ENTROPY_WHAT":   [ 90, 115, 110],
            "CA3_SATURATING":      [110,  95, 105],
            "LOW_ACTIVITY_IDLE":   [120, 100,  70],
            "CALM_CRITICAL":       [175,  65,  45],
        }
        self.load()

    def load(self) -> None:
        if self.weights_path.exists():
            try:
                data = json.loads(self.weights_path.read_text(encoding="utf-8"))
                for s in STATES:
                    if s in data and len(data[s]) == len(EXPERTS):
                        self.w[s] = [max(16, min(240, int(v))) for v in data[s]]
            except Exception:
                pass
        if self.episodic_path.exists():
            try:
                eps = json.loads(self.episodic_path.read_text(encoding="utf-8"))
                if isinstance(eps, list):
                    self.episodes = eps[-self.max_episodes :]
            except Exception:
                pass

    def save(self) -> None:
        try:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            self.weights_path.write_text(json.dumps(self.w, indent=2), encoding="utf-8")
            self.episodic_path.write_text(json.dumps(self.episodes[-self.max_episodes :], indent=2), encoding="utf-8")
        except Exception:
            pass

    def record_episode(self, state: str, expert_name: str, cmd: str, delta_vta: int, reason: str, h_after: int) -> None:
        self.episodes.append({
            "state": state,
            "expert": expert_name,
            "cmd": cmd or "NONE",
            "dVTA": delta_vta,
            "h_what": h_after,
            "outcome": reason,
        })
        self.episodes = self.episodes[-self.max_episodes :]
        self.save()

    def format_episodic_context(self) -> str:
        if not self.episodes:
            return "(no prior episodes yet)"
        lines = []
        for ep in self.episodes[-self.max_episodes :]:
            lines.append(
                f"- {ep['state']} -> {ep['expert']} cmd={ep['cmd']} => dVTA={ep['dVTA']:+d}, H_what={ep['h_what']}% ({ep['outcome']})"
            )
        return "\n".join(lines)

    def select_expert(self, state: str, explore_pct: int = 20) -> int:
        if state == "SLEEPING":
            return 0
        row = self.w[state]
        if random.randint(0, 99) < explore_pct:
            tot = sum(row)
            r = random.randint(0, tot - 1)
            acc = 0
            for idx, val in enumerate(row):
                acc += val
                if r < acc:
                    return idx
        best_i = 0
        best_v = -1
        for idx, val in enumerate(row):
            if val > best_v:
                best_v = val
                best_i = idx
        return best_i

    def update_three_factor(self, state: str, expert_id: int, delta_vta_q8: int) -> tuple[int, int]:
        old_w = self.w[state][expert_id]
        new_w = max(16, min(240, old_w + delta_vta_q8))
        self.w[state][expert_id] = new_w
        if delta_vta_q8 > 4:
            for j in range(len(EXPERTS)):
                if j != expert_id:
                    self.w[state][j] = max(16, self.w[state][j] - 2)
        self.save()
        return old_w, new_w


def build_prompt(state: str, st: dict, expert_name: str, episodic_ctx: str) -> str:
    h = st.get("h_act_pct", {})
    summary = (
        f"State={state}, Regime={st.get('regime')}, Gate={st.get('gate')}, "
        f"WM0={st.get('wm0_active')}, WM1={st.get('wm1_active')}, "
        f"H_ret={h.get('retina')}%, H_v2={h.get('v2')}%, H_what={h.get('what')}%, "
        f"H_ca3={h.get('ca3')}%, H_wern={h.get('wern')}%, Overload={st.get('overload_q8')}/255."
    )
    if expert_name == "FAST_REFLEX":
        return (
            "You are a fast thalamic advisor for the B4 embodied spiking brain.\n"
            f"Recent physical outcomes:\n{episodic_ctx}\n"
            f"Current telemetry: {summary}\n"
            "Goal: keep H_what in 35-65% and resolve conflicts. Prefer actions that yielded positive dVTA.\n"
            "Reply with ONE line ONLY: <CMD> | <max 6 words>\n"
            "Valid <CMD>: NONE, BABBLE BA, BABBLE MA, BABBLE DA, BABBLE GA, SURPRISE\n"
            "Response:"
        )
    return (
        "You are a deliberative System-II advisor for the B4 embodied spiking brain.\n"
        f"Recent physical outcomes (embodied memory):\n{episodic_ctx}\n"
        f"Current telemetry: {summary}\n"
        "Goal: stabilize H_what near 45-55%, reduce Overload, and choose an action grounded in recent dVTA outcomes.\n"
        "Reply with ONE line ONLY: <CMD> | <concise diagnosis, max 10 words>\n"
        "Valid <CMD>: NONE, BABBLE BA, BABBLE MA, BABBLE DA, BABBLE GA, SURPRISE\n"
        "Response:"
    )


def parse_safe_command(reply: str) -> tuple[str | None, str]:
    lines = [ln.strip() for ln in (reply or "").splitlines() if ln.strip()]
    chosen = ""
    for ln in lines:
        up = ln.upper()
        if up.startswith("CMD |") or up.startswith("<CMD>") or up.startswith("FORMAT:") or up.startswith("RESPONSE:"):
            continue
        chosen = ln
        break
    if not chosen and lines:
        chosen = lines[-1]
    parts = [p.strip() for p in chosen.split("|", 1)]
    cmd_raw = parts[0].upper() if parts else "NONE"
    note = parts[1][:52] if len(parts) > 1 else chosen[:52]
    tokens = cmd_raw.split()
    if not tokens:
        return None, note
    verb = tokens[0]
    if verb == "NONE" or verb not in ALLOWED_VERBS:
        return None, note
    if verb == "BABBLE":
        syl = tokens[1] if len(tokens) > 1 and tokens[1] in ALLOWED_SYLLABLES else "BA"
        return f"BABBLE {syl}", note
    if verb == "SURPRISE":
        return "SURPRISE", note
    return None, note


class SimulatedB4Probe:
    """Self-contained B4 telemetry simulator for hardware-free testing (`--sim`)."""

    def __init__(self):
        self.tick = 10000
        self.h_what = 84
        self.h_ca3 = 78
        self.ovl = 185
        self.lp = 1000
        self.res = 0
        self.regime = "SYS2_SERIAL"
        self.gate = "PARVO"

    def snapshot(self) -> dict:
        return {
            "version": "B4_SIM",
            "tick": self.tick,
            "regime": self.regime,
            "gate": self.gate,
            "wm0_active": 88,
            "wm1_active": 74,
            "sys2_resolutions": self.res,
            "vta_lp_bursts": self.lp,
            "overload_q8": self.ovl,
            "is_sleeping": False,
            "h_act_pct": {"retina": 91, "v2": 52, "what": self.h_what, "ca3": self.h_ca3, "wern": 74},
        }

    def advance(self, cmd: str | None) -> dict:
        self.tick += 4000
        self.lp += random.randint(450, 1300)
        if cmd and cmd.startswith("BABBLE"):
            self.h_what = max(38, min(62, self.h_what - random.randint(8, 18)))
            self.ovl = max(80, self.ovl - 14)
            self.res += 1
            self.regime = "SYS1_FAST"
            self.gate = "ALL"
        elif cmd == "SURPRISE":
            self.h_what = max(40, min(68, self.h_what - random.randint(5, 14)))
            self.lp += 600
            self.ovl = max(90, self.ovl - 8)
            self.regime = "SYS1_FAST"
        else:
            # Mild autonomous relaxation toward critical band
            self.h_what = max(25, min(92, self.h_what + random.randint(-10, 6)))
            self.ovl = max(70, min(250, self.ovl + random.randint(-6, 5)))
            self.regime = "SYS2_SERIAL" if self.h_what > 76 else "SYS1_FAST"
            self.gate = "KONIO" if (self.tick // 4000) % 2 else "PARVO"
        return self.snapshot()


def resolve_ipc_paths(ipc_dir: Path) -> tuple[Path, Path]:
    for st_name, cmd_name in [("b4_v2_status.json", "b4_v2_cmd.txt"), ("b4_status.json", "b4_cmd.txt")]:
        if (ipc_dir / st_name).exists():
            return ipc_dir / st_name, ipc_dir / cmd_name
    return ipc_dir / "b4_v2_status.json", ipc_dir / "b4_v2_cmd.txt"


def read_b4_status(st_path: Path) -> dict | None:
    if not st_path.exists():
        return None
    try:
        return json.loads(st_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def send_b4_ipc(cmd_path: Path, lines: list[str]) -> None:
    tmp = cmd_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, cmd_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="B4 Zero-Backprop 3-Factor MicroRouter over Ollama (Local or LAN)")
    ap.add_argument("--host", default="127.0.0.1:11434", help="Ollama host:port (e.g. 192.168.1.235:11434)")
    ap.add_argument("--ipc-dir", default="ipc", help="B4 IPC directory containing status JSON & cmd.txt")
    ap.add_argument("--fast-model", default="qwen2.5:0.5b", help="Expert 1 fast reflex model")
    ap.add_argument("--deep-model", default="qwen2.5:1.5b", help="Expert 2 deliberative model")
    ap.add_argument("--interval", type=float, default=5.0, help="Routing decision interval (seconds)")
    ap.add_argument("--explore", type=int, default=20, help="Stochastic exploration rate percent [0..100]")
    ap.add_argument("--probe", action="store_true", help="Probe Ollama server and exit")
    ap.add_argument("--pull", action="store_true", help="Pull missing E1/E2 models on Ollama host")
    ap.add_argument("--sim", action="store_true", help="Run built-in B4 telemetry simulator (no hardware needed)")
    ap.add_argument("--live", action="store_true", help="Send safe commands & banners to B4 IPC (default: dry-run)")
    ap.add_argument("--steps", type=int, default=0, help="Stop after N routing steps (0 = infinite)")
    args = ap.parse_args()

    EXPERTS[1]["model"] = args.fast_model
    EXPERTS[2]["model"] = args.deep_model

    try:
        models = ollama_list_models(args.host, timeout=5.0)
        print(f"[OK] Connected to Ollama @ http://{args.host} | Installed models: {models or '(none yet)'}", flush=True)
    except Exception as e:
        print(f"[ERR] Cannot reach Ollama @ http://{args.host}: {e}", flush=True)
        return 1

    if args.pull:
        for exp in EXPERTS[1:]:
            m = exp["model"]
            if m and not any(x == m or x.startswith(m + ":") for x in models):
                ollama_pull_model(args.host, m)
        models = ollama_list_models(args.host, timeout=5.0)
        print(f"[OK] Models now ready on {args.host}: {models}", flush=True)

    if args.probe:
        return 0

    for exp in EXPERTS[1:]:
        m = exp["model"]
        if m and not any(x == m or x.startswith(m + ":") for x in models):
            if models:
                print(f"[WARN] Model '{m}' not found; falling back to '{models[0]}'", flush=True)
                exp["model"] = models[0]
            else:
                print(f"[ERR] No models installed on {args.host}. Run with --probe --pull first.", flush=True)
                return 2

    ipc_dir = Path(args.ipc_dir)
    st_path, cmd_path = resolve_ipc_paths(ipc_dir)
    router = ThreeFactorRouter(ipc_dir)
    sim = SimulatedB4Probe() if args.sim else None

    mode_str = "SIMULATOR" if args.sim else ("LIVE-IPC" if args.live else "DRY-RUN (observe-only)")
    print(f"[ROUTER] B4 3-Factor MicroRouter | Mode={mode_str} | Interval={args.interval:.1f}s | Explore={args.explore}%", flush=True)
    if not args.sim:
        print(f"[ROUTER] Watching: {st_path}", flush=True)
    print(f"[ROUTER] Experts: E0=B4_AUTONOMOUS | E1={EXPERTS[1]['model']} | E2={EXPERTS[2]['model']}\n", flush=True)

    prev_st: dict | None = None
    lp_ema: float = 0.0
    step_n = 0
    try:
        while True:
            st = sim.snapshot() if sim else read_b4_status(st_path)
            if st is None:
                print(f"[WAIT] Waiting for B4 live telemetry at {st_path} (or pass --sim)...", flush=True)
                time.sleep(2.0)
                continue

            state = classify_b4_state(st, prev_st)
            exp_id = router.select_expert(state, explore_pct=args.explore)
            exp = EXPERTS[exp_id]
            step_n += 1

            h = st.get("h_act_pct", {})
            print(
                f"[Step {step_n:03d}] State={state:<19} | H_what={h.get('what',0):2d}% H_ca3={h.get('ca3',0):2d}% "
                f"Ovl={st.get('overload_q8',0):3d} | W={router.w[state]} -> E{exp_id} ({exp['name']})",
                flush=True,
            )

            cmd_sent = None
            if exp_id > 0:
                prompt = build_prompt(state, st, exp["name"], router.format_episodic_context())
                try:
                    reply, dt = ollama_ask(args.host, exp["model"], prompt)
                    cmd, note = parse_safe_command(reply)
                    print(f"           LAN {exp['model']} ({dt:.2f}s): \"{reply.replace(chr(10), ' ')}\"", flush=True)
                    if sim:
                        cmd_sent = cmd
                    elif args.live and not st.get("is_sleeping", False):
                        clean_note = "".join(c for c in note if 32 <= ord(c) < 127)[:42]
                        ipc_lines = [f"BANNER Router E{exp_id}: {clean_note or state}"]
                        if cmd and int(h.get("what", 50)) < 75:
                            ipc_lines.append(cmd)
                            cmd_sent = cmd
                        send_b4_ipc(cmd_path, ipc_lines)
                        print(f"           -> IPC sent: {ipc_lines}", flush=True)
                except Exception as e:
                    print(f"           [WARN] Expert error: {e}", flush=True)

            if sim:
                time.sleep(min(1.0, args.interval))
                st_after = sim.advance(cmd_sent)
            else:
                time.sleep(max(2.0, args.interval))
                st_after = read_b4_status(st_path)

            if st_after is not None:
                delta_vta, reason, lp_ema = compute_vta_reward_q8(st, st_after, exp["cost_q8"], lp_ema)
                old_w, new_w = router.update_three_factor(state, exp_id, delta_vta)
                h_after = int(st_after.get("h_act_pct", {}).get("what", 50))
                router.record_episode(state, exp["name"], cmd_sent or "NONE", delta_vta, reason, h_after)
                print(
                    f"           3-Factor Update: dVTA={delta_vta:+3d} ({reason}) | "
                    f"W[{state}][E{exp_id}]: {old_w} -> {new_w} | cmd={cmd_sent or 'none'}\n",
                    flush=True,
                )
                prev_st = st_after
            else:
                prev_st = st

            if args.steps > 0 and step_n >= args.steps:
                break
    except KeyboardInterrupt:
        print(f"\n[ROUTER] Stopped cleanly. Weights={router.weights_path}, Episodes={router.episodic_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
