"""
cloud_generate.py - vLLM generation for the main run (design doc, Sampling design).

Two stages, each resumable (finished records are skipped on re-run):

  baseline  One free trace per problem and seed, 16k cap. Saves prompt and output token
            IDs, so every fork prefix can be rebuilt exactly.
  branch    For each fork in forks.jsonl (from probes.py forks), K continuations per arm
            from the exact token-ID prefix:
              free         sample normally
              ban / rest   markers banned for the rest of the trace
            and on a subset of forks (--window-frac) two shorter ban windows:
              ban / token     banned for one token, then free
              ban / sentence  banned until the end of the next sentence, then free
            Comparing windows measures absorption by substitute phrases.
            The forced-"Wait" arm is not run (preregistration v1, Settings).

Typical order on the pod (see README):
    python -m waitpilot.cloud_generate baseline --limit 100 --stratify --seeds 0 --out runs/pilot/pilot_baselines.jsonl
    python -m waitpilot.probes forks --baselines runs/pilot/pilot_baselines.jsonl --out runs/pilot/pilot_forks.jsonl
    python -m waitpilot.probes threshold runs/pilot/pilot_forks.jsonl
    # lock the threshold, tag preregistration v2, then the main run:
    python -m waitpilot.cloud_generate baseline --seeds 0,1 --out runs/main/baselines.jsonl
    python -m waitpilot.probes forks --baselines runs/main/baselines.jsonl --out runs/main/forks.jsonl
    python -m waitpilot.cloud_generate branch --forks runs/main/forks.jsonl --baselines runs/main/baselines.jsonl --out runs/main/branches.jsonl
    python -m waitpilot.probes branch --branches runs/main/branches.jsonl --forks runs/main/forks.jsonl --out runs/main/branch_probes.jsonl

Smoke test (a handful of traces, checks grading, the ban and speed):
    python -m waitpilot.cloud_generate smoke
"""
import argparse
import json
import os
import sys
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

from waitpilot.common import (BAN_VERSION, DEFAULT_MODEL, MAX_NEW_TOKENS, TEMPERATURE,
                    THINK_END, TOP_P, MarkerBan, code_version, count_markers,
                    count_substitutes, load_problems, n_banned,
                    next_sentence_end, split_thinking, truncation_phase, user_message)
from waitpilot.grading import grade_output

# A re-check "follows" a fork if a banned marker or a substitute phrase appears in this
# many characters of the continuation (preregistration v2).
RECHECK_CHARS = 300
SENTENCE_STAGE_TOKENS = 64        # stage-1 length for the next-sentence window


def stable_seed(*parts):
    """Deterministic 31-bit seed from any key (same on every machine and run)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stamp():
    """Time and code version, added to every record."""
    return {"timestamp": now(), "code_version": code_version()}


def load_input(path):
    """An input file that must exist and hold records. Exits with a clear message
    otherwise, before the slow model load."""
    recs = load_jsonl(path)
    if not recs:
        sys.exit(f"input file {os.path.abspath(path)} is "
                 f"{'empty' if os.path.exists(path) else 'missing'} "
                 f"(working directory: {os.getcwd()})")
    return recs


def load_inputs(paths):
    """Several required input files, comma-separated (e.g. marker and placebo forks)."""
    recs = []
    for p in paths.split(","):
        recs += load_input(p.strip())
    return recs


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, recs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# --- engine ----------------------------------------------------------------------------

@dataclass
class Req:
    prompt_ids: list
    max_tokens: int
    seed: int
    ban: bool = False
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    logprobs: int = 0
    tag: object = None                  # caller's bookkeeping, passed through
    ban_ids: list = None                # ban these IDs instead of the markers (placebo)


@dataclass
class Res:
    req: Req
    token_ids: list
    finish_reason: str                  # "stop" (EOS) or "length"
    logprobs: list = field(default_factory=list)   # per step: {token_id: logprob}


class Engine:
    """Thin wrapper around vllm.LLM so the rest of the code does not depend on its API.

    The marker ban uses vLLM's bad-words mechanism, which sets a token to -inf when the
    tokens before it complete a banned sequence:
      ids    (default) the exact common.MarkerBan rule as token-ID sequences: every
             single marker ID, plus [prefix, m-run] for "H"+"mmm"-style splits. It sets
             SamplingParams._bad_words_token_ids, which vLLM normally fills from bad_words
             strings (checked against vLLM 0.34).
      words  public bad_words strings + logit_bias. Covers the usual spellings but not
             every split (78 of 117 split pairs for this tokenizer).
    Either way, check_ban() runs at start-up and stops the run if the ban has no effect.
    """

    def __init__(self, tok, ban, model=DEFAULT_MODEL, ban_impl="ids",
                 max_model_len=MAX_NEW_TOKENS + 1024, gpu_memory_utilization=0.92,
                 check=True, log_path=None):
        # Room for all banned sequences (vLLM caps the number of bad words).
        os.environ.setdefault("VLLM_MAX_NUM_BAD_WORDS", "1024")
        t0 = time.time()
        import vllm
        self.vllm_version = vllm.__version__
        self.tok, self.ban, self.ban_impl = tok, ban, ban_impl
        self.log_path = log_path
        self.bad_ids = ([[i] for i in ban.single_ids]
                        + [[p, m] for p in ban.seq_prefix_ids for m in ban.seq_next_ids])
        self.bad_words = vllm_bad_words(tok, ban)
        self.llm = vllm.LLM(model=model, dtype="bfloat16", max_model_len=max_model_len,
                            gpu_memory_utilization=gpu_memory_utilization,
                            enable_prefix_caching=True, seed=0)
        self.eos_id = tok.eos_token_id
        self.log("engine_start", seconds=round(time.time() - t0, 1))
        if check:
            self.check_ban()

    def log(self, event, **fields):
        """Append one line to the timing log (no-op without a log path). Every vLLM
        call is logged, so GPU time and speed survive a lost terminal."""
        if not self.log_path:
            return
        append_jsonl(self.log_path, [{
            "event": event, **fields, "command": " ".join(sys.argv),
            "engine": f"vllm {self.vllm_version}", "ban_impl": self.ban_impl,
            "gpu": gpu_name(), **stamp()}])

    def _params(self, r):
        from vllm import SamplingParams
        kw = dict(temperature=r.temperature, top_p=r.top_p, top_k=-1,
                  max_tokens=r.max_tokens, seed=r.seed, skip_special_tokens=False)
        if r.logprobs:
            kw["logprobs"] = r.logprobs
        if r.ban and r.ban_ids:             # placebo: ban one ordinary word's IDs
            if self.ban_impl == "words":
                kw["logit_bias"] = {int(i): -100.0 for i in r.ban_ids}
        elif r.ban and self.ban_impl == "words":
            kw["logit_bias"] = {i: -100.0 for i in self.ban.single_ids}
            kw["bad_words"] = self.bad_words
        sp = SamplingParams(**kw)
        if r.ban and self.ban_impl == "ids":
            sp._bad_words_token_ids = ([[int(i)] for i in r.ban_ids] if r.ban_ids
                                       else [list(s) for s in self.bad_ids])
        return sp

    def check_ban(self):
        """Greedy, deterministic check that the ban changes the output. Prompts are
        built so the unbanned model's next tokens are a marker ("Wait") or a split
        "H"+"mmm". With the ban on, neither may appear. Exits if the ban fails."""
        tok, ban = self.tok, self.ban
        cases = {
            "single": tok.encode("Wait, Wait, Wait, Wait, Wait, Wait, Wait,",
                                 add_special_tokens=False),
            "split": tok.encode("Hmmm Hmmm Hmmm Hmmm Hmmm Hmmm Hmmm",
                                add_special_tokens=False),
        }
        reqs = []
        for name, ids in cases.items():
            for banned in (False, True):
                reqs.append(Req(ids, 2, 0, ban=banned, temperature=0.0, top_p=1.0,
                                tag=(name, banned)))
        out = {r.req.tag: r.token_ids
               for r in self.run(reqs, progress=False, stage="ban_check")}
        single, nxt, pre = set(ban.single_ids), set(ban.seq_next_ids), set(ban.seq_prefix_ids)

        def has_marker(ids):
            if any(t in single for t in ids):
                return True
            return any(a in pre and b in nxt for a, b in zip(ids, ids[1:]))

        ok, lines = True, []
        for name in cases:
            free, banned = out[(name, False)], out[(name, True)]
            show = lambda ids: [tok.decode([t]) for t in ids]   # noqa: E731
            lines.append(f"  {name:<6} free -> {show(free)}   banned -> {show(banned)}")
            if has_marker(banned):
                ok = False
            if not has_marker(free):
                lines.append(f"  ({name}: the free run had no marker, so this case "
                             f"does not test the ban)")
        print(f"ban check (vLLM {self.vllm_version}, --ban-impl {self.ban_impl}):")
        print("\n".join(lines))
        if not ok:
            sys.exit("BAN CHECK FAILED: a banned run produced a marker. Do not run the "
                     "experiment with this setting. Try the other --ban-impl.")
        print("ban check passed\n")

    def run(self, reqs, progress=True, stage="generate"):
        if not reqs:
            return []
        prompts = [{"prompt_token_ids": [int(t) for t in r.prompt_ids]} for r in reqs]
        t0 = time.time()
        outs = self.llm.generate(prompts, [self._params(r) for r in reqs],
                                 use_tqdm=progress)
        elapsed = time.time() - t0
        res = []
        for r, o in zip(reqs, outs):
            c = o.outputs[0]
            lps = []
            for step in (c.logprobs or []):
                lps.append({int(k): float(v.logprob) for k, v in step.items()})
            res.append(Res(r, list(c.token_ids), c.finish_reason or "", lps))
        self.log("generate", stage=stage, n_requests=len(reqs),
                 n_banned=sum(r.ban for r in reqs), seconds=round(elapsed, 2),
                 **speed_fields(prompts, outs, res, elapsed))
        return res


def speed_fields(prompts, outs, res, elapsed):
    """Token counts and speeds for one vLLM call.

    Generated tokens per second alone misstates the speed of probe stages, which read
    long prompts and write a few tokens. The real work is the prompt tokens the GPU
    actually computed (prefix-cache hits are free) plus the generated tokens."""
    prompt = sum(len(p["prompt_token_ids"]) for p in prompts)
    out = sum(len(x.token_ids) for x in res)
    cached = [getattr(o, "num_cached_tokens", None) for o in outs]
    known = bool(outs) and all(c is not None for c in cached)
    computed_prompt = prompt - sum(cached) if known else None
    rate = lambda n: round(n / elapsed, 1) if elapsed and n is not None else None  # noqa: E731
    return {
        "prompt_tokens": prompt,
        "cached_prompt_tokens": sum(cached) if known else None,
        "computed_prompt_tokens": computed_prompt,
        "output_tokens": out,
        "output_tok_per_s": rate(out),
        # prompt tokens computed + generated, per second. Without cache counts from
        # vLLM, every prompt token is counted, which overstates the speed.
        "processed_tok_per_s": rate((computed_prompt if known else prompt) + out),
        "cache_counts_known": known,
    }


def vllm_bad_words(tok, ban):
    """bad_words strings for --ban-impl words: every prefix+m-run spelling whose vLLM
    tokenization (word, and ' '+word) ends in a banned [prefix, m-run] pair."""
    want = {(p, m) for p in ban.seq_prefix_ids for m in ban.seq_next_ids}
    words = []
    for p in ban.seq_prefix_ids:
        for m in ban.seq_next_ids:
            w = (tok.decode([p]) + tok.decode([m])).lstrip()
            for variant in (w, " " + w):
                ids = tok.encode(variant, add_special_tokens=False)
                if len(ids) >= 2 and (ids[-2], ids[-1]) in want:
                    words.append(w)
                    break
    return sorted(set(words))


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "unknown"


def load_tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model)


def decode(tok, ids):
    text = tok.decode(ids, skip_special_tokens=False)
    return text.replace(tok.eos_token, "") if tok.eos_token else text


def prompt_ids_for(tok, problem):
    """Prompt token IDs as a plain list of ints. Newer transformers return a dict
    (BatchEncoding) from apply_chat_template, older ones a list."""
    out = tok.apply_chat_template(user_message(problem), add_generation_prompt=True,
                                  tokenize=True)
    if hasattr(out, "keys"):
        out = out["input_ids"]
    return [int(t) for t in out]


# --- baseline ----------------------------------------------------------------------------

def run_baseline(engine, tok, problems, seeds, out, max_new_tokens, chunk, model):
    done = {(r["unique_id"], r["seed"]) for r in load_jsonl(out)}
    todo = [(row, s) for row in problems for s in seeds if (row["unique_id"], s) not in done]
    print(f"{len(problems)} problems x {len(seeds)} seed(s): {len(todo)} to run, "
          f"{len(done)} already in {out}")
    gpu = gpu_name()
    for part in chunks(todo, chunk):
        reqs = []
        for row, s in part:
            pids = prompt_ids_for(tok, row["problem"])
            reqs.append(Req(pids, max_new_tokens, stable_seed("baseline", row["unique_id"], s),
                            tag=(row, s)))
        t0 = time.time()
        results = engine.run(reqs, stage="baseline")
        elapsed = time.time() - t0
        recs = []
        for res in results:
            row, s = res.req.tag
            text = decode(tok, res.token_ids)
            n = len(res.token_ids)
            truncated = res.finish_reason == "length" or n >= max_new_tokens
            thinking, _ = split_thinking(text)
            region = thinking[thinking.find("\n\n") + 2:] if "\n\n" in thinking else ""
            recs.append({
                "unique_id": row["unique_id"], "subject": row["subject"],
                "level": row["level"], "seed": s, "condition": "baseline",
                "sample_seed": res.req.seed, "gold": row["answer"],
                **grade_output(text, row["answer"]),
                "finished_thinking": THINK_END in text,
                "truncated": truncated,
                "truncation_phase": truncation_phase(text, truncated),
                "finish_reason": res.finish_reason,
                "n_tokens": n,
                "marker_counts": count_markers(region),
                "marker_counts_all": count_markers(thinking),
                "substitute_counts": count_substitutes(region),
                "ban_version": BAN_VERSION,
                "model": model, "precision": "bf16", "engine": f"vllm {engine.vllm_version}",
                "gpu": gpu, "max_new_tokens": max_new_tokens,
                "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": None,
                **stamp(),
                "output": text,
                "prompt_token_ids": list(res.req.prompt_ids),
                "output_token_ids": res.token_ids,
            })
        append_jsonl(out, recs)
        toks = sum(r["n_tokens"] for r in recs)
        print(f"  chunk: {len(recs)} traces, {toks} tokens in {elapsed:.0f}s "
              f"({toks / max(elapsed, 1e-9):.0f} tok/s), "
              f"acc {sum(r['correct'] for r in recs) / len(recs):.0%}, "
              f"truncated {sum(r['truncated'] for r in recs)}")


# --- branch --------------------------------------------------------------------------------

def in_window_subset(fork_id, window_frac):
    """Deterministic random subset of marker forks (preregistration v2: 25%)."""
    return (stable_seed("window", fork_id) % 10_000) / 10_000 < window_frac


def arms_for(fork, window_frac):
    """Arms per preregistration v2.
    Marker forks: free and ban for the rest of the trace on every fork; ban for one
    token and for the next sentence on a random subset (--window-frac).
    Placebo forks: free and a ban of the placebo word for the rest of the trace, the
    same intervention as the marker ban-rest arm."""
    if fork.get("is_placebo"):
        return [("free", "none"), ("ban", "rest")]
    arms = [("free", "none"), ("ban", "rest")]
    if in_window_subset(fork["fork_id"], window_frac):
        arms += [("ban", "token"), ("ban", "sentence")]
    return arms


def branch_record(tok, fork, base, arm, window, k, seed, cont_ids, finish, stage1_len,
                  max_new_tokens, engine):
    text = decode(tok, cont_ids)
    total = fork["pos"] + len(cont_ids)
    truncated = finish == "length" or total >= max_new_tokens
    thinking, _ = split_thinking(text)
    # Leak check: banned tokens inside the window that was banned.
    if arm == "ban" and fork.get("ban_ids"):          # placebo word
        window_ids = cont_ids if window == "rest" else cont_ids[:stage1_len]
        leaks = sum(1 for t in window_ids if t in set(fork["ban_ids"]))
    elif arm == "ban":
        banned_text = thinking if window == "rest" else decode(tok, cont_ids[:stage1_len])
        leaks = n_banned(count_markers(banned_text))
    else:
        leaks = None
    head = text[:RECHECK_CHARS]
    return {
        "branch_id": f"{fork['fork_id']}|{arm}-{window}|k{k}",
        "fork_id": fork["fork_id"], "unique_id": fork["unique_id"], "seed": fork["seed"],
        "level": fork["level"], "arm": arm, "window": window, "k": k, "sample_seed": seed,
        "is_placebo": bool(fork.get("is_placebo")),
        "fork_pos": fork["pos"], "fork_s": fork.get("s"), "gold": base["gold"],
        **grade_output(text, base["gold"]),
        "n_tokens_total": total, "n_tokens_continuation": len(cont_ids),
        "truncated": truncated,
        "truncation_phase": truncation_phase(text, truncated),
        "finish_reason": finish,
        "ban_window_tokens": stage1_len if arm == "ban" and window != "rest" else None,
        "leaked_markers": leaks,
        "recheck_follows": bool(n_banned(count_markers(head))
                                + sum(count_substitutes(head).values())),
        "marker_counts": count_markers(thinking),
        "substitute_counts": count_substitutes(thinking),
        "engine": f"vllm {engine.vllm_version}", "ban_impl": engine.ban_impl,
        "ban_version": BAN_VERSION,
        "max_new_tokens": max_new_tokens, **stamp(),
        "output": text,
        "continuation_token_ids": cont_ids,
    }


def run_branch(engine, tok, forks, bases, out, k_per_arm, window_frac, max_new_tokens,
               chunk):
    done = {r["branch_id"] for r in load_jsonl(out)}
    jobs = []   # (fork, base, arm, window, k)
    for f in forks:
        base = bases[(f["unique_id"], f["seed"])]
        for arm, window in arms_for(f, window_frac):
            for k in range(k_per_arm):
                if f"{f['fork_id']}|{arm}-{window}|k{k}" not in done:
                    jobs.append((f, base, arm, window, k))
    print(f"{len(forks)} forks: {len(jobs)} continuations to run, {len(done)} already in {out}")

    for part in chunks(jobs, chunk):
        t0 = time.time()
        one_stage, stage1 = [], []
        for f, base, arm, window, k in part:
            prefix = base["prompt_token_ids"] + base["output_token_ids"][:f["pos"]]
            budget = max_new_tokens - f["pos"]
            # Same seed across arms for continuation k (common random numbers).
            seed = stable_seed("branch", f["fork_id"], k)
            tag = (f, base, arm, window, k, seed, prefix, budget)
            ban_ids = f.get("ban_ids")      # set only for placebo forks
            if window in ("none", "rest"):
                one_stage.append(Req(prefix, budget, seed, ban=(arm == "ban"), tag=tag,
                                     ban_ids=ban_ids))
            else:
                n1 = 1 if window == "token" else min(SENTENCE_STAGE_TOKENS, budget)
                stage1.append(Req(prefix, n1, seed, ban=True, tag=tag, ban_ids=ban_ids))
        results = engine.run(one_stage + stage1, stage="branch")

        recs, stage2, pending = [], [], {}
        for res in results:
            f, base, arm, window, k, seed, prefix, budget = res.req.tag
            if window in ("none", "rest"):
                recs.append(branch_record(tok, f, base, arm, window, k, seed, res.token_ids,
                                          res.finish_reason, len(res.token_ids),
                                          max_new_tokens, engine))
                continue
            s1 = res.token_ids
            if window == "sentence":
                s1 = s1[:next_sentence_end(tok, s1, 0, limit=len(s1))] if s1 else s1
            ended = (res.finish_reason == "stop" and len(s1) == len(res.token_ids)
                     and s1 and s1[-1] == engine.eos_id)
            if ended or len(s1) >= budget:
                recs.append(branch_record(tok, f, base, arm, window, k, seed, s1,
                                          "stop" if ended else "length", len(s1),
                                          max_new_tokens, engine))
                continue
            key = len(stage2)
            pending[key] = (res.req.tag, s1)
            stage2.append(Req(prefix + s1, budget - len(s1), stable_seed(seed, "stage2"),
                              ban=False, tag=key))
        for res in engine.run(stage2, stage="branch_stage2"):
            (f, base, arm, window, k, seed, prefix, budget), s1 = pending[res.req.tag]
            recs.append(branch_record(tok, f, base, arm, window, k, seed,
                                      s1 + res.token_ids, res.finish_reason, len(s1),
                                      max_new_tokens, engine))
        append_jsonl(out, recs)
        leaks = sum(1 for r in recs if r["leaked_markers"])
        toks = sum(r["n_tokens_continuation"] for r in recs)
        elapsed = time.time() - t0
        print(f"  chunk: {len(recs)} continuations, {toks} tokens in {elapsed:.0f}s "
              f"({toks / max(elapsed, 1e-9):.0f} tok/s), banned runs with a leak: {leaks}")


# --- smoke test ------------------------------------------------------------------------------

def run_smoke(engine, tok, args):
    """A few short traces: grading works, the ban leaks nothing, speed looks sane."""
    problems = load_problems(args.limit or 4, None, stratify=True)
    out_dir = args.out_dir
    base_path = os.path.join(out_dir, "smoke_baselines.jsonl")
    for p in (base_path, os.path.join(out_dir, "smoke_branches.jsonl")):
        if os.path.exists(p):
            os.remove(p)
    run_baseline(engine, tok, problems, [0], base_path, args.max_new_tokens, 64, args.model)
    bases = load_jsonl(base_path)
    print("\nbaselines:")
    for b in bases:
        print(f"  {b['unique_id']:<40} L{b['level']} {b['n_tokens']:>5} tok  "
              f"gold={b['gold']!r} pred={b['pred']!r} correct={b['correct']} "
              f"trunc={b['truncation_phase']}")

    # Ban check: from the start of each baseline's first paragraph, generate banned
    # continuations and count markers in the decoded text. Must be zero.
    from waitpilot.common import find_marker_positions, paragraph_break_ids
    ban, para = engine.ban, paragraph_break_ids(tok)
    end_id = tok.convert_tokens_to_ids(THINK_END)
    forks = []
    for b in bases:
        pos = find_marker_positions(tok, ban, b["output_token_ids"], para, end_id)
        if pos:
            forks.append({"fork_id": f"{b['unique_id']}|s0|t{pos[0]['pos']}",
                          "unique_id": b["unique_id"], "seed": 0, "level": b["level"],
                          "pos": pos[0]["pos"]})
    branch_path = os.path.join(out_dir, "smoke_branches.jsonl")
    run_branch(engine, tok, forks, {(b["unique_id"], 0): b for b in bases}, branch_path,
               2, 1.0, args.max_new_tokens, 256)
    brs = load_jsonl(branch_path)
    banned = [r for r in brs if r["arm"] == "ban"]
    leaked = [r for r in banned if r["leaked_markers"]]
    print(f"\nbranches: {len(brs)} ({len(banned)} banned), banned with a leak: {len(leaked)}")
    for r in leaked:
        print(f"  LEAK {r['branch_id']}: {r['marker_counts']}")
    free_markers = sum(n_banned(r["marker_counts"]) for r in brs if r["arm"] == "free")
    print(f"markers in free continuations (should be > 0): {free_markers}")
    ok = not leaked and len(bases) > 0
    print("\nSMOKE TEST " + ("PASSED" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_args(sp):
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
        sp.add_argument("--ban-impl", choices=["ids", "words"], default="ids")
        sp.add_argument("--gpu-mem", type=float, default=0.92)
        sp.add_argument("--chunk", type=int, default=512,
                        help="requests per vLLM call (results are saved after each)")

    b = sub.add_parser("baseline")
    common_args(b)
    b.add_argument("--limit", type=int, default=0, help="number of problems (0 = all)")
    b.add_argument("--levels", default="")
    b.add_argument("--stratify", action="store_true", help="equal share per level")
    b.add_argument("--seeds", default="0,1")
    b.add_argument("--exclude", default="",
                   help="baseline file(s) whose problems to skip, comma-separated. The main "
                        "run excludes the 100 pilot problems: "
                        "--exclude runs/pilot/pilot_baselines.jsonl")
    b.add_argument("--out", default="runs/main/baselines.jsonl")

    br = sub.add_parser("branch")
    common_args(br)
    br.add_argument("--forks", required=True, help="fork file(s), comma-separated (marker and placebo)")
    br.add_argument("--baselines", required=True)
    br.add_argument("--k", type=int, default=8, help="continuations per arm per fork")
    br.add_argument("--window-frac", type=float, default=0.25,
                    help="share of marker forks that also get the one-token and "
                         "next-sentence windows (preregistration v2: 0.25)")
    br.add_argument("--max-forks", type=int, default=0)
    br.add_argument("--out", default="runs/main/branches.jsonl")

    sm = sub.add_parser("smoke")
    common_args(sm)
    sm.add_argument("--limit", type=int, default=4)
    sm.add_argument("--out-dir", default="runs/smoke")
    args = p.parse_args()
    if args.cmd == "smoke" and args.max_new_tokens == MAX_NEW_TOKENS:
        args.max_new_tokens = 4096          # keep the smoke test short

    if args.cmd == "branch":             # check inputs before the slow model load
        forks = load_inputs(args.forks)
        if args.max_forks:
            forks = forks[:args.max_forks]
        bases = {(r["unique_id"], r["seed"]): r for r in load_input(args.baselines)}

    tok = load_tokenizer(args.model)
    ban = MarkerBan(tok)
    out_dir = args.out_dir if args.cmd == "smoke" else (os.path.dirname(args.out) or ".")
    engine = Engine(tok, ban, args.model, args.ban_impl,
                    gpu_memory_utilization=args.gpu_mem,
                    log_path=os.path.join(out_dir, "timing_log.jsonl"))

    if args.cmd == "baseline":
        levels = [int(x) for x in args.levels.split(",")] if args.levels else None
        problems = load_problems(args.limit or None, levels, stratify=args.stratify)
        if args.exclude:
            skip = {r["unique_id"] for r in load_inputs(args.exclude)}
            problems = [r for r in problems if r["unique_id"] not in skip]
            print(f"--exclude: {len(skip)} problems skipped, {len(problems)} left")
        seeds = [int(s) for s in args.seeds.split(",")]
        run_baseline(engine, tok, problems, seeds, args.out, args.max_new_tokens,
                     args.chunk, args.model)
    elif args.cmd == "branch":
        run_branch(engine, tok, forks, bases, args.out, args.k, args.window_frac,
                   args.max_new_tokens, args.chunk)
    else:
        run_smoke(engine, tok, args)


if __name__ == "__main__":
    main()
