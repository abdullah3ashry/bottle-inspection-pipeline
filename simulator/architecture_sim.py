"""SimPy discrete-event model of Configs 1-4 (virtual time, host independent)."""
import argparse
import os
import random
import sys

import pandas as pd
import simpy

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines.common import PLATFORMS, ROOT, load_profile


def run_simulation(profile: str = "kv260_dpu", config: int = 2, num_frames: int = 100,
                   queue_depth: int = 4, workers: int = 2, jitter_pct: float = 0.04,
                   seed: int = 42) -> dict:
    prof = load_profile(profile)
    lat, power = prof["stage_latencies_ms"], prof["power_watts"]
    rng, env = random.Random(seed), simpy.Environment()
    cpu = simpy.Resource(env, capacity=prof["cpu"]["cores"])
    bus = simpy.Resource(env, capacity=1)
    acc = simpy.Resource(env, capacity=prof["accelerator"]["num_runners"])
    busy = {"cpu": 0.0, "bus": 0.0, "acc": 0.0}
    starts, ends = {}, {}

    def use(res, key, mean):
        with res.request() as req:
            yield req
            dt = max(0.05, rng.gauss(mean, mean * jitter_pct))
            yield env.timeout(dt)
            busy[key] += dt

    def pre(i):
        starts[i] = env.now
        yield from use(cpu, "cpu", lat["acquisition"] + lat["preprocess_1_core"])

    def infer(_):
        if config == 1:
            yield from use(cpu, "cpu", lat["cpu_only_inference_fp32"])
            return
        yield from use(bus, "bus", lat["host_to_accel_transfer"])
        yield from use(acc, "acc", lat["accel_inference_int8"])
        yield from use(bus, "bus", lat["accel_to_host_transfer"])

    def post(i):
        yield from use(cpu, "cpu", lat["postprocess_1_core"] + lat["decision"])
        ends[i] = env.now

    if config <= 2:
        def sequential():
            for i in range(num_frames):
                for stage in (pre, infer, post):
                    yield env.process(stage(i))
        env.process(sequential())
    else:
        n_pre = 1 if config == 3 else workers
        in_flight = 1 if config == 3 else 2
        q_pre, q_post = simpy.Store(env, queue_depth), simpy.Store(env, queue_depth)
        ids = iter(range(num_frames))

        def pre_worker():
            for i in ids:  # workers share one frame counter
                yield env.process(pre(i))
                yield q_pre.put(i)

        def acc_worker():
            while True:
                i = yield q_pre.get()
                yield env.process(infer(i))
                yield q_post.put(i)

        def post_worker():
            while True:
                i = yield q_post.get()
                yield env.process(post(i))

        for _ in range(n_pre):
            env.process(pre_worker())
        for _ in range(in_flight):
            env.process(acc_worker())
        env.process(post_worker())

    env.run()
    total = env.now
    e2e = [ends[i] - starts[i] for i in ends]
    assert len(e2e) == num_frames, "simulation lost frames"
    energy_j = (power["system_idle"] * total + power["cpu_active_incremental"] * busy["cpu"]
                + power["accel_active_incremental"] * busy["acc"]) / (1000 * num_frames)
    return {"platform": profile, "config": f"config{config}", "queue_depth": queue_depth,
            "workers": workers, "fps": 1000 * num_frames / total,
            "avg_e2e_ms": sum(e2e) / len(e2e),
            "cpu_util_pct": 100 * busy["cpu"] / (prof["cpu"]["cores"] * total),
            "accel_util_pct": 100 * busy["acc"] / total,
            "energy_mj_per_frame": 1000 * energy_j}


def sweep() -> pd.DataFrame:
    rows = [run_simulation(p, c, queue_depth=d)
            for p in PLATFORMS for c in (3, 4) for d in (1, 2, 4, 8, 16)]
    rows += [run_simulation(p, 4, workers=w) for p in PLATFORMS for w in (1, 2, 3, 4)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PLATFORMS, default="kv260_dpu")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    if args.sweep:
        out = os.path.join(ROOT, "benchmarks", "results")
        os.makedirs(out, exist_ok=True)
        df = sweep()
        df.to_csv(os.path.join(out, "simpy_results.csv"), index=False)
    else:
        df = pd.DataFrame([run_simulation(args.profile, c) for c in (1, 2, 3, 4)])
    print(df.round(2).to_string(index=False))
