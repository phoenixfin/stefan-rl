"""Audit experiments on the *submitted* v1 task (uses stefan_rl_complete.py through legacy_v1).

Three families of jobs, each a pure function of its argument (so they can be farmed out to processes):

* `job_diag_reinforce` / `job_diag_ppo` -- the submitted training loops, unchanged, but evaluated at every
  checkpoint with BOTH the submitted evaluation mode and the other one (sampled vs greedy actions), so the
  evaluation-mode confound can be quantified.
* `job_bridge`          -- a REINFORCE -> PPO "bridge": identical network, 1,200-episode budget, one
  ingredient switched at a time (epsilon-greedy exploration, learning rate, advantage baseline, clipping,
  number of epochs, batch size, entropy bonus).
* `constant_policy_table` -- success rate and error of every constant-action policy (the trivial baseline).
"""
from __future__ import annotations

import numpy as np

from . import legacy_v1

lg = legacy_v1.load()


# ------------------------------------------------------------------------------------------ evaluation
def evaluate_full(act, n_eval, offset):
    """Same protocol as lg.evaluate_policy (same episode seeds), but returns more diagnostics."""
    sr, mae, fin, ln = [], [], [], []
    for i in range(n_eval):
        _, _, _, st, qt = lg.run_episode(act, seed=offset + i, eps=0.0)
        sr.append(abs(st[-1] - lg.ST) < lg.EPS_DONE)
        mae.append(abs(st[-1] - lg.ST)); fin.append(st[-1]); ln.append(len(qt))
    return float(np.mean(sr)), float(np.mean(mae)), float(np.mean(fin)), float(np.mean(ln))


def greedy_of(policy):
    return lambda o, s, rng, eps: int(np.argmax(policy.probs(o)))


def classical_table(n_eval=200):
    """Bang-bang and the model-aware PID of the submitted code, same 200 evaluation episodes as the constant policies."""
    rows = []
    for name, fn in (("bang-bang", lg.bang_bang), ("PID", lg.PIDController().act)):
        sr, mae, _, _ = evaluate_full(fn, n_eval, 9_000_000)
        rows.append(dict(method=name, success=sr, mae=mae))
    return rows


def constant_policy_table(n_eval=200):
    rows = []
    for a in range(lg.NA):
        sr, mae, _, _ = evaluate_full(lambda o, s, rng, eps, a=a: a, n_eval, 9_000_000)
        rows.append(dict(action=a, q=float(lg.ACTIONS[a]), s_eq=float(lg.s_eq(lg.ACTIONS[a])), success=sr, mae=mae))
    return rows


# ------------------------------------------------------------------------------------------ diagnostics
def job_diag_reinforce(args):
    """args = (hidden or 0 for linear, seed, n_episodes, eval_every, n_eval). Submitted loop, dual evaluation."""
    h, seed, n_ep, every, n_eval = args
    pol = lg.MLPSoftmax(hidden=h, seed=seed) if h else lg.LinearSoftmax(seed=seed)
    rows = []
    for ep in range(n_ep):
        eps = max(0.05, 0.65 * (0.993 ** ep))                       # submitted epsilon schedule
        ob, ac, rw, _, _ = lg.run_episode(pol.act, seed=ep + seed * 100_000, eps=eps)
        pol.update(ob, ac, lg.discounted_returns(rw, 0.99))
        if (ep + 1) % every == 0:
            off = ep * 100 + seed * 1_000_000
            s = evaluate_full(pol.act, n_eval, off)[:2]
            g = evaluate_full(greedy_of(pol), n_eval, off)[:2]
            rows.append((ep + 1, s[0], s[1], g[0], g[1]))
    return ("rf", h, seed, rows)


def job_diag_ppo(args):
    """args = (hidden, seed, n_iters, episodes_per_iter, eval_every, n_eval, lr). Submitted PPO loop, dual evaluation."""
    h, seed, n_it, epi, every, n_eval, lr = args
    agent = lg.PPOAgent(hidden=h, seed=seed, lr=lr)
    samp = lambda o, s, rng, eps: agent.act(o, s, rng, 0.0)
    rows = []
    for it in range(n_it):
        Os, As, advs, rets, olps = [], [], [], [], []
        for e in range(epi):
            ob, ac, rw, _, _ = lg.run_episode(agent.act, seed=it * 1000 + e + seed * 100_000, eps=0.0)
            if len(ob) == 0:
                continue
            O, A = np.array(ob), np.array(ac)
            adv, ret = lg.gae_advantages(rw, agent.value(O))
            Os.append(O); As.append(A); advs.append(adv); rets.append(ret); olps.append(agent.logp(O, A))
        agent.update(np.concatenate(Os), np.concatenate(As), np.concatenate(advs), np.concatenate(rets),
                     np.concatenate(olps))
        if (it + 1) % every == 0:
            off = it * 100 + seed * 1_000_000
            g = evaluate_full(agent.greedy, n_eval, off)[:2]
            s = evaluate_full(samp, n_eval, off)[:2]
            rows.append(((it + 1) * epi, s[0], s[1], g[0], g[1]))
    return ("ppo", h, seed, rows)


# ------------------------------------------------------------------------------------------ bridge
def job_bridge(cfg):
    """cfg keys: name, h, seed, kind ('rf' | 'pg') and the ingredient switches below.

    kind='rf'  submitted REINFORCE (1 episode / update, per-episode standardised returns) with
               eps_greedy (bool, default True), lr (default 3e-3), n_ep (default 1200).
    kind='pg'  PPO-family agent (submitted PPOAgent machinery) with batch_eps (16), epochs (4), clip (0.2;
               1e9 disables clipping), ent (0.01), lr (4e-3), baseline ('gae' | 'std'), mb (64).
    Returns (cfg, rows); rows hold the last three checkpoints:
    (episodes, sampled SR, sampled MAE, sampled mean s_final, sampled mean length, greedy SR, greedy MAE, ...).
    """
    h, seed = cfg["h"], cfg["seed"]
    rows = []
    if cfg["kind"] == "rf":
        n_ep, every = cfg.get("n_ep", 1200), 50
        pol = lg.MLPSoftmax(hidden=h, seed=seed, lr=cfg.get("lr", 3e-3))
        ck = [n_ep - 2 * every, n_ep - every, n_ep]
        for ep in range(n_ep):
            eps = max(0.05, 0.65 * (0.993 ** ep)) if cfg.get("eps_greedy", True) else 0.0
            ob, ac, rw, _, _ = lg.run_episode(pol.act, seed=ep + seed * 100_000, eps=eps)
            pol.update(ob, ac, lg.discounted_returns(rw, 0.99))
            if (ep + 1) in ck:
                off = ep * 100 + seed * 1_000_000
                rows.append((ep + 1,) + evaluate_full(pol.act, 20, off) + evaluate_full(greedy_of(pol), 20, off))
        return cfg, rows

    be = cfg.get("batch_eps", 16)
    n_it = 75 if be == 16 else 1200 // be
    every = cfg.get("eval_every", 10 if be == 16 else 160 // be)
    ck_its = [k * every for k in range(1, n_it // every + 1)][-3:]
    agent = lg.PPOAgent(hidden=h, seed=seed, lr=cfg.get("lr", 4e-3), clip=cfg.get("clip", 0.2),
                        ent_coef=cfg.get("ent", 0.01))
    samp = lambda o, s, rng, eps: agent.act(o, s, rng, 0.0)
    for it in range(n_it):
        Os, As, advs, rets, olps = [], [], [], [], []
        for e in range(be):
            ob, ac, rw, _, _ = lg.run_episode(agent.act, seed=it * 1000 + e + seed * 100_000, eps=0.0)
            if len(ob) == 0:
                continue
            O, A = np.array(ob), np.array(ac)
            gadv, gret = lg.gae_advantages(rw, agent.value(O))
            if cfg.get("baseline", "gae") == "std":
                R = lg.discounted_returns(rw, 0.99)
                adv = (R - R.mean()) / (R.std() + 1e-8)
            else:
                adv = gadv
            Os.append(O); As.append(A); advs.append(adv); rets.append(gret); olps.append(agent.logp(O, A))
        agent.update(np.concatenate(Os), np.concatenate(As), np.concatenate(advs), np.concatenate(rets),
                     np.concatenate(olps), epochs=cfg.get("epochs", 4), batch_size=cfg.get("mb", 64))
        if (it + 1) in ck_its:
            off = it * 100 + seed * 1_000_000
            rows.append(((it + 1) * be,) + evaluate_full(samp, 20, off) + evaluate_full(agent.greedy, 20, off))
    return cfg, rows


BASE_PG = dict(kind="pg", batch_eps=16, epochs=4, clip=0.2, ent=0.01, baseline="gae", lr=4e-3)
BRIDGE_CONFIGS = {
    "RF_noeps":           dict(kind="rf", eps_greedy=False),
    "RF_lr1e-3":          dict(kind="rf", lr=1e-3),
    "RF_lr3e-4":          dict(kind="rf", lr=3e-4),
    "PG_std_noclip_4ep":  dict(BASE_PG, baseline="std", clip=1e9, ent=0.0),
    "PG_std_clip_4ep":    dict(BASE_PG, baseline="std"),
    "PG_gae_noclip_4ep":  dict(BASE_PG, clip=1e9),
    "PG_gae_clip_1ep":    dict(BASE_PG, epochs=1),
    "PG_gae_clip_4ep_b4": dict(BASE_PG, batch_eps=4),
    "PG_gae_clip_noent":  dict(BASE_PG, ent=0.0),
    "PG_std_noclip_1ep":  dict(BASE_PG, baseline="std", clip=1e9, ent=0.0, epochs=1),
}
