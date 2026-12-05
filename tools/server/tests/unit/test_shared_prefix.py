import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from utils import *

N_SLOTS = 4
N_CTX = 4096  # per slot N_CTX / N_SLOTS, room for the prompt and the completion
N_PROMPT = 600
N_PREDICT = 8
SHARED_PREFIX_MIN = 512
N_SHARED_SLOW = 80 * N_PROMPT  # keeps a leader in its prompt for seconds, past the server's 1 s disconnect poll
CONNECT_TIMEOUT_S = 5
PARKED_READ_TIMEOUT_S = 0.05

COPIED = re.compile(r"id +(\d+) \| task -?\d+ \| shared prefix: copied (\d+) prompt tokens from slot (\d+)")
WAITING = "shared prefix: waiting for slot"
STOPPED = re.compile(r"id +(\d+) \| task -?\d+ \| shared prefix: slot (\d+) stopped leading")
PARKED = re.compile(r"id +(\d+) \| task -?\d+ \| shared prefix: waiting for slot (\d+)")
LAUNCHED = "| launching slot "


def prompt_tokens(n=N_PROMPT, salt=0):
    return [(i * 7 + salt) % 500 + 1 for i in range(n)]


def shared_server(tmp_path, shared_prefix_min=None, n_ctx=N_CTX, **kwargs):
    server = checkpoint_server(tmp_path, n_slots=N_SLOTS, n_ctx=n_ctx, **kwargs)
    server.server_continuous_batching = True
    server.shared_prefix_min = shared_prefix_min
    return server


def complete_all(server, prompts, cache_prompt=True):
    # one request posts every prompt as its own task before any of them is batched
    res = server.make_request("POST", "/completion", data={
        "prompt": prompts, "n_predict": N_PREDICT, "cache_prompt": cache_prompt,
        "ignore_eos": True, "return_tokens": True,
    })
    assert res.status_code == 200
    assert len(res.body) == len(prompts)
    return res.body


def complete_one(server, prompt, cache_prompt=True):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": N_PREDICT, "cache_prompt": cache_prompt,
        "ignore_eos": True, "return_tokens": True,
    })
    assert res.status_code == 200
    return res.body


def complete_alone(server, prompt):
    return complete_one(server, prompt, cache_prompt=False)["tokens"]


def copies(server):
    return [tuple(int(v) for v in m) for m in COPIED.findall(checkpoint_log(server))]


def wait_for_log(server, text, timeout_s=30):
    deadline = time.time() + timeout_s
    while text not in checkpoint_log(server):
        assert time.time() < deadline, f"no '{text}' in the server log"
        time.sleep(0.01)


def wait_for_match(server, pattern, timeout_s=30):
    deadline = time.time() + timeout_s
    while (m := pattern.search(checkpoint_log(server))) is None:
        assert time.time() < deadline, f"no '{pattern.pattern}' in the server log"
        time.sleep(0.01)
    return m


def test_shared_prefix_identical_prompts(tmp_path):
    server = shared_server(tmp_path)
    server.start()
    prompt = prompt_tokens()

    replies = complete_all(server, [prompt] * N_SLOTS)
    expected = complete_alone(server, prompt)

    leader = [r for r in replies if r["timings"]["cache_n"] == 0]
    followers = [r for r in replies if r["timings"]["cache_n"] > 0]
    assert len(leader) == 1 and leader[0]["timings"]["prompt_n"] == N_PROMPT
    assert [r["timings"]["cache_n"] for r in followers] == [N_PROMPT - 1] * (N_SLOTS - 1)
    assert [r["timings"]["prompt_n"] for r in followers] == [1] * (N_SLOTS - 1)

    leader_slot = leader[0]["id_slot"]
    assert sorted(copies(server)) == sorted((r["id_slot"], N_PROMPT - 1, leader_slot) for r in followers)
    assert all(r["tokens"] == expected for r in replies)


def test_shared_prefix_second_round(tmp_path):
    # each lane restores its own checkpoint from the handoff, one token before the prompt end, so no lane waits and
    # every lane equals the prompt served alone
    server = shared_server(tmp_path)
    server.start()
    prompt = prompt_tokens()
    complete_all(server, [prompt] * N_SLOTS)
    n_copies = len(copies(server))

    replies = complete_all(server, [prompt] * N_SLOTS)
    expected = complete_alone(server, prompt)

    assert len(copies(server)) == n_copies
    assert [r["timings"]["cache_n"] for r in replies] == [N_PROMPT - 1] * N_SLOTS
    assert all(r["tokens"] == expected for r in replies)


def test_shared_prefix_leader_on_the_last_slot(tmp_path):
    # the earlier slots hold other prompts, so the first task takes the empty last slot and leads the lower ones
    server = shared_server(tmp_path)
    server.start()
    for id_slot in range(N_SLOTS - 1):
        checkpoint_complete(server, prompt_tokens(32, salt=100 + id_slot), id_slot=id_slot)

    prompt = prompt_tokens()
    replies = complete_all(server, [prompt] * N_SLOTS)

    assert [r["id_slot"] for r in replies] == [N_SLOTS - 1] + list(range(N_SLOTS - 1))
    assert sorted(copies(server)) == [(i, N_PROMPT - 1, N_SLOTS - 1) for i in range(N_SLOTS - 1)]
    assert len({tuple(r["tokens"]) for r in replies}) == 1


def test_shared_prefix_off(tmp_path):
    server = shared_server(tmp_path, shared_prefix_min=0)
    server.start()

    replies = complete_all(server, [prompt_tokens()] * N_SLOTS)

    assert [r["timings"]["prompt_n"] for r in replies] == [N_PROMPT] * N_SLOTS
    assert WAITING not in checkpoint_log(server)


@pytest.mark.parametrize("shared_prefix_min,shared", [(N_PROMPT - 1, True), (N_PROMPT, False)])
def test_shared_prefix_threshold(tmp_path, shared_prefix_min, shared):
    # a follower of an identical prompt copies all but its last token
    server = shared_server(tmp_path, shared_prefix_min=shared_prefix_min)
    server.start()

    replies = complete_all(server, [prompt_tokens()] * 2)

    assert [r["timings"]["prompt_n"] for r in replies] == ([N_PROMPT, 1] if shared else [N_PROMPT] * 2)
    assert len(copies(server)) == (1 if shared else 0)


def test_shared_prefix_only_prefix(tmp_path):
    n_shared = SHARED_PREFIX_MIN + 8
    server = shared_server(tmp_path)
    server.start()
    leader = prompt_tokens()
    follower = leader[:n_shared] + prompt_tokens(N_PROMPT - n_shared, salt=3)

    replies = complete_all(server, [leader, follower])
    expected = complete_alone(server, follower)

    assert replies[1]["timings"]["cache_n"] == n_shared
    assert replies[1]["timings"]["prompt_n"] == N_PROMPT - n_shared
    assert copies(server) == [(replies[1]["id_slot"], n_shared, replies[0]["id_slot"])]
    assert replies[1]["tokens"] == expected


def test_shared_prefix_leader_cancelled(tmp_path):
    # a few prompt tokens per step keep the leader far from the shared prefix until the client closes its stream
    n_prompt = 5 * N_PROMPT
    server = shared_server(tmp_path, n_ctx=8 * n_prompt, draft=False)
    server.n_batch = server.n_ubatch = N_SLOTS
    server.start()
    follower = prompt_tokens(n_prompt)

    leader = requests.post(server.make_url("/completion"), stream=True, json={
        "prompt": follower + prompt_tokens(N_PROMPT, salt=5), "n_predict": N_PREDICT,
        "cache_prompt": True, "stream": True, "return_progress": True,
    })
    assert leader.status_code == 200
    # the stream stays open while this iterator lives
    leader_lines = leader.iter_lines()
    next(leader_lines)

    with ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(complete_one, server, follower)
        wait_for_log(server, WAITING)
        leader.close()
        result = reply.result()

    assert STOPPED.search(checkpoint_log(server))
    assert copies(server) == []
    assert result["timings"]["prompt_n"] == n_prompt
    assert result["tokens"] == complete_alone(server, follower)


def test_shared_prefix_two_followers(tmp_path):
    # the leader stops at the shorter shared prefix first, then at the longer one
    n_shared = [SHARED_PREFIX_MIN + 8, SHARED_PREFIX_MIN + 48]
    server = shared_server(tmp_path)
    server.start()
    leader = prompt_tokens()
    followers = [leader[:n] + prompt_tokens(N_PROMPT - n, salt=3 + i) for i, n in enumerate(n_shared)]

    replies = complete_all(server, [leader] + followers)
    expected = [complete_alone(server, prompt) for prompt in followers]

    leader_slot = replies[0]["id_slot"]
    assert sorted(copies(server)) == sorted((r["id_slot"], n, leader_slot) for r, n in zip(replies[1:], n_shared))
    assert [r["timings"]["cache_n"] for r in replies[1:]] == n_shared
    assert [r["tokens"] for r in replies[1:]] == expected


def test_shared_prefix_no_cache_prompt(tmp_path):
    # a request that does not reuse its prompt neither waits nor leads
    server = shared_server(tmp_path)
    server.start()

    replies = complete_all(server, [prompt_tokens()] * 2, cache_prompt=False)

    assert [r["timings"]["prompt_n"] for r in replies] == [N_PROMPT] * 2
    assert WAITING not in checkpoint_log(server)


def test_shared_prefix_follower_cancelled(tmp_path):
    # the client of a parked request goes away while its leader is still far from the shared prefix
    n_shared = N_SHARED_SLOW
    server = shared_server(tmp_path, n_ctx=N_SLOTS * (n_shared + 2 * N_PROMPT), draft=False)
    server.n_batch = server.n_ubatch = N_SLOTS
    server.start()
    shared = prompt_tokens(n_shared)
    leader_prompt = shared + prompt_tokens(N_PROMPT, salt=5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        leader = pool.submit(complete_one, server, leader_prompt)
        wait_for_log(server, LAUNCHED)

        # a parked request sends no headers, so its client gives up on the read
        with pytest.raises(requests.exceptions.ReadTimeout):
            requests.post(server.make_url("/completion"), timeout=(CONNECT_TIMEOUT_S, PARKED_READ_TIMEOUT_S), json={
                "prompt": shared, "n_predict": N_PREDICT, "cache_prompt": True, "ignore_eos": True,
            })
        follower_slot = int(wait_for_match(server, PARKED).group(1))
        wait_for_match(server, re.compile(rf"id +{follower_slot} \| task -?\d+ \| stop processing"))
        result = leader.result()

    assert copies(server) == [] and not STOPPED.search(checkpoint_log(server))
    assert result["timings"]["prompt_n"] == len(leader_prompt)
    assert len(result["tokens"]) == N_PREDICT

    # the released slot serves the next request
    checkpoint_complete(server, prompt_tokens(32, salt=9), id_slot=follower_slot)
    assert len(PARKED.findall(checkpoint_log(server))) == 1
