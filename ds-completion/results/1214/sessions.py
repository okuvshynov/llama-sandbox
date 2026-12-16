#!/usr/bin/env python3
"""The stored replies of the six sessions and the conversations before replies 2 and 3 as single
prompts, from what results/1214/sessions.sh ran (step 335).

    python3 results/1214/sessions.py [IN_DIR OUT_DIR]     (data/1214/sessions, results/1214/ref/chat)
    python3 results/1214/sessions.py --control            the prompts of 1017's stored sessions again: must be the stored files

A session's stdout is split by the sessions of one and of two turns, which must be its prefixes.
<tag>.out: the three replies, joined by newlines when no reply holds one (the session's stdout
itself: tests/outputs_check.py compares th20's bytes), by \\x1e otherwise. <tag>-ref<k>.txt: the
prompt that the reference's encoding.py renders for the conversation before reply k, no BOS
(as results/chat/chat_ref_prompts.py wrote them; the encoding.py of ~/llms/ds-flash, the one the
engine's own rendering follows).
"""
import os
import sys

sys.path.insert(0, os.path.expanduser('~/llms/ds-flash/encoding'))
from encoding import encode_messages

T = 'results/chat/think/'
# tag, its questions, thinking, effort, the replies whose prompts are written
SESSIONS = [('chat200', None, False, None, (3,)), ('chat12', None, False, None, (3,)),
            ('th', T + 'th.q', True, 75, (2, 3)), ('th20', T + 'th20.q', True, 75, (2, 3)),
            ('th45', T + 'th45.q', True, 75, (2, 3)), ('long', T + 'long.q', True, 'max', (2, 3))]
CHAT_Q = ['Name three prime numbers above 100.', 'Now multiply the first two of them.', 'Write a C function that checks whether a number is prime.']


def prompts(questions, replies, thinking, effort, ks):
    """{k: the prompt before reply k}"""
    msgs, out = [], {}
    for k, q in enumerate(questions):
        msgs.append({"role": "user", "content": q})
        if k + 1 in ks:
            out[k + 1] = encode_messages(msgs, thinking_mode="thinking" if thinking else "chat", reasoning_effort=effort, add_default_bos_token=False)
        if thinking:
            r, sep, a = replies[k].partition('</think>')
            msgs.append({"role": "assistant", "content": a if sep else "", "reasoning_content": r})
        else:
            msgs.append({"role": "assistant", "content": replies[k]})
    return out


def split_stored(text):
    return text.split('\x1e')[:3] if '\x1e' in text else text.rstrip('\n').split('\n')


def control():
    bad = 0
    for tag, q, thinking, effort, ks in SESSIONS:
        if thinking:
            replies, name = split_stored(open(T + tag + '.out').read()), lambda k: f'{T}{tag}-ref{k}.txt'
        else:
            f = 'results/chat/session.out' if tag == 'chat200' else 'results/chat/session-n12.out'
            stored = open(f).read().rstrip('\n')
            whole = open('results/chat/whole.txt' if tag == 'chat200' else 'results/chat/whole-n12.txt').read()
            # the stored file joins by newlines and replies hold newlines: take replies 1 and 2 from the stored prompt
            parts = whole.split('<｜Assistant｜></think>')
            replies = [parts[1].split('<｜end▁of▁sentence｜>')[0], parts[2].split('<｜end▁of▁sentence｜>')[0]]
            assert stored.startswith(replies[0] + '\n' + replies[1] + '\n'), tag
            replies.append(stored[len(replies[0]) + len(replies[1]) + 2:])
            name = lambda k: 'results/chat/whole.txt' if tag == 'chat200' else 'results/chat/whole-n12.txt'
        qs = open(q).read().split('\n')[:3] if q else CHAT_Q
        for k, p in prompts(qs, replies, thinking, effort, ks).items():
            same = p == open(name(k)).read()
            bad += not same
            print(('same  ' if same else 'DIFFERENT  ') + name(k))
    return 1 if bad else 0


def main():
    if '--control' in sys.argv:
        return control()
    src, dst = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('data/1214/sessions', 'results/1214/ref/chat')
    os.makedirs(dst, exist_ok=True)
    for tag, q, thinking, effort, ks in SESSIONS:
        o = [open(f'{src}/{tag}-{k}.out', 'rb').read() for k in (1, 2, 3)]
        assert o[1].startswith(o[0]) and o[2].startswith(o[1]), f'{tag}: a shorter session is not a prefix of the longer one'
        replies = [o[0], o[1][len(o[0]):], o[2][len(o[1]):]]
        assert all(r.endswith(b'\n') and len(r) > 1 for r in replies), tag
        replies = [r[:-1] for r in replies]
        assert not any(b'\x1e' in r for r in replies)
        lines = not any(b'\n' in r for r in replies)
        open(f'{dst}/{tag}.out', 'wb').write(o[2] if lines else b'\x1e'.join(replies) + b'\n')
        qs = open(q).read().split('\n')[:3] if q else CHAT_Q
        for k, p in prompts(qs, [r.decode() for r in replies], thinking, effort, ks).items():
            open(f'{dst}/{tag}-ref{k}.txt', 'w').write(p)
        print(f'{tag}: replies of {[len(r) for r in replies]} bytes, joined by ' + ('newlines' if lines else '\\x1e') + f'; prompts for replies {list(ks)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
