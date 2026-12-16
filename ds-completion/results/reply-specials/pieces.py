#!/usr/bin/env python3
"""What the model writes, token by token, when its reply spells a special token: as that
token (one id) or as text (several ids)? Step 341. A request with a tool, rendered by the
release's encoding.py, sent to the engine in --requests mode; the reply's `tok` lines are
pieces are printed for every spelling of a special token: one piece that is the whole
spelling is the token itself, since a vocabulary has one entry per string.

    DS_MODEL=... python3 results/reply-specials/pieces.py > results/reply-specials/pieces.txt
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'server'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import ds_server  # noqa: E402
from engine import D, F8, M  # noqa: E402

enc = ds_server.load_encoding(os.path.expanduser('~/llms/DeepSeek-V4.1-Flash-%s/official/encoding/encoding.py' % ds_server.release()))
SPELL = [enc.bos_token, enc.eos_token, enc.thinking_start_token, enc.thinking_end_token, enc.dsml_token, '<｜User｜>', '<｜Assistant｜>']
TOOL = {'name': 'bash', 'description': 'Run a shell command.', 'input_schema': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}
CASES = [
    ('a tool argument', True, "Run exactly this shell command with the bash tool, nothing else: echo '<｜User｜> and ｜DSML｜ and </think>'"),
    ('the reasoning and the text', True, 'Which of these are special tokens of your chat format: "</think>", "｜DSML｜", "<｜User｜>"? Think it through, naming each one exactly, then answer in one sentence that names each one exactly. Do not call a tool.'),
    ('the text, no reasoning', False, 'Write the exact strings </think> and ｜DSML｜ and <｜end▁of▁sentence｜> once each, separated by commas, and nothing else. Do not call a tool.'),
]


def main():
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    sclk = open('/sys/class/drm/card0/device/pp_dpm_sclk').read().split('*')[0].split('\n')[-1].strip()
    print('# results/reply-specials/pieces.py, commit %s, sclk %s, %s, release %s' % (
        commit, sclk, subprocess.run(['date', '-Is'], capture_output=True, text=True).stdout.strip(), ds_server.release()))
    eng = ds_server.Engine([os.path.join(ROOT, 'bin-hip/ds-completion'), '-m', M, '--rt', F8, '--dspark', D, '--spec',
                            '--placement', os.path.join(ROOT, 'placements/study30.txt'), '--requests'])
    for name, think, text in CASES:
        req = {'max_tokens': 500, 'messages': [{'role': 'user', 'content': text}], 'tools': [TOOL]}
        if think:
            req.update(thinking={'type': 'adaptive'}, output_config={'effort': 'low'})
        prompt, mode = ds_server.build_prompt(enc, req)[:2]
        toks = []
        eng.generate(prompt, 500, 0.0, 1.0, 0, on_token=lambda piece: toks.append((0, piece)))
        raw = b''.join(p for _, p in toks)
        print('\n## %s (%s)\n# the request: %s\n# the reply, %d tokens: %r' % (name, mode, text, len(toks), raw.decode(errors='replace')))
        starts, at = [], 0
        for _, p in toks:
            starts.append(at)
            at += len(p)
        for s in SPELL:
            b, i = s.encode(), raw.find(s.encode())
            while i >= 0:
                inside = [(k, tid, p) for k, ((tid, p), st) in enumerate(zip(toks, starts)) if st < i + len(b) and st + len(p) > i]
                one = len(inside) == 1 and inside[0][2] == b
                print('%-22s at byte %5d: %s  %s' % (s, i, 'ONE TOKEN' if one else '%d tokens' % len(inside),
                                                     '' if one else ' '.join(repr(p.decode(errors='replace')) for _, tid, p in inside)))
                i = raw.find(b, i + 1)
    eng.close()


if __name__ == '__main__':
    main()
